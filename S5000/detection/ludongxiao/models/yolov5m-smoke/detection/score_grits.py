#!/usr/bin/env python3
"""Fixed GriTS Top/Con/Loc scoring of prepared cells. No model dispatch."""
import importlib.util
from pathlib import Path

from detection import file_hash, integer, number, require, write
from scoring_common import GRITS_SCHEMA, GRITS_POLICY, cli, load_inputs, result_header


def validate_tables(data):
    require(isinstance(data, dict) and isinstance(data.get("tables"), list),
            "tables list required")
    ids = set()
    for table in data["tables"]:
        key = table.get("table_id")
        require(isinstance(key, str) and key and key not in ids,
                "unique string table_id required")
        ids.add(key)
        require(isinstance(table.get("coordinate_space"), str) and table["coordinate_space"],
                "coordinate space required")
        cells = table.get("cells")
        require(isinstance(cells, list), "cells must be a list, including empty predictions")
        for cell in cells:
            require(isinstance(cell.get("cell_text"), str),
                    "cell_text must be explicit, including empty text")
            bbox = cell.get("bbox")
            require(
                isinstance(bbox, list) and len(bbox) == 4
                and all(number(x) for x in bbox)
                and bbox[2] >= bbox[0] and bbox[3] >= bbox[1],
                "cell bbox must be finite xyxy",
            )
            for field in ("row_nums", "column_nums"):
                values = cell.get(field)
                require(isinstance(values, list) and values
                        and all(integer(x) and x >= 0 for x in values),
                        "nonnegative span indices required")
                # Native spans may be set-derived. Keep their original order.
                require(sorted(values) == list(range(min(values), max(values) + 1)),
                        "cell spans must contain unique contiguous indices")
        # Native GriTS assigns cells to a grid in source order. Overlapping
        # predictions are retained and resolved by that same upstream operation;
        # rejecting or dropping them would change the accepted evaluation scope.
    return ids


def load_grits():
    source = Path(__file__).resolve().parents[3] / (
        "assets/workspace/official_sources/object_detection/table-transformer/src/grits.py"
    )
    spec = importlib.util.spec_from_file_location("official_grits_fixed", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module.iou
    # Existing PyMuPDF input compatibility; retain the official scoring formula.
    module.iou = lambda a, b: original(tuple(a), tuple(b))
    return module, source


def evaluate(bundle):
    import numpy as np

    annotation, predictions, protocol = load_inputs(bundle, GRITS_SCHEMA, GRITS_POLICY)
    ids = validate_tables(annotation)
    require(ids, "empty GT scope")
    require(ids == validate_tables(predictions), "table coverage differs")
    completed = protocol.get("completed_table_ids", [])
    require(len(completed) == len(ids) and set(completed) == ids,
            "completed table scope differs")
    grits, source = load_grits()
    predicted = {row["table_id"]: row for row in predictions["tables"]}
    rows = []
    for index, ground_truth in enumerate(annotation["tables"], 1):
        actual = predicted[ground_truth["table_id"]]
        require(actual["coordinate_space"] == ground_truth["coordinate_space"],
                "GT/prediction coordinate spaces differ")
        true_cells, pred_cells = ground_truth["cells"], actual["cells"]
        top = grits.grits_top(
            np.array(grits.cells_to_relspan_grid(true_cells)),
            np.array(grits.cells_to_relspan_grid(pred_cells)),
        )
        con = grits.grits_con(
            np.array(grits.cells_to_grid(true_cells, "cell_text"), dtype=object),
            np.array(grits.cells_to_grid(pred_cells, "cell_text"), dtype=object),
        )
        loc = grits.grits_loc(
            np.array(grits.cells_to_grid(true_cells, "bbox")),
            np.array(grits.cells_to_grid(pred_cells, "bbox")),
        )
        rows.append(dict(
            table_id=ground_truth["table_id"],
            GriTS_Top=float(top[0]), GriTS_Con=float(con[0]), GriTS_Loc=float(loc[0]),
        ))
        if index == 1 or index % 100 == 0 or index == len(ids):
            write(Path(bundle) / "progress.json", dict(state="running",completed_tables=index,total_tables=len(ids)))
            print(f"GriTS {index}/{len(ids)}", flush=True)
    metrics = {
        key: float(np.mean([row[key] for row in rows]))
        for key in GRITS_POLICY["metrics"]
    }
    result = result_header(
        protocol, metrics,
        dict(name="microsoft/table-transformer grits", source_sha256=file_hash(source),
             numpy=np.__version__, compatibility="Rect inputs converted to tuples"),
        dict(tables=len(ids)),
    )
    write(Path(bundle) / "per_table_metrics.json", rows)
    write(Path(bundle) / "metrics.json", result)
    write(Path(bundle) / "progress.json", dict(state="completed",completed_tables=len(ids),total_tables=len(ids)))
    return result


if __name__ == "__main__":
    cli(evaluate, __doc__)
