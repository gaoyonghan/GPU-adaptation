from __future__ import annotations

import json
from collections import defaultdict
from contextlib import ExitStack

from ..predictors import GoldPredictor
from .points import encode_mask


def run_gold(runtime, args, metric):
    """Keep official Gold full-inference configuration; change only aggregation."""
    repo = runtime.root / "_shared_test_resources/code/sam3"
    data = runtime.data["SACo-Gold"]
    if args.max_samples:
        import torch
        from PIL import Image
        from tqdm.auto import tqdm

        with ExitStack() as imports:
            predictor = GoldPredictor(runtime, imports)
            timer = runtime.forward_timing
            gt = json.loads(
                (
                    data / "gt-annotations/gold_metaclip_merged_a_release_test.json"
                ).read_text()
            )
            annotations = defaultdict(list)
            for ann in gt["annotations"]:
                annotations[ann["image_id"]].append(ann["segmentation"])
            records = []
            with (
                torch.inference_mode(),
                torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")
                ),
            ):
                for item in tqdm(
                    gt["images"][: args.max_samples], desc="SAM3 test queries"
                ):
                    with Image.open(
                        data / "metaclip-images" / item["file_name"]
                    ) as image:
                        masks = predictor.image(
                            image.convert("RGB"), {"text": item["text_input"]}
                        )
                    pred = [
                        encode_mask(x.reshape(item["height"], item["width"]))
                        for x in masks
                    ]
                    truth = [
                        metric.rle_on_image_grid(x, item["height"], item["width"])
                        for x in annotations[item["id"]]
                    ]
                    records.append(
                        {
                            "sample_id": str(item["id"]),
                            "prediction": pred,
                            "truth": truth,
                            "image": data / "metaclip-images" / item["file_name"],
                            "metadata": {
                                "query": item["text_input"],
                                "subset": "metaclip_nps",
                                "annotator": "a",
                            },
                        }
                    )
            runtime.forward_journal.put("gold:limited", timer.seconds, len(records))
            runtime.expected_timing_count = len(records)
            return records
    import yaml

    output = runtime.model / "result/gold"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.is_symlink():
        output.symlink_to(runtime.result, target_is_directory=True)
    for subset in metric.GOLD_SUBSETS:
        prediction = (
            runtime.result
            / f"gold_{subset}/dumps/gold_{subset}/coco_predictions_segm.json"
        )
        if prediction.exists():
            if "gold:" + subset not in runtime.forward_journal.units:
                runtime.timing_complete = False
            continue
        config_path = (
            repo
            / "sam3/train/configs/gold_image_evals"
            / f"sam3_gold_image_{subset}.yaml"
        )
        config = yaml.safe_load(config_path.read_text())
        for entry in config["trainer"]["meters"]["val"].values():
            entry["cgf1"]["pred_file_evaluators"] = []
        config_path.write_text(
            "# @package _global_\n" + yaml.safe_dump(config, sort_keys=False)
        )
        runtime.forward_unit = "gold:" + subset
        runtime.python(
            "_shared_test_resources/code/sam3/sam3/train/train.py",
            [
                "-c",
                f"configs/gold_image_evals/sam3_gold_image_{subset}.yaml",
                "--use-cluster",
                "0",
                "--num-gpus",
                "1",
            ],
            repo="sam3",
            cwd=runtime.model,
        )
    return metric.gold_records(runtime.result, data)
