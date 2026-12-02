from __future__ import annotations

from contextlib import ExitStack

from ..predictors import FinegrainPredictor


def run_finegrain(runtime, args, metric):
    MODEL_SPEC = runtime.context.spec
    import numpy as np
    import pyarrow.parquet as pq

    imports = ExitStack()
    with imports:
        model = FinegrainPredictor(runtime, imports)
        timer = runtime.forward_timing
        data = runtime.data[MODEL_SPEC["dataset"]]
        index = 0
        for batch in pq.ParquetFile(
            data / "data/test-00000-of-00001.parquet"
        ).iter_batches(batch_size=8, columns=["image", "mask"]):
            for image_value, mask_value in zip(
                batch.to_pydict()["image"], batch.to_pydict()["mask"]
            ):
                if args.max_samples and index >= args.max_samples:
                    break
                target = runtime.result / f"{index:05d}.png"
                if not target.exists():
                    with metric.image_value(image_value) as im:
                        image = im.convert("RGB")
                    with metric.image_value(mask_value) as im:
                        truth = np.asarray(im.convert("L")) >= 128
                    (yy, xx) = np.nonzero(truth)
                    box = (
                        (
                            int(xx.min()),
                            int(yy.min()),
                            int(xx.max()) + 1,
                            int(yy.max()) + 1,
                        )
                        if len(xx)
                        else (0, 0, image.width, image.height)
                    )
                    timer.seconds = 0.0
                    model.box(image, box).save(target)
                    runtime.forward_journal.put("image:" + str(index), timer.seconds, 1)
                elif "image:" + str(index) not in runtime.forward_journal.units:
                    runtime.timing_complete = False
                index += 1
                print(
                    f"\rFinegrain {index}/{args.max_samples or 120}", end="", flush=True
                )
            if args.max_samples and index >= args.max_samples:
                break
        print()
        runtime.expected_timing_count = index
        return metric.finegrain_records(runtime.result, data, args.max_samples)
