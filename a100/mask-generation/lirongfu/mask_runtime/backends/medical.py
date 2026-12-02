from __future__ import annotations


def run_medical(runtime, args, metric):
    MODEL_SPEC = runtime.context.spec
    import numpy as np
    import SimpleITK as sitk
    import torch
    from PIL import Image
    from tqdm.auto import tqdm

    from ..predictors import SamPredictor

    root = runtime.data["FLARE22Train"] / "FLARE22Train"
    cases = MODEL_SPEC["cases"][: args.max_samples or None]
    predictor = SamPredictor(runtime)
    timer = runtime.forward_timing
    with torch.inference_mode():
        for case in cases:
            target = runtime.result / case
            if target.is_file():
                if "case:" + case not in runtime.forward_journal.units:
                    runtime.timing_complete = False
                continue
            timer.seconds = 0.0
            slice_samples = 0
            truth_itk = sitk.ReadImage(str(root / "labels" / case))
            truth = sitk.GetArrayFromImage(truth_itk).astype(np.uint8)
            volume = sitk.GetArrayFromImage(
                sitk.ReadImage(
                    str(root / "images" / case.replace(".nii.gz", "_0000.nii.gz"))
                )
            ).astype(np.float32)
            pixels = ((np.clip(volume, -160, 240) + 160) / 400 * 255).astype(np.uint8)
            predicted = np.zeros_like(truth)
            for z in tqdm(range(len(truth)), desc=case, unit="slice"):
                image = Image.fromarray(np.repeat(pixels[z, :, :, None], 3, axis=2))
                for label in sorted((int(x) for x in np.unique(truth[z]) if x > 0)):
                    (yy, xx) = np.nonzero(truth[z] == label)
                    box = [
                        int(xx.min()),
                        int(yy.min()),
                        int(xx.max()) + 1,
                        int(yy.max()) + 1,
                    ]
                    mask = predictor.image(image, {"kind": "image-box", "box": box})[
                        0
                    ].astype(bool)
                    slice_samples += 1
                    predicted[z][mask] = label
            image = sitk.GetImageFromArray(predicted)
            image.CopyInformation(truth_itk)
            temporary = target.with_name("partial_" + target.name)
            sitk.WriteImage(image, str(temporary), True)
            temporary.replace(target)
            runtime.forward_journal.put("case:" + case, timer.seconds, slice_samples)
    return metric.medical_records(runtime.result, runtime.data["FLARE22Train"], cases)
