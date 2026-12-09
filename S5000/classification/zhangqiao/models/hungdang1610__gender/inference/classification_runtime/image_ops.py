import os
from pathlib import Path

from .model_output import image as _image


def naflex_logits(self, images):
    from timm.data import create_naflex_loader

    torch = self.torch

    class ImageBatch(torch.utils.data.Dataset):
        transform = None

        def __len__(self):
            return len(images)

        def __getitem__(self, index):
            image = images[index]
            return (self.transform(image) if self.transform is not None else image, 0)

    config = self.data_config
    patch_size = getattr(getattr(self.model, "embeds", None), "patch_size", (16, 16))
    loader = create_naflex_loader(
        ImageBatch(),
        batch_size=len(images),
        use_prefetcher=True,
        interpolation=config["interpolation"],
        mean=config["mean"],
        std=config["std"],
        num_workers=0,
        crop_pct=config["crop_pct"],
        crop_mode=config["crop_mode"],
        pin_memory=self.device.type == "cuda",
        device=self.device,
        patch_size=patch_size,
        max_seq_len=int(self._option("naflex_max_seq_len", 576)),
    )
    return torch.cat([self.model(inputs) for (inputs, _) in loader], dim=0)


def mammogram_result(self, image):
    import numpy as np

    torch = self.torch
    if isinstance(image, (str, os.PathLike)) and Path(image).suffix.lower() == ".dcm":
        pixels = self.model.load_image_from_dicom(str(image))
        if pixels is None:
            raise ValueError(f"Could not decode DICOM image: {image}")
    else:
        pixels = np.asarray(_image(image).convert("L"))
    shape = torch.tensor([pixels.shape[:2]], device=self.device)
    crop_input = (
        torch.from_numpy(self.crop_model.preprocess(pixels))
        .expand(1, 1, -1, -1)
        .float()
        .to(self.device)
    )
    (x, y, width, height) = (
        self.crop_model(crop_input, shape)[0].detach().cpu().numpy().astype(int)
    )
    pixels = pixels[y : y + height, x : x + width]
    if pixels.size == 0:
        raise ValueError("MammoScreen crop returned an empty image")
    probability = float(
        self.model([{"view": pixels}], device=str(self.device))["cancer"].item()
    )
    predicted = int(probability >= 0.5)
    return self._result(
        predicted,
        probability if predicted else 1.0 - probability,
        cancer_probability=probability,
    )
