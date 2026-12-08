import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from datetime import datetime
from pathlib import Path
import torch
import torch_npu
import timm

from utils.evaluate_model import evaluate_model
from utils.print_model_info import print_model_and_environment


def main():
    model = timm.create_model(
        "hf-hub:timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k",
        pretrained=True,
    ).to("npu:0").eval()

    output_dir = Path("results") / (
        f"vit_tiny_augreg_in21k_ft_in1k{datetime.now():%Y%m%d_%H%M%S}"
    )

    print_model_and_environment(model, output_dir)

    evaluate_model(
        model,
        dataset_name="imagenet-1k",
        output_dir=output_dir,
        batch_size=64,
        num_workers=8,
    )


if __name__ == "__main__":
    main()