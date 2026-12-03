#!/usr/bin/env python3
# 公共推理入口，负责选择模型、解析运行参数和启动推理。
"""Run one segmentation model and save its predictions."""

import argparse
import json
from pathlib import Path

from inference.config import (
    add_model_arguments,
    list_models,
    project_path,
    read_model_config,
    resolve_run,
)


def main(argv=None):
    """解析推理参数，列出模型或调度一次推理并保存预测缓存。"""
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List configured models and segmentation subclasses.",
    )
    parser.add_argument("--subclass", help="Filter models in --list-models.")
    parser.add_argument("--dataset")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--split", action="append")
    parser.add_argument("--device", help="cpu, cuda, cuda:N or auto")
    parser.add_argument("--precision", choices=("fp32", "fp16"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--shard-mib", type=int, default=256)
    args = parser.parse_args(argv)
    if args.list_models:
        from inference.config import SUBCLASSES
        models = [
            model
            for model in list_models()
            if args.subclass is None or model["subclass"] == args.subclass
        ]
        print(json.dumps(models, ensure_ascii=False, indent=2))
        return
    if args.subclass:
        parser.error("--subclass requires --list-models")

    if args.warmup < 0 or min(args.threads, args.shard_mib) < 1:
        parser.error(
            "--warmup must be nonnegative and --threads and --shard-mib positive"
        )

    try:
        config_path, run, model, result = resolve_run(args)
        config = read_model_config(model)
        data = run.get("data") or {}
        if not isinstance(data, dict):
            raise ValueError("data must be a mapping")
        if args.dataset_root:
            args.dataset_root = project_path(args.dataset_root)
        elif data.get("root"):
            args.dataset_root = (
                config_path.parent / Path(data["root"]).expanduser()
            ).resolve()
        else:
            raise ValueError("Set data.root or pass --dataset-root")
        args.dataset = args.dataset or data.get("name")
        split = args.split or data.get("split")
        args.split = [split] if isinstance(split, str) else split
        args.device = args.device or run.get("device", "cpu")
        args.precision = args.precision or run.get("precision", "fp32")
        if args.precision not in {"fp32", "fp16"}:
            raise ValueError("Supported precision values are fp32 and fp16")
        cache = result / "prediction_cache"
        if cache.exists() or cache.is_symlink():
            raise ValueError(f"Prediction directory already exists: {cache}")
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    # 延迟加载推理模块，让列出模型和查看帮助只依赖配置读取。
    from inference.runner import run_inference

    # 运行推理
    run_inference(model, args, result, config)


if __name__ == "__main__":
    main()
