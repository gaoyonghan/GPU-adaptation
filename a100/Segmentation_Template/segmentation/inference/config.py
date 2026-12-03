"""统一解析模型、数据集配置及各阶段共用的结果目录。"""

import json
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_ROOT = PROJECT_ROOT / "qiuchuangxin" / "models"


def add_model_arguments(parser):
    """为推理、导出和评测入口注册公用的模型及结果路径参数。"""
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--model", help="Override model_name in the run configuration.")
    parser.add_argument(
        "--result-dir", type=Path, help="Directory under the model's result/."
    )


def load_run_config(path):
    """读取运行 YAML 配置并校验顶层结构，返回绝对路径和配置字典。"""
    path = path.expanduser().resolve()
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(config, dict):
        raise ValueError(f"Run configuration must contain a mapping: {path}")
    return path, config


def resolve_run(args):
    """确定模型配置及结果目录，并检查输出路径位于所选模型的 result 目录内。"""
    config_path, config = load_run_config(args.config)
    model_name = args.model or config.get("model_name")
    if (
        not isinstance(model_name, str)
        or not model_name
        or Path(model_name).name != model_name
    ):
        raise ValueError("Select a model directory with model_name or --model.")
    model = MODELS_ROOT / model_name
    if model.is_symlink() or not (model / "weights" / "model.json").is_file():
        raise ValueError(f"Unknown model: {model_name}")

    canonical = model / "result"
    result = project_path(args.result_dir) if args.result_dir else canonical
    if canonical.is_symlink() or not result.is_relative_to(canonical):
        raise ValueError(
            "--result-dir must resolve under the selected model's result/."
        )
    return config_path, config, model, result


def read_model_config(model):
    """读取并校验模型目录下的 weights/model.json。"""
    path = model / "weights" / "model.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Model configuration must contain a mapping: {path}")
    return config


def project_path(value):
    """将命令行路径相对于 segmentation 目录解析为绝对路径。"""
    return (PROJECT_ROOT / Path(value).expanduser()).resolve()


SUBCLASSES = {
    "semantic": "二维多类语义分割",
    "binary": "二维二值分割",
    "instance": "实例分割",
    "panoptic": "全景分割",
    "matting": "Alpha 抠图",
    "prompted": "提示驱动分割",
    "volume": "三维体数据分割",
}


def list_models():
    """扫描具有模型配置的子目录，生成模型、适配器和数据集目录项。"""
    for model in sorted(MODELS_ROOT.iterdir()):
        if model.is_symlink() or not (model / "weights/model.json").is_file():
            continue
        config = read_model_config(model)
        subclass = config.get("subclass")
        if subclass not in SUBCLASSES:
            raise ValueError(
                f"Unknown segmentation subclass for {model.name}: {subclass}"
            )
        yield {
            "model_name": model.name,
            "task": "segmentation",
            "subclass": subclass,
            "subclass_name": SUBCLASSES[subclass],
            "adapter": config["adapter"],
            "datasets": [dataset["name"] for dataset in config["datasets"]],
        }
