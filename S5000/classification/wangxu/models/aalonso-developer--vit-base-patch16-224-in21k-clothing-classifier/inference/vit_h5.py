import json
from collections import Counter
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from transformers import AutoModelForImageClassification

MAX_SAMPLES = 0


def _tensor(dataset, transpose=False, convolution=False):
    array = np.asarray(dataset)
    if convolution:
        array = array.transpose(3, 2, 0, 1)
    elif transpose:
        array = array.T
    return torch.from_numpy(array.copy())


def load_tensorflow_h5_as_pytorch(config, model_dir):
    """把仓库中的 TensorFlow ViT H5 权重严格映射到 PyTorch 模型。"""
    model = AutoModelForImageClassification.from_config(config)
    h5_path = model_dir / "tf_model.h5"
    if not h5_path.is_file():
        raise FileNotFoundError(f"未找到 TensorFlow 权重：{h5_path}")

    state = {}
    with h5py.File(h5_path, "r") as handle:
        root = "vit/tf_vi_t_for_image_classification_3/vit"
        classifier = "classifier/tf_vi_t_for_image_classification_3/classifier"

        state["vit.embeddings.cls_token"] = _tensor(
            handle[f"{root}/embeddings/cls_token:0"]
        )
        state["vit.embeddings.position_embeddings"] = _tensor(
            handle[f"{root}/embeddings/position_embeddings:0"]
        )
        state["vit.embeddings.patch_embeddings.projection.weight"] = _tensor(
            handle[f"{root}/embeddings/patch_embeddings/projection/kernel:0"],
            convolution=True,
        )
        state["vit.embeddings.patch_embeddings.projection.bias"] = _tensor(
            handle[f"{root}/embeddings/patch_embeddings/projection/bias:0"]
        )

        for layer_index in range(config.num_hidden_layers):
            tf_layer = f"{root}/encoder/layer_._{layer_index}"
            pt_layer = f"vit.encoder.layer.{layer_index}"
            dense_modules = (
                "attention/attention/query",
                "attention/attention/key",
                "attention/attention/value",
                "attention/output/dense",
                "intermediate/dense",
                "output/dense",
            )
            for module in dense_modules:
                pt_module = module.replace("/", ".")
                state[f"{pt_layer}.{pt_module}.weight"] = _tensor(
                    handle[f"{tf_layer}/{module}/kernel:0"], transpose=True
                )
                state[f"{pt_layer}.{pt_module}.bias"] = _tensor(
                    handle[f"{tf_layer}/{module}/bias:0"]
                )
            for layernorm in ("layernorm_before", "layernorm_after"):
                state[f"{pt_layer}.{layernorm}.weight"] = _tensor(
                    handle[f"{tf_layer}/{layernorm}/gamma:0"]
                )
                state[f"{pt_layer}.{layernorm}.bias"] = _tensor(
                    handle[f"{tf_layer}/{layernorm}/beta:0"]
                )

        state["vit.layernorm.weight"] = _tensor(handle[f"{root}/layernorm/gamma:0"])
        state["vit.layernorm.bias"] = _tensor(handle[f"{root}/layernorm/beta:0"])
        state["classifier.weight"] = _tensor(
            handle[f"{classifier}/kernel:0"], transpose=True
        )
        state["classifier.bias"] = _tensor(handle[f"{classifier}/bias:0"])

    model.load_state_dict(state, strict=True)
    return model


def read_rows(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.rsplit(maxsplit=1) for line in lines[2:] if line.strip()]


def load_deepfashion_test(config, dataset_dir):
    category_rows = read_rows(dataset_dir / "Anno/list_category_cloth.txt")
    categories = {
        index: row[0] for index, row in enumerate(category_rows, start=1)
    }
    image_categories = {
        image_path: int(category_id)
        for image_path, category_id in read_rows(
            dataset_dir / "Anno/list_category_img.txt"
        )
    }
    partitions = read_rows(dataset_dir / "Eval/list_eval_partition.txt")
    split_counts = Counter(split for _, split in partitions)
    if split_counts != Counter({"train": 209222, "val": 40000, "test": 40000}):
        raise ValueError(f"DeepFashion 官方划分数量异常：{dict(split_counts)}")

    label_to_model_id = {
        str(label): int(model_id) for label, model_id in config.label2id.items()
    }
    samples = []
    excluded = Counter()
    for relative_path, split in partitions:
        if split != "test":
            continue
        category_name = categories[image_categories[relative_path]]
        if category_name not in label_to_model_id:
            excluded[category_name] += 1
            continue
        image_path = dataset_dir / relative_path
        if not image_path.is_file():
            raise FileNotFoundError(f"标注对应的图片不存在：{image_path}")
        samples.append((image_path, label_to_model_id[category_name]))

    if len(samples) != 32692:
        raise ValueError(f"14 类 test 子集应有 32692 张图片，实际为 {len(samples)}")
    if MAX_SAMPLES > 0:
        samples = samples[:MAX_SAMPLES]
    return samples, split_counts, excluded


def verify_deepfashion(repo, weights, archived_samples):
    dataset = repo / 'dataset/DeepFashion-Category-and-Attribute-Prediction-Benchmark'
    cfg = json.loads((weights / 'config.json').read_bytes())
    rows, _, _ = load_deepfashion_test(SimpleNamespace(label2id=cfg['label2id']), dataset)
    expected = [(path.relative_to(repo).as_posix(), label) for path, label in rows]
    archived = [(item['sample_id'], item['label']) for item in archived_samples]
    if expected != archived:
        raise ValueError('The official DeepFashion test labels or order differ from the A100 archive')
    return [dataset / path for path in ('Anno/list_category_cloth.txt', 'Anno/list_category_img.txt',
                                        'Eval/list_eval_partition.txt')]
