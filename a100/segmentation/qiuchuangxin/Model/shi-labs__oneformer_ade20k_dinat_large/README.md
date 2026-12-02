# shi-labs__oneformer_ade20k_dinat_large

图像分割模型。推理环境为 `venv`，导出和评测环境为 `venv`。

## 数据集

- `ADE20K`；默认划分：`validation`。

## 文件与数据

- 模型配置和权重：`weights/`，入口配置为 `weights/model.json`。
- 数据集根目录：`/data/model inference for GPU adaptation/dataset/segmentation`。
- 预测缓存、运行环境和推理时间：`result/`；精度指标保存于 `result/results.json`。
- COCO 评测包：`/data/model inference for GPU adaptation/segmentation/qiuchuangxin/Model/shi-labs__oneformer_ade20k_dinat_large/result/coco_bundle`。

## 使用

先从原项目根目录解压环境。DiNAT 使用 `venv` 的 PyTorch 和同目录下 `venv_tf` 的 Transformers 与 NATTEN。

```bash
cd '/data/model inference for GPU adaptation/segmentation/qiuchuangxin' &&
/usr/bin/python3.10 environment/activate_venv.py
```

在当前终端运行推理、导出和评测。

```bash
/usr/bin/python3.10 -I -S -B run_all_inference.py --venv-root /opt/segmentation-env \
  --model shi-labs__oneformer_ade20k_dinat_large --mode full --device cuda --skip-evaluation --force &&
/usr/bin/python3.10 -I -S -B run_all_inference.py --venv-root /opt/segmentation-env \
  --model shi-labs__oneformer_ade20k_dinat_large --mode evaluation
```

`inference` 生成预测缓存；`export` 使用缓存导出标准化结果；`full` 执行完整流程。也可通过独立的 `evaluate.py` 评测已有结果。

命令行传入的相对路径以项目根目录为基准；`weights/model.json` 中的相对路径以本模型目录为基准。查看参数可在对应命令末尾添加 `--help`。
