# q-future/one-align

本模型使用 LIVE-C 评估图像质量。五分类 Top-1 根据原模型的五个质量词计算，评分协议由 `inference/a100/run_onealign_livec_five_class.py` 记录。

准备 `weights/` 中的固定版本权重和 tokenizer，以及共享 `dataset/onealign/`。Python 环境参考 `../../environment/zeroshot-onealign-overlay.txt`。

如需从原始 Q-Align 源码搭建，进入本模型目录后执行以下命令。已有 A100 共享部署包含这项补丁。

```bash
evaluator="../../environment_setup/native_sources/evaluation_audit/reference_code/Q-Align"
git clone https://github.com/Q-Future/Q-Align.git "$evaluator"
git -C "$evaluator" checkout fd0c3def92da21cd124f8301722b6b83bb75eccd
git -C "$evaluator" apply --unidiff-zero "$PWD/inference/a100/q-align-local-checkpoint.patch"
```

补丁让原评测器从已加载的 checkpoint 目录读取 tokenizer 和图像处理配置。

```bash
python inference.py --check-inputs
python inference.py
```

输出位置由 `model_config.json` 定义，默认保存在 `result/a100_<UTC timestamp>/`。
