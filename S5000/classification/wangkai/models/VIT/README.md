# Qualcomm VIT on MUSA

采用 Qualcomm AI Hub Models v0.66.0 的原始 PyTorch 流程：torchvision vit_b_16(IMAGENET1K_V1)。不是 Qualcomm QNN/NPU 优化包的性能测试。权重来自 PyTorch 官方 vit_b_16-c867db91.pth，保存于 weights/，下载时校验官方哈希前缀并记录完整 SHA-256；后续运行核验完整哈希。
官方源：https://github.com/qualcomm/ai-hub-models/blob/v0.66.0/src/qai_hub_models/models/vit/model.py
预处理对应共享 ImagenetClassifier：RGB、Resize(256)、CenterCrop(224)、ToTensor；网络内部应用 ImageNet 均值/标准差，然后调用原始 ViT。适配代码在 inference/vit_runtime.py。

数据为共享 dataset/imagenet-1k/val 的完整 50,000 张验证图片及相邻 hf_labels.csv。统一入口检查权重、预处理、推理、标准格式转换，并调用 classification/evaluate.py。
环境共用 classification/wk/environment/wk-musa-s5000.txt。激活及选择单卡后，从项目根目录运行：

    python -I -u classification/wk/models/VIT/inference.py

默认 FP32、batch size 32、num-workers 0。--limit 33 可做小批量检查。每次输出在本模型 result/imagenet_val_*/ 或 result/smoke_*/：预测、summary.json、standardized_classification/metrics.json、run.log、status.json、run_record.json。S5000 指标不与模型卡的 Qualcomm NPU 性能表混用。
