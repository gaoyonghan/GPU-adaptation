# timm/resnet18.a1_in1k

固定 revision 491b427b45c94c7fb0e78b5474cc919aff584bbf。原始模型权重及 config 位于 weights/，逐文件核验完整 SHA-256；timm.create_model 创建 ResNet18，Safetensors 全参数 strict=True 加载，不使用另一训练配方的权重。

默认共享 ImageNet-1K 验证集 dataset/imagenet-1k/val，共 50,000 张、1,000 类；独立标注为 hf_labels.csv 和 imagenet1k_synsets.txt。采用配置的测试预处理：resolve_model_data_config(use_test_size=True)，288×288、test_crop_pct=1.0、bicubic、ImageNet 均值/标准差。训练分辨率 224 不用于本次测试，实际参数记录 summary.json。

共用 classification/wk/environment/wk-musa-s5000.txt。按环境 README 激活并选择一张空闲物理 GPU，从项目根目录运行：

    python -I -u classification/wk/models/resnet18.a1_in1k/inference.py

默认 FP32、batch 32、0 数据加载进程；--limit 33 可检查小批量。统一入口完成权重检查、原生 timm 预处理、推理、转换及公共 classification/evaluate.py 评分。所有输出仅在本模型 result/imagenet_val_*/ 或 result/smoke_*/，包括逐图预测、summary、标准公共评分、run.log、status.json、run_record.json。
