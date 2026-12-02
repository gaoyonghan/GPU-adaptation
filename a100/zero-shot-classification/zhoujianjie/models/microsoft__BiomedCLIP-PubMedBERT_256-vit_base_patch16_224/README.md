# microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224

权重：本目录 weights/，实际文件，无外部挂载依赖。
数据：项目根 dataset/；索引：原生协议待迁移。
状态：catalogued_native_protocol_port_pending。入口已通过路径与语法检查，迁移后的完整 GPU 推理待验证。

从项目父目录 /data/model inference for GPU adaptation 执行：
```bash
python zero-shot-classification/zhoujianjie/models/microsoft__BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/inference.py
python zero-shot-classification/zhoujianjie/models/microsoft__BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/inference.py --check-inputs
```
默认命令运行模型配置中的评测路线。使用 --check-inputs 查看入口、依赖及历史结果映射。
输出：result/<时间戳>/ 下的预测、真值、运行信息、评分包和指标；历史证据在result/history/。
环境：../../environment/model_environment.csv；A100兼容性尚未验证。
