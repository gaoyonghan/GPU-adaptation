# pedestrian_gender_recognition

NTQAI/pedestrian_gender_recognition，BEiT 二分类，固定权重 revision 5bbae752fe1c7793c43f727b94198f385e53e2a6。权重保存在 weights/，入口检查大小和 SHA-256；使用模型原生 RGB 224×224 预处理。

共享数据集 dataset/FairFace/val.pt，固定 revision 1b19d5ff144c0f77eed8860583d1bad21a645559。验证集 10,954 张，包括 Female 5,162 张及 Male 5,792 张；按名字映射模型 Female=0、Male=1。使用限制类加载器读取简单类型，并先核验完整源文件 SHA-256。

FairFace 为人脸图像，模型在 PETA 行人数据上微调；所得指标反映模型与 FairFace 二分类标注的一致性，并非 PETA 行人测试结果。训练重合未知。

使用 classification/wk/environment/ 的 wk-musa-s5000.txt。选择一张空闲物理卡，按环境 README 激活后从项目根目录运行：

    python -I -u classification/wk/models/pedestrian_gender_recognition/inference.py

默认 FP32、batch size 32、数据加载进程 0。--limit 33 可检查小批量，含两个类别。统一入口完成推理、转换并调用 classification/evaluate.py。结果位于本模型 result/fairface_validation_*/ 或 result/smoke_*/：predictions.jsonl、summary.json、standardized_classification/metrics.json、run.log、status.json、run_record.json。二分类 Top-5 不适用。
