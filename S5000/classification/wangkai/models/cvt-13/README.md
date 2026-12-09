# microsoft/cvt-13

权重来源 https://huggingface.co/microsoft/cvt-13 ，固定提交 84e365a5f6a5ca987486abb25f3d8e5265cdc44d。weights/ 包含模型文件及 SHA-256 清单。模型使用仓库 AutoImageProcessor。

共享数据集为 dataset/imagenet-1k/val，标签来源为同目录 hf_labels.csv 和 imagenet1k_synsets.txt。默认处理验证集 50,000 张图，输入按仓库处理器配置预处理。模型类别为 ImageNet-1K 1,000 类。

使用 ../../environment/README.md 所述 wk-musa-s5000 环境，设置 MUSA_VISIBLE_DEVICES 为一张空闲物理卡，从项目根目录运行 python -I -u classification/wk/models/cvt-13/inference.py --device musa:0 --precision float32 --batch-size 32 --num-workers 8。

入口负责数据读取、预处理、推理、结果转换和调用公共 classification/evaluate.py。结果保存在本模型 result/ 的独立运行目录，包含 predictions.jsonl、summary.json、standardized_classification/metrics.json、run.log 和运行状态。--limit 33 可运行小批量检查。模型和数据版本、计时及显存记录在运行结果中。
