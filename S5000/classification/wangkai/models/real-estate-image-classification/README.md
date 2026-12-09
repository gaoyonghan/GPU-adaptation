# real-estate-image-classification

权重来源 https://huggingface.co/andupets/real-estate-image-classification ，固定提交 ae8cbb24f5c7f864d1d9615b2bc4b6945601218e。weights/ 保存权重与校验清单。环境使用 ../../environment/wk-musa-s5000.txt。

默认读取共享 dataset/MIT-Indoor67/test 与 test_labels.csv，共 98 张 MIT 官方测试清单图片。包含浴室、卧室、餐厅、厨房、客厅五类。模型七个输出全部保留，预测为两类外立面均计为错误。两类外立面没有测试真值，不能评估其召回率。训练图片重叠未独立核查。

从项目根目录激活 wk 环境，设置 MUSA_VISIBLE_DEVICES 为一张空闲物理卡后运行 python -I -u classification/wk/models/real-estate-image-classification/inference.py。入口读取数据、预处理、推理、转换并调用公共 classification/evaluate.py。结果写入本模型 result/ 的独立目录，包含 predictions.jsonl、summary.json、standardized_classification/metrics.json、run.log 与状态记录。--limit 可限制测试图片数。
