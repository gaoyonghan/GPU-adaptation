Rajaram1996/FacialEmoRecog 使用 ViT-Base 进行人脸表情分类。固定权重提交为 ee1c67a8a4f7d02dd5fe8e0b514009513a4d5b68。权重来自模型公开仓库，服务器通过 Hugging Face 镜像下载，文件大小和 SHA-256 均已锁定。[模型仓库](https://huggingface.co/Rajaram1996/FacialEmoRecog)

weights/ 保存实际使用的 pytorch_model.bin、config.json 和 preprocessor_config.json。source_manifest.json、SHA256SUMS 和 UPSTREAM_README.md 记录来源与校验信息。pytorch_model.bin 的 SHA-256 为 66e39e730324ea3494d76fe134f30b2bd3190db295d8476d20ace0a82cb7474e。

默认读取共享 dataset/FER2013/fer2013.csv，选择 Usage=PrivateTest 的 3,589 张图片。入口从原始像素列还原 48×48 灰度图，再转换为 RGB，并调用模型仓库的 AutoImageProcessor 缩放到 224×224、按 0.5 均值和标准差归一化。数据准备在 inference.py 的完整流程中自动完成。

模型的输出类别为 anger、contempt、disgust、fear、happy、neutral、sadness、surprise。FER2013 的标签按表情语义映射到模型编号。

| FER2013 标签 | 模型标签 |
|---|---|
| 0 angry | 0 anger |
| 1 disgust | 2 disgust |
| 2 fear | 3 fear |
| 3 happy | 4 happy |
| 4 sad | 6 sadness |
| 5 surprise | 7 surprise |
| 6 neutral | 5 neutral |

inference/label_mapping.json 是实际读取的映射配置。模型完整的八类排序用于评分。预测为 contempt 的测试样本计为错误。FER2013 没有 contempt 真值，公共评分按真值中出现的七类计算宏平均。模型卡关联 FER2013 训练数据，训练与评测样本的重叠尚未独立核查。

模型复用贡献者统一环境，版本清单和重建命令位于 ../../environment/。默认单卡 musa:0、FP32、batch size 16、4 个 CPU 数据加载进程及 2 次预热。MUSA_VISIBLE_DEVICES 指定一张空闲物理卡，入口检查可见 GPU 数量等于 1。

在项目根目录执行以下完整实验命令。

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
source "$HOME/.venvs/wk-musa-s5000/bin/activate"
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64"
export MUSA_VISIBLE_DEVICES=4
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python -I -u classification/wk/models/FacialEmoRecog/inference.py \
  --split PrivateTest --device musa:0 --precision float32 \
  --batch-size 16 --num-workers 4
```

inference.py 启动数据读取、模型加载、推理、输出转换和公共 classification/evaluate.py 评分。所有输出保存在本模型 result/ 下，每次运行创建独立目录。完整 PrivateTest 结果进入 result/fer2013_privatetest_*/，追加 --limit 33 可以运行前 33 条样本，结果进入 result/smoke_*/。--split 可选择 CSV 中的 Training、PublicTest 和 PrivateTest。

- predictions.jsonl 保存逐图八类排序和概率、FER2013 原始标签及映射后的真值。
- dataset_manifest.json 保存 CSV 的 SHA-256、源行索引说明、划分、计数和标签映射。
- standardized_classification/ 保存 annotations.json、predictions.json、protocol.json 和公共评分生成的 metrics.json。
- summary.json 保存 Top-1、Top-5、Macro-F1、公共评分结果、前向耗时、吞吐和显存统计。
- inference_output.json 与 evaluation_summary.json 记录评分输入与结果。
- run.log、status.json 和 run_record.json 记录输出、起止时间、命令参数和完成或失败状态。
- result/preparation/ 保存准备检查的日志与报告。

公共评分的比例指标单位为 0 到 1，summary.json 中 top1_accuracy_pct 与 top5_accuracy_pct 的单位为百分比。Macro-F1 的平均范围由公共协议的 observed_ground_truth_classes 定义。模型的八类原生排序直接参与 Top-5 评分。

前向计时在每批调用前后同步 MUSA，排除预热。elapsed_seconds 包含数据加载、预热和预测写盘；数据准备、模型加载和评分分别计时。所有路径通过项目和模型目录推导，默认运行从共享目录读取原始 CSV。

重新下载或校验权重时执行以下命令。

```bash
python -I classification/wk/models/FacialEmoRecog/inference/download_weights.py
python -I classification/wk/models/FacialEmoRecog/inference/download_weights.py --verify-only
```
