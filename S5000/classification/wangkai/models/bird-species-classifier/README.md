# bird-species-classifier 单卡推理与评测

使用 [chriamue/bird-species-classifier](https://huggingface.co/chriamue/bird-species-classifier) 原生 Transformers EfficientNet 525 类分类器。统一入口 inference.py 完成权重检查、数据预处理、原生前向推理、标准输出转换，并调用项目公共 classification/evaluate.py 评测。

## 权重与目录

weights/ 包含固定 revision c8b211833491b1032250462c2b7e53e02f4de336 的 config.json、preprocessor_config.json、model.safetensors 和 SHA256SUMS。下载器逐文件校验大小和 SHA-256。默认使用 hf-mirror.com；可用 --endpoint https://huggingface.co 切换官方源。所有文件已存在且校验通过时，入口不访问网络。

inference/ 存放模型数据适配、输出转换、下载和运行记录代码。代码通过入口位置确定项目目录，不依赖个人绝对路径或软链接。共享数据集保留在项目 dataset/ 中。

## 环境

与 wk 其他模型共用 wk-musa-s5000，不创建第二套环境。依赖、创建命令、激活命令和模型映射直接维护在 classification/wk/environment/ 下的 README.md、wk-musa-s5000.txt、model_environment.csv 中。

以下命令在 S5000 的 Bash 终端执行。环境已准备好，无需重新安装。

```bash
PROJECT_DIR='/home/ecs-user/model inference for GPU adaptation'
VENV_DIR="$HOME/.venvs/wk-musa-s5000"
source "$VENV_DIR/bin/activate"
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VENV_DIR/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64"
export MUSA_VISIBLE_DEVICES=4
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd "$PROJECT_DIR"
```

MUSA_VISIBLE_DEVICES 只填写一张空闲物理卡的编号；可先用 mthreads-gmi 查看。选中的物理卡在进程内统一为 musa:0，入口检查仅一张卡可见。默认 FP32，batch size 32，8 个 CPU 数据加载进程。数据加载进程不增加 GPU 数量。

## 数据集

默认读取 dataset/bird-species-dataset/ 中的 test_labels.csv 和 test/：525 类，每类 5 张，共 2,625 张测试图。固定数据 revision c0144eee206ba31f965df45948898c9afba85933。可选 --split validation 使用另一个独立的 2,625 张验证图。

使用按物种名称与模型 id2label 完整对齐的已校验清单 class_id。source/birds.csv 的源 class id 顺序与当前模型多数类别不一致，不能直接拿它评分。清单还保留 source_class_id 和原始文件名，PARAKETT  AKULET 的源拼写已与图片文件夹及模型中的 PARAKETT  AUKLET 对齐。

入口校验 525 类词表、清单 SHA-256、所有图片路径和每类样本数；读取每张图片时校验其 SHA-256。图片以 RGB 输入原生 EfficientNetImageProcessor，按发布配置缩放到 260×260，使用配置内的 rescale、mean 和 std。保留原始图片，不用统一 ImageNet 标准差替换发布配置。

## 完整测试集运行

激活上述环境并选择单卡后，从项目根目录运行默认命令即可：

```bash
python -I -u classification/wk/models/bird-species-classifier/inference.py
```

显式写出全部参数的等价命令：

```bash
MODEL_DIR="$PROJECT_DIR/classification/wk/models/bird-species-classifier"
python -I -u "$MODEL_DIR/inference.py" \
  --input "$PROJECT_DIR/dataset/bird-species-dataset" \
  --split test --result-dir "$MODEL_DIR/result" \
  --device musa:0 --precision float32 --batch-size 32 --num-workers 8
```

只检查少量图片时追加 --limit 33；这属于流程检查，不能作为完整测试集准确率。最后一个批次不足 32 张时照常处理，不丢弃图片。

## 输出

每次完整测试在本模型 result/bird_test_*/ 下创建独立运行目录；验证集对应 bird_validation_*/，少量检查对应 smoke_*/。--result-dir 只允许指向本模型 result/ 或其子目录，避免写入其他模型。

- predictions.jsonl：逐图真实标签和原生 Top-5 类别、概率。
- standardized_classification/annotations.json、predictions.json、protocol.json：公共评分标准输入；真值来自独立数据清单，Top-5 顺序保持原生输出。
- standardized_classification/metrics.json：公共评分，包括 Top-1、Top-5、宏平均指标等；准确率单位为 0 到 1 的比例。
- inference_output.json、evaluation_summary.json：公共评分入口与汇总。
- summary.json：图像数、准确率百分比、模型和数据版本、预处理配置、单卡信息、显存及计时。
- run.log、status.json、run_record.json：控制台完整日志、进度/完成或失败状态、启动参数和运行记录。异常退出也保留日志与状态。

可由公共入口独立读取任意已完成的运行目录：

```bash
python -I -B classification/evaluate.py --run-dir "$MODEL_DIR/result/<本次运行目录>"
```

前向耗时在 GPU 同步后测量，排除首批额外预热；总循环耗时还包括数据加载、预热、图片校验及预测输出，公共评分另计。新增的 CPU 加载进程启动也计入循环耗时。

本模型的 525 个鸟类类别与 ImageNet-1K 不是同一标签空间，本实验使用对应鸟类测试集进行有意义的评测。完整测试结果以本次公共评分文件为准，不把模型卡的验证分数当成本机实验结果。

需要只验证已下载文件时运行：

```bash
python -I -B "$MODEL_DIR/inference/download_weights.py" --verify-only
```
