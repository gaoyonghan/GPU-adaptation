carbon225/vit-base-patch16-224-hentai 用于三分类内容安全推理，类别顺序为 0 safe、1 suggestive、2 explicit。模型来源为 https://huggingface.co/carbon225/vit-base-patch16-224-hentai ，固定提交为 d072322cba55fb43164cb6c5621c0356337917cc。

weights/ 保存实际使用的 model.safetensors、config.json 和 preprocessor_config.json。source_manifest.json、SHA256SUMS 和 UPSTREAM_README.md 记录来源、校验值和上游说明。权重 SHA-256 为 3632f81d54279b64e87eb7ac7699683b3f370b9ed8f90dedca0d544e9c279621。服务器使用 https://hf-mirror.com 传输固定提交的文件。

数据来自项目共享 dataset/NSFW-MultiDomain-Classification/ 下现有的 5 个 Parquet 分片，共 26,483 条记录。入口直接读取内嵌图片，运行时准备来源清单、标签映射和评分输入。共享数据集位于项目 dataset/ 下。

| 原始标签 | 图片数 | 模型标签 |
|---|---:|---|
| 0 anime drawing | 5600 | 0 safe |
| 1 hentai | 4180 | 2 explicit |
| 2 neutral | 5503 | 0 safe |
| 3 porn | 5600 | 2 explicit |
| 4 sexy | 5600 | 1 suggestive |

inference/label_mapping.json 是实际读取的映射配置。映射后的类别计数为 safe 11103、suggestive 5600、explicit 9780。这是采用近似标签投影的外部评测，数据混合动漫与写实图像，训练数据重叠尚未独立核查。

使用 wk 统一环境，依赖及重建命令记录在 ../../environment/。默认参数为单卡 musa:0、FP32、batch size 16、4 个 CPU 数据加载进程和 2 次预热。MUSA_VISIBLE_DEVICES 只指定一张物理卡。

在项目根目录运行以下命令。先根据 mthreads-gmi 的输出选择空闲物理卡。

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
source "$HOME/.venvs/wk-musa-s5000/bin/activate"
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64"
export MUSA_VISIBLE_DEVICES=4
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python -I -u classification/wk/models/vit-base-patch16-224-hentai/inference.py
```

inference.py 是完整实验入口，依次完成数据准备、模型原生图像预处理、单卡预测、输出转换和公共 classification/evaluate.py 评分。预处理由仓库的 AutoImageProcessor 完成，输入转换为 RGB，按模型配置缩放至 224×224，并使用 0.5 均值和标准差归一化。

结果进入本模型 result/nsfw_multidomain_*/。每次运行使用独立目录。追加 --limit 33 可运行前 33 条记录，结果进入 result/smoke_*/；该选项按源文件顺序取样，局部样本可能只覆盖部分类别。

- predictions.jsonl 保存逐图三类排序、概率、原始标签和映射后的真值。
- dataset_manifest.json 保存分片 SHA-256、样本数、标签分布和映射规则。
- standardized_classification/ 保存公共评分需要的 annotations.json、predictions.json、protocol.json 和 metrics.json。
- inference_output.json 和 evaluation_summary.json 记录公共评分的输入及结果。
- summary.json 保存 Accuracy、Macro-F1、公共评分指标、GPU 同步计时和显存统计。
- run.log、status.json 和 run_record.json 保存控制台输出、完成或失败状态、命令及环境信息。
- result/preparation/ 保存环境、权重、数据读取和评分格式的准备核验记录。

分类评分的比例指标单位为 0 到 1，summary.json 的 top1_accuracy_pct 为百分比。三类任务的 Top-5 按公共评分协议标记为不适用。公共评测脚本负责评分，模型目录中保留输出转换代码。

前向计时在每批调用前后同步 MUSA，排除预热。elapsed_seconds 包含数据加载、预热和预测写盘；数据准备、模型加载和评分分别记录耗时。输入或运行失败时保留日志和部分结果，status.json 会记录错误。

重新下载或校验权重时运行以下命令。

```bash
python -I classification/wk/models/vit-base-patch16-224-hentai/inference/download_weights.py
python -I classification/wk/models/vit-base-patch16-224-hentai/inference/download_weights.py --verify-only
```
