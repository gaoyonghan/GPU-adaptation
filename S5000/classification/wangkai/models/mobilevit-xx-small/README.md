# apple/mobilevit-xx-small

ImageNet-1K 单标签分类。模型输出 1,000 类，最终输入为 256×256。使用仓库自带的图像处理器完成缩放、中心裁剪、像素缩放和 BGR 通道转换。

权重来源为 [apple/mobilevit-xx-small](https://huggingface.co/apple/mobilevit-xx-small)，固定 revision 为 6703997f9e940e312a04b8b7c26463d631c0d1f8。weights/pytorch_model.bin 的 SHA-256 为 9d11a44822385937be46ecfa81757e306e47143323cba5cdc09a3b48966fe22a。

## 环境和运行

使用贡献者统一环境 ~/.venvs/wk-musa-s5000。创建和恢复环境的完整命令见 ../../environment/README.md，依赖版本见 ../../environment/wk-musa-s5000.txt。

```bash
PROJECT_DIR='/home/ecs-user/model inference for GPU adaptation'
MODEL_DIR="$PROJECT_DIR/classification/wk/models/mobilevit-xx-small"
source "$HOME/.venvs/wk-musa-s5000/bin/activate"
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64"
export MUSA_VISIBLE_DEVICES=4
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

python -I -u "$MODEL_DIR/inference.py" \
  --input "$PROJECT_DIR/dataset/imagenet-1k/val" \
  --result-dir "$MODEL_DIR/result" \
  --device musa:0 --precision float32 --batch-size 32 --num-workers 8
```

MUSA_VISIBLE_DEVICES 选择一张空闲物理显卡，脚本使用映射后的 musa:0。验证集真值来自数据目录旁的 hf_labels.csv，分类编号与 imagenet1k_synsets.txt 对应。

## 输出

inference.py 负责完整推理、格式转换和调用项目的 classification/evaluate.py 进行公共单标签评分。模型专用辅助代码位于 inference/。

所有运行输出都保存在本模型 result/ 及其子目录。--result-dir 仅接受该目录或其子目录。

每次完整实验生成独立的 result/imagenet_val_*/。追加 --limit 33 可做小批量检查，结果进入 result/smoke_*/。

- predictions.jsonl 保存逐图原生 Top-5 预测。
- summary.json 保存 Top-1/Top-5 百分比、吞吐量、同步前向耗时和峰值显存。
- standardized_classification/ 保存 annotations.json、predictions.json、protocol.json 和 metrics.json。公共评分的准确率单位为 0 到 1 的比例。
- inference_output.json 和 evaluation_summary.json 记录推理输出及公共评分状态。
- run.log 自动保存终端输出、公共评分输出和异常回溯。
- status.json 记录运行阶段、已完成图片数、完成或失败状态及起止时间。
- run_record.json 保存启动命令、参数、Python 路径、进程号和显卡选择。

同步前向计时排除预热。elapsed_seconds 包含数据加载、预热和原生预测写盘；scoring_seconds 单独记录公共评分耗时。
