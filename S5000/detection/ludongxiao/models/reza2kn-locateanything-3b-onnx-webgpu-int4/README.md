# LocateAnything-3B INT4 在 S5000 上的 RefCOCO 评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/reza2kn-locateanything-3b-onnx-webgpu-int4/weights/`。

```bash
bash detection/run-s5000.sh 'reza2kn-locateanything-3b-onnx-webgpu-int4' "$GPU" smoke
```

模型固定到 `Reza2kn/LocateAnything-3B-ONNX-WebGPU-INT4` 修订 `f2cf103aa87708f190d52752934d89b9ce725404`。使用发布者的 INT4 视觉图、KV 语言图、INT4 输出层和独立的 INT4 输入嵌入表。全部大文件已按发布 SHA-256 校验。 [上游权重](https://huggingface.co/Reza2kn/LocateAnything-3B-ONNX-WebGPU-INT4/tree/f2cf103aa87708f190d52752934d89b9ce725404)

数据使用 `jxu124/refcoco-benchmark` 修订 `2f2f892835bbf44b4db81f1c4ad6d46a3e9e4359` 的 `refcoco_unc_val`，覆盖 1,500 张图和 10,834 条指代表达。处理脚本从固定版本的 parquet 提取原图字节及原始标注，每条表达对应一个判断目标。 [数据集](https://huggingface.co/datasets/jxu124/refcoco-benchmark/tree/2f2f892835bbf44b4db81f1c4ad6d46a3e9e4359)

| 短语级 AP（IoU 0.50–0.95） | 短语级 AP50 | 平均前向耗时（同图批内摊销） | RefCOCO Acc@0.5 |
|---:|---:|---:|---:|
| 34.560270% | 51.071543% | 317.240031 ms/条 | 69.217279% |

原生 WebGPU 1.32.0 与插件 0.6.0 在 S5000 上通过了独立的 FP32 和 INT4 矩阵乘验证。完整视觉图在固定网格探测中超时，语言图在真实输入上出现非有限 logits。评测采用发布版相同权重的混合执行。INT4 视觉图由 ONNX Runtime CPU 执行，图像按导出图的 14×20 patch 网格缩放至 280×196（宽×高）。语言塔从原始 ONNX 的 INT4 数据与量化参数解量化到 FP32，由 Qwen2 实现在 MUSA 上进行贪心解码。 [模型的参考 WebGPU 演示](https://huggingface.co/spaces/Reza2kn/LocateAnything-3B-WebGPU)

前 3 张图各取首条表达做数值对照。发布版 ONNX CPU 路径采用权重图自带的 INT8 激活计算选项，产生两条完全一致的框和一条坐标不同的框。CPU ONNX 改用 FP32 激活后，三条预测框均与 MUSA 一致。

每条表达取 64 个 token 内的首个有效定位框。Acc@0.5 统计定位框与标注框的 IoU 达到 0.5 的表达比例。为计算项目统一 AP 和 AP50，每条表达作为一个独立样本，四个坐标 token 的 softmax 概率几何均值作为预测框分数。前向时间为视觉塔与语言塔同步调用的测量时间，按同图表达批次摊销，包含语言运行时必要的张量传输。四张 S5000 分别执行互不重叠的分片。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/reza2kn-locateanything-3b-onnx-webgpu-int4'
bash "$model/run_musa.sh"
```

运行脚本使用物理卡 4–7 和数据盘共享目录 `dataset/refcoco-benchmark`。用 `--stop 3 --first-query` 可检查入口。 [依赖清单](../../environment/locateanything-int4-musa.txt)

本次运行目录为 `result/refcoco_unc_val_musa_20261204T084817_984716602Z/`。统一评测和逐条核验覆盖 10,834 条表达，全部原图 SHA-256 一致。 [结果摘要](result/refcoco_unc_val_musa_20261204T084817_984716602Z/summary.txt) · [RefCOCO 指标](result/refcoco_unc_val_musa_20261204T084817_984716602Z/grounding_metrics.json) · [评分 JSON](result/refcoco_unc_val_musa_20261204T084817_984716602Z/standardized_detection/metrics.json) · [交付核验](result/refcoco_unc_val_musa_20261204T084817_984716602Z/delivery_audit.json)
