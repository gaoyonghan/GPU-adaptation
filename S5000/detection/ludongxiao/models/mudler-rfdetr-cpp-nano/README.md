# mudler/rfdetr-cpp-nano 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/mudler-rfdetr-cpp-nano/weights/`。

```bash
bash detection/run-s5000.sh 'mudler-rfdetr-cpp-nano' "$GPU" smoke
```

使用发布者推荐的原始 `rfdetr-nano-f16.gguf`，复用数据盘上的 COCO2017 `val2017` 全部 5,000 张原图与官方实例标注。模型固定到修订 `c3dc0c037df499f5503545247df6618415fca643`。 [上游权重与模型卡](https://huggingface.co/mudler/rfdetr-cpp-nano/tree/c3dc0c037df499f5503545247df6618415fca643)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 47.647523% | 66.281037% | 34.098192 ms/张 |

GGUF 元数据给出 384×384 输入、patch size 16、2 个解码器层和 300 个查询。本次以 GGUF 内的配置为准，沿用该权重的原版 stb 缩放和 ImageNet 归一化。原版 C++ 后处理取每个查询得分最高的类别，映射到 COCO 的 80 个有效类别。评测保留全部正分候选，使用项目统一 COCO bbox 协议。

推理使用 MUSA 5.2、batch=1、物理卡 7 和 8 个 ggml CPU 线程。原生 MUSA 前向在返回前同步，包括图间传输、候选选择和由 CPU 执行的可变形注意力采样。计时从预处理后的输入开始，到原始类别和边框输出返回为止。首图预热 20 次，最终后处理和评分在计时之外。

## 构建与复跑

`build.sh` 使用 `sources/` 下的源码存档和本地 CMake 3.31.10，构建 MUSA 版需主机已有 MUSA 5.2 SDK、GCC 11.4 和 Ninja。源码及权重可用 `sha256sum -c sources.sha256` 核对。 [rf-detr.cpp 修订](https://github.com/localai-org/rf-detr.cpp/tree/98d0f381b832ef08a608b65c7dd78db066ed8b9a) · [ggml 修订](https://github.com/ggml-org/ggml/tree/e705c5fed490514458bdd2eaddc43bd098fcce9b)

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/mudler-rfdetr-cpp-nano'
bash "$model/build.sh" musa
run="$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
score_python="$HOME/workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10"
MUSA_VISIBLE_DEVICES=7 python3 "$model/inference.py" --output-dir "$run" &&
    "$score_python" detection/evaluate.py --run-dir "$run"
```

`--limit 10` 可快速验证入口。使用 `bash "$model/build.sh" cpu` 构建 CPU 对照版，再传入 `--device cpu`。

本次产物位于 `result/coco2017_val_20261204T023206_142425810Z/`，包含原图像素 `xywh` 预测、逐图计时、标准评分 JSON 和结果摘要。 [结果摘要](result/coco2017_val_20261204T023206_142425810Z/summary.txt) · [评分 JSON](result/coco2017_val_20261204T023206_142425810Z/standardized_detection/metrics.json)

`delivery_audit.json` 记录原图逐个校验和 CPU 对照。对照使用前 10 张原图，置信度超过 0.5 的 49 个预测框按图和类别一一匹配，最小 IoU 为 0.998027，置信度最大绝对差为 0.003523。 [交付核验](result/coco2017_val_20261204T023206_142425810Z/delivery_audit.json)
