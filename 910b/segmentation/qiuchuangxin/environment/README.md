# 分割环境说明 · 昇腾 910B

[模型索引](../README.md) · [分割任务](../../README.md) · [模型环境映射](model_environment.csv)

优先复用已挂载的本地环境。各模型 README 提供对应环境的激活、自检和运行命令；没有现成环境时，使用模型页的可选安装步骤和 `requirements-npu.txt`。

## 环境分组

| 环境路径（相对于 `ENV_ROOT`） | 模型数 | 使用范围 |
| --- | ---: | --- |
| `qiuchuangxin/seg-keras-cpu` | 7 | [Narsil__pet-segmentation](../Model/Narsil__pet-segmentation/README.md)、[SerdarHelli__Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net](../Model/SerdarHelli__Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net/README.md)、[Xenova__modnet](../Model/Xenova__modnet/README.md)、[keras-io__semantic-segmentation](../Model/keras-io__semantic-segmentation/README.md)、[onnx-community__BEN2-ONNX](../Model/onnx-community__BEN2-ONNX/README.md)、[onnx-community__BiRefNet-ONNX](../Model/onnx-community__BiRefNet-ONNX/README.md)、[onnx-community__BiRefNet_lite-ONNX](../Model/onnx-community__BiRefNet_lite-ONNX/README.md) |
| `qiuchuangxin/seg-medsam2-npu` | 1 | [wanglab__MedSAM2](../Model/wanglab__MedSAM2/README.md) |
| `qiuchuangxin/seg-pytorch-npu` | 53 | 常规 PyTorch 分割模型，完整列表见环境映射 |
| `qiuchuangxin/seg-pytorch-qiuchuangxin-candidate` | 2 | [Roboflow__rf-detr-segmentation](../Model/Roboflow__rf-detr-segmentation/README.md)、[tue-mps__coco_panoptic_eomt_large_640](../Model/tue-mps__coco_panoptic_eomt_large_640/README.md) |
| `qiuchuangxin/seg-vista-npu` | 1 | [nvidia__NV-Segment-CT](../Model/nvidia__NV-Segment-CT/README.md) |
| `qiuchuangxin/seg-yolo-npu` | 5 | [Ultralytics_yolov8n_seg](../Model/Ultralytics_yolov8n_seg/README.md)、[huyvux3005__manga109-segmentation-bubble](../Model/huyvux3005__manga109-segmentation-bubble/README.md)、[keremberke__yolov8m-pcb-defect-segmentation](../Model/keremberke__yolov8m-pcb-defect-segmentation/README.md)、[keremberke__yolov8n-pothole-segmentation](../Model/keremberke__yolov8n-pothole-segmentation/README.md)、[kitsumed__yolov8m_seg-speech-bubble](../Model/kitsumed__yolov8m_seg-speech-bubble/README.md) |
| `shared/npu-m04-feature5` | 1 | [ibm-granite__granite-geospatial-uki-flooddetection](../Model/ibm-granite__granite-geospatial-uki-flooddetection/README.md) |

## 加载已有环境

先按模型页选择 `ENV_DIR`，不要把所有模型统一切到同一环境。以下为 CLIPSeg 使用的环境示例。

```bash
PROJECT_ROOT="/your/mount/lijianxu"
ENV_ROOT="$PROJECT_ROOT/env"
ENV_DIR="$ENV_ROOT/qiuchuangxin/seg-pytorch-npu"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate"
```

PyTorch 环境可以执行模型页的 NPU 张量自检；OM/ACL 模型使用对应的 ACL 或 TensorFlow 导入自检，实际 NPU 执行由单样本推理确认。

## 容器和迁移条件

容器需要可访问的 910B 设备，以及与宿主驱动兼容的 CANN Toolkit。已有环境使用 CANN 8.5.0；`CANN_ENV` 由容器实际安装位置决定。项目整体更换挂载点时，修改 `PROJECT_ROOT`，保留 `env/` 中共享基础环境和派生环境之间的相对布局。

派生环境可能使用 `env/shared/npu-m05-feature4` 或其他共享基础环境。不要仅复制单个 venv 而丢弃其基础安装。环境路径和依赖清单按模型环境映射选择。

## 模型运行时差异

- 常规 PyTorch、专用 YOLO、Medical-SAM2、VISTA 和候选运行环境分别保留；精度使用模型页原有设置。
- TensorFlow 模型在 CPU 上进行预处理，NPU 使用已编译 OM 和 CANN ACL。ONNX 来源的模型同样按各自 OM/ACL 路线运行。
- 有 OM 资产时直接运行；需要重编译时使用模型页中的固定输入尺寸、精度和目标芯片参数。环境自检不代替 OM 加载和实际模型执行验证。

## 可选依赖重建

模型级清单位于 `Model/<模型名>/requirements-npu.txt`，相对于本环境目录为 `../Model/<模型名>/requirements-npu.txt`。安装步骤见模型 README 的“可选：新建环境”。离线 wheel 需要匹配架构、Python、框架和 CANN，并包含传递依赖。安装后执行依赖检查、运行时自检和单样本检查。

映射中的 `existing_runtime_recorded` 表示已有环境和历史运行记录，不表示已在干净容器完成依赖重建。历史记录保存在各模型的适配说明和结果目录；依赖清单不作为完整可重建锁定文件的承诺。
