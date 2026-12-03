# keremberke/yolov8n-hard-hat-detection

## A100 全量评测

历史 A100 评测使用 **Hard Hats v2 valid（keremberke/hard-hat-detection）**，共 3,962 张。数据目录位于制品根目录的 `dataset/keremberke-hard-hat-detection-v2-valid/`。依赖版本见[环境说明](../../environment/README.md)和[本项目依赖](../../environment/yolov8n-hard-hat-detection.txt)。

在 A100 终端指定已挂载的制品根目录，再执行桶内的[启动脚本](sources/run_a100_original_valid_and_upload.sh)。脚本从挂载读取权重、验证数据及所需的配套资源，并将新结果写回桶内。

```bash
export A100_ARTIFACTS='/data/model inference for GPU adaptation'
model="$A100_ARTIFACTS/detection/ludongxiao/models/yolov8n-hard-hat-detection"
bash "$model/sources/run_a100_original_valid_and_upload.sh"
```

历史全量结果位于 `detection/ludongxiao/models/yolov8n-hard-hat-detection/result/a100_hard_hats_v2_valid_20261203T130512_7494/`。该次回写清单记录了 20 个结果文件。

GitHub 中的 `weights/` 和 `result/` 由空的 `.gitkeep` 保留。原始项目说明见[存储桶版本说明](sources/README_bucket.md)。
