# OpenIXCLab/SeC-4B

[模型主页](https://huggingface.co/OpenIXCLab/SeC-4B) · [环境](../../environment/README.md) · [公共运行说明](../../README.md)

## 环境恢复与激活

以下命令从项目根目录执行。首次部署，或 `/opt/venvs` 中该环境丢失时，先运行恢复器；它校验本目录的压缩包并解压到 `/opt/venvs`，目标环境已存在时会跳过，不会覆盖。

```bash
cd mask-generation/lirongfu
/usr/bin/python3.10 environment/activate_venv.py venv
cd ../..
```

恢复器只解压然后退出，不会激活当前终端。每个新终端都要执行以下激活命令，随后再运行本 README 后面的模型命令：

```bash
source /opt/venvs/mask-eval/bin/activate
export PATH="/opt/node-v20.19.5/bin:$PATH"
export MASK_NODE_BINARY=/opt/node-v20.19.5/bin/node
source /opt/venvs/mask-eval/bin/activate
export PATH="/opt/node-v20.19.5/bin:$PATH"
export MASK_NODE_BINARY=/opt/node-v20.19.5/bin/node
source mask-generation/lirongfu/environment/activate.sh
```

当前模型的推理包和指标保存在 `result/`；恢复环境不会改动模型权重、数据集或既有结果。完整环境说明见[环境 README](../../environment/README.md)。



## 数据与配置

| 项目 | 设置 |
|---|---|
| 数据集 | [OpenIXCLab/SeCVOS](https://huggingface.co/datasets/OpenIXCLab/SeCVOS) |
| 目录 | `dataset/SeCVOS/` |
| 划分 | 已有固定验证视频清单，逐对象视频分组。 |
| 样本范围 | 历史评分单元 31,514；前向帧计数 28,189 |
| 年份 | 2025（数据论文首次预印本） |
| 处理方式 | 逐视频、逐帧传播 |

与语言引导视频对象分割任务一致；记录固定视频和对象清单以便重评分。

## 推理与评分

从项目根目录执行，先激活任务 Python 环境：

```bash
source /opt/venvs/mask-eval/bin/activate
export PATH="/opt/node-v20.19.5/bin:$PATH"
export MASK_NODE_BINARY=/opt/node-v20.19.5/bin/node
source mask-generation/lirongfu/environment/activate.sh
python mask-generation/lirongfu/models/OpenIXCLab__SeC-4B/inference.py --device cuda
python mask-generation/evaluate.py --run-dir mask-generation/lirongfu/models/OpenIXCLab__SeC-4B/result/SeCVOS_OpenIXCLab__SeC-4B_coco
```

推理命令导出预测包和计时；添加 `--evaluate` 可在同一次运行中评分。历史运行可通过包内 `runs/<运行编号>/` 选择。

权重在 `weights/best_model.pth`，配置和源码清单在 `inference/`。输出保存在本模型 `result/`：运行日志与前向计时位于 `runs/`，标注、预测、协议和包内指标位于 `SeCVOS_OpenIXCLab__SeC-4B_coco/`。全量 `--evaluate` 成功后还会更新 `results.json` 和 `inference_time.json`。

主指标为 mIoU，样本聚合和提示规则见[数据协议](../../docs/datasets.md)。

## 自定义输入

将下面内容保存为 `request.json`，替换其中路径和提示：

```json
{
  "kind": "video-mask",
  "frames_dir": "dataset/example/frames",
  "initial_masks_dir": "dataset/example/initial_masks"
}
```

```bash
python mask-generation/lirongfu/models/OpenIXCLab__SeC-4B/inference.py --request request.json --device cuda
```

视频帧按 `视频名/帧名.jpg` 组织，初始二值掩码按 `视频名/对象ID/帧名.png` 组织。
仅需初始提示掩码。原生视频运行器使用 `cuda` 或 `cuda:0`。
连续请求可使用共用说明中的常驻服务；请求模式不执行基准评分。
