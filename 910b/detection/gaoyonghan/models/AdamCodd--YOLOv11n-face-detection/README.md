# AdamCodd/YOLOv11n-face-detection · 昇腾 910B

在模型目录使用 Linux x86_64、Python 3.11 和已安装的 CANN 8.5.0。

~~~bash
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
source "${CANN_ROOT:-/usr/local/Ascend/cann}/set_env.sh"
~~~

OpenCV 需要系统提供 libGL。模型使用
[原作者的 model.pt](https://huggingface.co/AdamCodd/YOLOv11n-face-detection/resolve/main/model.pt)，
放在模型内的 weights/AdamCodd/YOLOv11n-face-detection/model.pt。
核验 SHA-256 为
f5b3aaa834fd0acde177a0e84577458baa079d1ae5e9f500a9d03ca7d3a54c81。

将 widerface_val 放在平台根目录的 dataset 下，保留 data/WIDER_val.zip 和
eval_tools 中的官方标注。默认从模型目录的相对路径 ../../../../dataset 读取共享数据集。数据集另有位置时可设置 MODEL_DATASET_ROOT。

~~~bash
python inference.py --phase smoke --max-images 10
python ../../../evaluate.py --run-dir "$PWD/result/run_smoke"
~~~

已有冒烟结果时，用 --output-root 指定一个新目录，例如 result/run_smoke_002，
并将评分命令指向同一个新目录。--show-command 可以检查展开后的路径。
原生预测为 m026/predictions.jsonl，COCO 评分为 m026/score_coco/metrics.json。

全量入口 python inference.py --phase full 默认创建 result/run_910b_001，
运行 3226 张图并生成原生 WIDER FACE Easy、Medium、Hard AP。
首次运行全量前，在 Linux 环境用支持 Python 3.11 的 C 编译器及头文件编译评分扩展。

~~~bash
(cd inference/native/assets/widerface_evaluator && python setup.py build_ext --inplace)
~~~

[昇腾适配与验证记录](NPU_ADAPTATION.md)
