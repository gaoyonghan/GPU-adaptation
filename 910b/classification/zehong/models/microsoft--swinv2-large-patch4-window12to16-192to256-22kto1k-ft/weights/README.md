<!-- current-weights -->
当前部署资产以模型上一级的assets.json为准。下文若记录旧地址，仅用于来源追溯，不是当前运行依赖。发布时保留实际权重、配置、源码及清单注明的嵌套骨干。

模型：microsoft/swinv2-large-patch4-window12to16-192to256-22kto1k-ft。完整HF配置+权重、timm safetensors或Fastai model.pkl放此目录，亦可--weights覆盖。暂不搬迁原权重；/data为AFS，/aoss为AOSS。
