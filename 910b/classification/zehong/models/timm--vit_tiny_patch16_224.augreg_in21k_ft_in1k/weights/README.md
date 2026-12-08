<!-- current-weights -->
当前部署资产以模型上一级的assets.json为准。下文若记录旧地址，仅用于来源追溯，不是当前运行依赖。发布时保留实际权重、配置、源码及清单注明的嵌套骨干。

# 本地权重
默认引用现存资产 `/data/lijianxu/hf_cache/models--timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k/snapshots/7d3afdd0cf93ad84d986eb2d6bcc5812ebd0b106`，不复制大文件、不联网下载。可用 `--weights` 覆盖；HF模型传完整快照目录，timm传权重文件或目录。
