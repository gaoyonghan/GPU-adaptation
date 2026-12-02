# 环境
依赖清单来自本机实际快照，不代表77模型已全部验证兼容。
优先使用统一UMind_agent候选环境，逐模型映射见model_environment.csv；另一份清单仅供历史对照。
```bash
python3.10 -m venv .venvs/zhoujianjie
source .venvs/zhoujianjie/bin/activate
pip install -r zero-shot-classification/zhoujianjie/environment/UMind_agent.txt
python zero-shot-classification/zhoujianjie/models/openai__clip-vit-base-patch32/inference.py
```
CUDA版torch需要对应cu124安装源。SigLIP2等新模型兼容性待验证，不擅自改已冻结预处理。
