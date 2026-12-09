from pathlib import Path
import shutil,csv
P=Path('/home/ecs-user/model inference for GPU adaptation')
M=P/'classification/wk/models/clip-ViT-B-32-vision'
base=P/'classification/wk/models/vit_base_patch16_224.augreg2_in21k_ft_in1k'
for n in ['imagenet_eval.py','run_record.py','output_format.py']:
 shutil.copy2(base/'inference'/n,M/'inference'/n)
fmt=(M/'inference/output_format.py').read_text()
fmt=fmt.replace('timm/vit_base_patch16_224.augreg2_in21k_ft_in1k','Qdrant/clip-ViT-B-32-vision').replace('nvidia/mit-b5','Qdrant/clip-ViT-B-32-vision')
fmt=fmt.replace('Pretrained ImageNet-1K classifier; native Top-5 ranking preserved.','Zero-shot ImageNet classification. Original Qdrant ONNX parameters mapped to PyTorch MUSA; matching CLIP text tower cached on CPU; one fixed template; no validation label fitting.')
(M/'inference/output_format.py').write_text(fmt)
s=(base/'inference.py').read_text()
s=s.replace('063c6c38a5d8510b2e57df480445e94b231dad2c','e0c24ed0fa57fa3e4f97f30de74c51d944036ace')
s=s.replace('timm/vit_base_patch16_224.augreg2_in21k_ft_in1k','Qdrant/clip-ViT-B-32-vision')
s=s.replace('from download_weights import FILES, matches','from artifacts import ensure_artifacts')
start=s.index('    required = ("config.json", "model.safetensors")')
end=s.index('    import torch_musa',start)
s=s[:start]+'    artifact_manifest = ensure_artifacts(weights)\n\n'+s[end:]
s=s.replace('processor = Processor(model.data_config)','processor = Processor(weights)')
s=s.replace('timm canonical ordering','CLIP zero-shot text feature ordering')
s=s.replace('default=8)','default=4)')
s=s.replace('"attention_implementation": "eager; timm fused_attn disabled",','"attention_implementation": "transformers eager",\n        "evaluation_protocol": "ImageNet zero-shot classification; single fixed template",\n        "execution_backend": "PyTorch MUSA, original ONNX parameters mapped without replacement",\n        "artifact_manifest": artifact_manifest,\n        "text_features": "CPU-precomputed, normalized; no GPU text encoding",')
s=s.replace('GPU-synchronized forward timing excludes warmup; elapsed time includes warmup, data loading and output.','GPU-synchronized image encoder + normalization + cosine classification; excludes warmup and cached CPU text preparation; elapsed includes warmup, loading and output.')
(M/'inference.py').write_text(s)
env=P/'classification/wk/environment'
(env/'clip-vision-extra.txt').write_text('onnx==1.17.0\nonnxruntime==1.20.1\nflatbuffers==25.2.10\nprotobuf==5.29.5\ncoloredlogs==15.0.1\nhumanfriendly==10.0\n')
(env/'wk-clip-vision.txt').write_text('-r wk-musa-s5000.txt\n# Install ONNX CPU preparation tools into model-local inference/runtime, see README.\n-r clip-vision-extra.txt\n')
mapping=env/'model_environment.csv'
rows=list(csv.DictReader(mapping.open()));rows=[r for r in rows if r['model']!='clip-ViT-B-32-vision'];rows.append({'model':'clip-ViT-B-32-vision','environment_file':'wk-clip-vision.txt'})
with mapping.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['model','environment_file']);w.writeheader();w.writerows(rows)
readme=env/'README.md'
text=readme.read_text()
if '## clip-ViT-B-32-vision' not in text:
 text+='''\n## clip-ViT-B-32-vision\n\nUses the existing wk-musa-s5000 virtual environment for PyTorch MUSA, Transformers 4.51.3, timm 1.0.24 and safetensors. wk-clip-vision.txt is the complete dependency specification (base plus CPU preparation extras). Keep shared packages unchanged: install clip-vision-extra.txt using `python -m pip install --no-deps --target "../models/clip-ViT-B-32-vision/inference/runtime" -r clip-vision-extra.txt` from this environment directory. These extras are loaded only by the model CPU preparation process. onnxruntime==1.20.1 is CPU-only and is never reported as GPU inference.\n\nActivate `/home/ecs-user/.venvs/wk-musa-s5000/bin/activate`, export MUSA_HOME=/usr/local/musa and the venv/MUSA library paths, select exactly one GPU with MUSA_VISIBLE_DEVICES, then run the model inference.py with --device musa:0. See the model README for the complete smoke + full command. No new training or GPU run was performed during preparation.\n'''
 readme.write_text(text)
print('Unified entry point, shared scorer, environment mapping installed')
