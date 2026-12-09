#!/usr/bin/env python3
"""One-GPU WD SwinV2 multilabel inference and shared classification scoring."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
from time import perf_counter

sys.dont_write_bytecode = True
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, Swinv2ForImageClassification

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parents[3]
REVISION = "b09fdef86a3f9d4bf974ccaa5c87dcf846d3a2fd"
MODEL = "p1atdev/wd-swinv2-tagger-v3-hf"
sys.path.insert(0, str(MODEL_DIR / "inference"))
from dataset import DanbooruDataset, sha256, ARCHIVE_SHA, REVISION as DATASET_REVISION
from image_processing_tagger import WDTaggerImageProcessor
from run_record import capture_output, resolve_result_dir, timestamp, update_status, write_json

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT_DIR / "dataset/danbooru2022/data/data-0001.zip")
    parser.add_argument("--result-dir", type=Path, default=MODEL_DIR / "result")
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--precision", choices=("float32",), default="float32")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0, choices=(0,))
    parser.add_argument("--warmup-batches", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    args = parser.parse_args()
    if args.batch_size<1 or args.warmup_batches<0 or (args.limit is not None and args.limit<1) or not 0<=args.threshold<=1:
        parser.error("Invalid batch size, warmup, limit or threshold.")
    try: root = resolve_result_dir(MODEL_DIR,args.result_dir)
    except ValueError as error: parser.error(str(error))
    root.mkdir(parents=True,exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="smoke_" if args.limit is not None else "danbooru_",dir=root))
    write_json(run/"run_record.json",{"model":MODEL,"revision":REVISION,"started_at":timestamp(),
        "python":sys.executable,"argv":[sys.executable,*sys.argv],"pid":os.getpid(),
        "options":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        "musa_visible_devices":os.environ.get("MUSA_VISIBLE_DEVICES")})
    update_status(run,state="running",phase="initializing",started_at=timestamp(),completed_images=0,pid=os.getpid())
    with capture_output(run):
        print(f"Results: {run}",flush=True)
        try: execute(args,run)
        except KeyboardInterrupt:
            update_status(run,state="interrupted",finished_at=timestamp(),exit_code=130)
            return 130
        except Exception as error:
            traceback.print_exc()
            update_status(run,state="failed",finished_at=timestamp(),exit_code=1,error_type=type(error).__name__,error=str(error))
            return 1
        update_status(run,state="completed",phase="completed",finished_at=timestamp(),exit_code=0)
    return 0

def execute(args,run):
    update_status(run,phase="checking_weights")
    subprocess.run([sys.executable,"-I","-B",str(MODEL_DIR/"inference/download_weights.py"),"--endpoint",args.endpoint],check=True)
    processor_file=MODEL_DIR/"inference/image_processing_tagger.py"
    if sha256(processor_file)!="b30b6cb1ba8aa889a07c6da77d76c97bdc5ba247ec11454d8f87653c263c2773":
        raise ValueError("Pinned processor source checksum mismatch.")
    weights=MODEL_DIR/"weights"
    config=AutoConfig.from_pretrained(weights,local_files_only=True)
    labels=[config.id2label[i] for i in range(config.num_labels)]
    if config.model_type!="swinv2" or config.num_labels!=10861 or config.problem_type!="multi_label_classification":
        raise ValueError("Unexpected native model configuration.")
    processor=WDTaggerImageProcessor.from_pretrained(weights,local_files_only=True)
    dataset=DanbooruDataset(args.input,processor,labels,args.limit)
    write_json(run/"tag_mapping_report.json",dataset.mapping_report)

    import torch_musa
    device=torch.device(args.device)
    if device.type!="musa" or device.index not in (None,0) or not torch.musa.is_available() or torch.musa.device_count()!=1:
        raise ValueError("Select exactly one physical GPU with MUSA_VISIBLE_DEVICES and use musa:0.")
    update_status(run,phase="loading_model",total_images=len(dataset),device=str(device),precision=args.precision)
    loader=DataLoader(dataset,batch_size=args.batch_size,shuffle=False,num_workers=0)
    started=perf_counter()
    model,info=Swinv2ForImageClassification.from_pretrained(weights,local_files_only=True,use_safetensors=True,
        torch_dtype=torch.float32,output_loading_info=True)
    incomplete={k:info[k] for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs") if info.get(k)}
    if incomplete: raise RuntimeError(f"Incomplete checkpoint load: {incomplete}")
    model.eval().to(device=device)
    torch.musa.synchronize(device)
    print(f"Loaded {MODEL} on {torch.musa.get_device_name(device)} in {perf_counter()-started:.2f}s; images: {len(dataset)}.",flush=True)

    bundle=run/"standardized_multilabel"
    bundle.mkdir()
    score_path=bundle/"scores.npy"
    scores=np.lib.format.open_memmap(score_path,mode="w+",dtype=np.float32,shape=(len(dataset),len(labels)))
    update_status(run,phase="inference")
    torch.musa.reset_peak_memory_stats(device)
    elapsed_start=perf_counter()
    forward_seconds=0.0
    processed=0
    with torch.inference_mode():
        for batch,pixels in enumerate(loader):
            pixels=pixels.to(device=device,dtype=torch.float32)
            if batch==0:
                for _ in range(args.warmup_batches): model(pixel_values=pixels)
            torch.musa.synchronize(device)
            t=perf_counter()
            logits=model(pixel_values=pixels).logits
            torch.musa.synchronize(device)
            forward_seconds+=perf_counter()-t
            if logits.shape!=(len(pixels),len(labels)) or not torch.isfinite(logits).all().item():
                raise ValueError("Invalid model logits.")
            probs=logits.float().sigmoid().cpu().numpy()
            scores[processed:processed+len(probs)]=probs
            processed+=len(probs)
            if processed%256 < len(probs) or processed==len(dataset):
                scores.flush()
                update_status(run,completed_images=processed)
                print(f"Processed {processed}/{len(dataset)}",flush=True)
    elapsed=perf_counter()-elapsed_start
    if processed!=len(dataset): raise RuntimeError("Incomplete inference.")
    scores.flush()
    del scores
    annotations={"categories":[{"id":i,"name":x} for i,x in enumerate(labels)],"samples":dataset.samples}
    write_json(bundle/"annotations.json",annotations)
    protocol={
        "schema":"model-eval/score-multilabel/v1","scoring_ready":True,"model":MODEL,
        "dataset":{"id":"animelover/danbooru2022","revision":DATASET_REVISION,"split":"data-0001.zip","archive_sha256":ARCHIVE_SHA},
        "evaluation":{"task":"multilabel_classification","category_ids":dataset.scope,"threshold":args.threshold,
          "threshold_comparison":">=","map_and_macro_f1_scope":"classes with at least one positive in evaluated images",
          "micro_f1_scope":"all evaluated classes","unlabeled_tags":"treated as negative"},
        "artifact_sha256":{"annotations.json":sha256(bundle/"annotations.json"),"scores.npy":sha256(score_path)},
        "completed_sample_ids":[x["sample_id"] for x in dataset.samples],
        "prediction_count":len(dataset.samples),
        "limitations":["Source tags can be incomplete; missing labels treated as negatives.",
                       "Rating tags excluded: archive provides no rating labels.",
                       "Out-of-vocabulary tags excluded; see tag_mapping_report.json.",
                       "Training overlap unknown; fixed shard is not a verified held-out set."],
    }
    write_json(bundle/"protocol.json",protocol)
    write_json(run/"inference_output.json",{"state":"completed","task":"classification","bundles":["standardized_multilabel"]})
    update_status(run,phase="scoring")
    start=perf_counter()
    subprocess.run([sys.executable,"-I","-B",str(PROJECT_DIR/"classification/evaluate.py"),"--run-dir",str(run)],check=True)
    scoring_seconds=perf_counter()-start
    metric=json.loads((bundle/"metrics.json").read_text())
    summary={"model":MODEL,"revision":REVISION,"dataset":"animelover/danbooru2022",
       "dataset_revision":DATASET_REVISION,"images":processed,"manifest_images":dataset.manifest_count,
       "is_full_split":args.limit is None,"visible_gpu_count":1,"musa_visible_devices":os.environ.get("MUSA_VISIBLE_DEVICES"),
       "device":str(device),"device_name":torch.musa.get_device_name(device),"precision":"float32",
       "threshold":args.threshold,"batch_size":args.batch_size,"num_workers":args.num_workers,
       "torch_version":torch.__version__,"torch_musa_version":version("torch-musa"),"transformers_version":version("transformers"),
       "metrics":metric["metrics"],"metric_scope":metric["scope"],"metric_unit":"fraction",
       "forward_seconds":forward_seconds,"mean_forward_ms_per_image":forward_seconds*1000/processed,
       "elapsed_seconds":elapsed,"scoring_seconds":scoring_seconds,
       "timing_note":"Synchronized forward excludes warmup; elapsed includes input preprocessing and probability storage, excludes dataset scan and scoring.",
       "peak_allocated_gib":torch.musa.max_memory_allocated(device)/1024**3,
       "predictions":"standardized_multilabel/scores.npy","evaluation":"standardized_multilabel/metrics.json",
       "mapping":"tag_mapping_report.json","log":"run.log","status":"status.json"}
    write_json(run/"summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__":
    raise SystemExit(main())
