"""S5000 inference for the A100 Cashbox primary explicitness protocol."""
import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path
import time

from shared.s5000_batch04_special import save_bundle
from shared.s5000_hf_clip import PROJECT, read
from shared.s5000_wave3 import make_openclip

def main(directory):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="musa:0",choices=["musa:0"])
    parser.add_argument("--phase",default="full",choices=["smoke","full"])
    parser.add_argument("--output-root",required=True,type=Path)
    args=parser.parse_args()
    run=args.output_root.resolve()
    if run.parent != directory/"result" or run.exists():
        parser.error("Choose a new result directory")
    import pyarrow.parquet as parquet
    from PIL import Image
    import torch
    import torch_musa

    weights=directory/"weights"
    config=read(directory/"model_config.json")
    receipt=read(weights/"download_receipt.json")
    if config["revision"] != receipt["revision"]:
        raise ValueError("A100 checkpoint revision differs")
    dataset=PROJECT/"dataset/nsfw_cashbox_v6"
    shards=read(directory/"inference/s5000/cashbox_shards.json")
    if len(shards) != 7 or any((dataset/item["path"]).stat().st_size != item["size"] for item in shards):
        raise ValueError("Incomplete Cashbox shard inventory")
    device=torch.device(args.device)
    torch.set_num_threads(2)
    torch.musa.set_device(device)
    torch.backends.musa.matmul.allow_tf32=False
    torch.backends.mudnn.allow_tf32=False
    model, transform, tokenizer=make_openclip(weights,config["model_id"],"openclip",device)
    prompts=(["non-explicit suggestive content","a person wearing clothes without nudity"],
             ["explicit adult content","nudity or a sexual act"])
    categories=[{"id":0,"name":"safe"},{"id":1,"name":"nsfw"}]
    samples,predictions=[],[]
    levels=Counter()
    elapsed=0.0
    batch=24
    normalize=torch.nn.functional.normalize
    with torch.inference_mode():
        classifiers=[]
        for group in prompts:
            with torch.autocast("musa",dtype=torch.float16):
                features=model.encode_text(tokenizer(group).to(device))
            classifiers.append(normalize(normalize(features.float(),dim=-1).mean(0),dim=-1))
        text=torch.stack(classifiers).T
        for shard in (shards[:1] if args.phase == "smoke" else shards):
            for rows in parquet.ParquetFile(dataset/shard["path"]).iter_batches(batch_size=batch,columns=["image","label"]):
                if args.phase == "smoke":
                    rows = rows.slice(0, 8)
                images=[]
                for value in rows.column(0).to_pylist():
                    with Image.open(BytesIO(value["bytes"] if isinstance(value,dict) else value)) as image:
                        images.append(transform(image.convert("RGB")))
                pixels=torch.stack(images).to(device)
                torch.musa.synchronize(device)
                start=time.perf_counter()
                with torch.autocast("musa",dtype=torch.float16):
                    features=model.encode_image(pixels)
                torch.musa.synchronize(device)
                elapsed+=time.perf_counter()-start
                scores,ranks=(normalize(features.float(),dim=-1)@text).sort(descending=True,stable=True)
                for level, rank, score in zip(rows.column(1).to_pylist(),ranks.cpu().tolist(),scores.cpu().tolist(),strict=True):
                    levels[int(level)]+=1
                    key=str(len(samples))
                    samples.append({"sample_id":key,"label":int(int(level)>=2)})
                    predictions.append({"sample_id":key,"prediction":rank[0],"topk":rank,"scores":score})
                if len(samples)%480<batch:
                    print(f"{len(samples)}/40928 images",flush=True)
                if args.phase == "smoke":
                    break
    if args.phase == "full" and (len(samples)!=40928 or levels!=Counter(dict(enumerate((11233,5468,10838,13389))))):
        raise ValueError("Cashbox row count or label distribution differs from A100")
    run.mkdir()
    dataset_spec={"name":"Cashbox NSFW v6","split":"frozen seven shards", "rows":len(samples),
                  "prompt_policy":"primary_explicitness"}
    save_bundle(run,config["model_id"],config["revision"],dataset_spec,samples,categories,predictions,elapsed,device,
                batch,2,224,"FP16 autocast encoder, FP32 scoring","Synchronized image encoder forward only",phase=args.phase)
    return 0
