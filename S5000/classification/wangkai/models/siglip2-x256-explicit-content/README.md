# siglip2-x256-explicit-content on S5000

Hugging Face: https://huggingface.co/prithivMLmods/siglip2-x256-explicit-content
Original top-level Safetensors checkpoint (not intermediate training snapshots), revision 143a4508c50d75299159a410d4649afe5b7e38fb. Metadata in weights/source.json; pinned file hashes in inference/download_weights.py and weights/SHA256SUMS. Checkpoint bytes are verified on each run. The source weights, architecture and downloaded AutoImageProcessor configuration are used directly, with eager attention. No repository custom code is executed.

## Dataset
Shared dataset/NSFW-MultiDomain-Classification consists of five embedded-image Parquet shards, 26483 samples. Source IDs map directly 0..4 into the model's five classes via inference/label_mapping.json: anime drawing -> Anime Picture (5600); hentai -> Hentai (4180); neutral -> Normal (5503); porn -> Pornography (5600); sexy -> Enticing or Sensual (5600). All five outputs are retained.
Model-card evaluation class counts match these data exactly. Independent-test status and overlap with training data are unverified; do not present this as a new independent benchmark. No official split is inferred. The full local labeled dataset is used.

## Environment and entry
Uses the existing /home/ecs-user/.venvs/wk-musa-s5000 environment. No package changes are required. Dependencies are maintained in ../../environment/wk-musa-s5000.txt, mapped by ../../environment/model_environment.csv; actual versions in result/preparation/environment.json. Run all inference, formatting and public evaluation through inference.py. Defaults resolve from the model location, including shared dataset and result path.

```bash
source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
# Select ONE idle physical GPU. GPU 5 is an example, not a reservation.
export MUSA_VISIBLE_DEVICES=5
cd "/home/ecs-user/model inference for GPU adaptation/classification/wk/models/siglip2-x256-explicit-content"
python inference.py --device musa:0 --precision float32 --batch-size 16 --num-workers 4 --limit 32 && python inference.py --device musa:0 --precision float32 --batch-size 16 --num-workers 4
```

## Results and timing
Each invocation creates a unique result/smoke_* or result/nsfw_multidomain_* directory. Outputs: predictions.jsonl, dataset_manifest.json (shard SHA-256 and class mapping), run_record.json, run.log, status.json, summary.json, evaluation_summary.json and standardized_classification/{annotations,predictions,protocol,metrics}.json. The entry automatically calls the shared classification/evaluate.py. Top-1, Macro-F1, per-class metrics and confusion matrix are available in detailed evaluation files. All 5 classes are ranked, so Top-5 is computed but necessarily 100%, not a discriminating metric. Forward timing synchronizes MUSA and excludes warmup; total loop time includes loading batches and writing predictions.
CPU preparation checks are under result/preparation and do not count as GPU experiments. GPU validation and the full experiment are left for the user to run.
