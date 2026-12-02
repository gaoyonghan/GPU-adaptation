"""Frozen checkpoint-specific dataset and official reference."""
DATASET = {'repo_id': 'ILSVRC/imagenet-1k', 'revision': '49e2ee26f3810fb5a7536bbf732a7b07389a47b5', 'split': 'validation', 'rows': 50000, 'parquet_shards': 14}
MODEL_SPECS = {'UCSC-VLAA/ViT-L-16-HTxt-Recap-CLIP': {'protocol': 'clip_80', 'resolution': 224, 'official_top1_percent': 74.2, 'reference_status': 'verified', 'evidence': 'official Recap-DataComp-1B paper Table 4, L/16 vision encoder + huge text encoder + recaption row; official model card maps this HF checkpoint to that variant'}}
