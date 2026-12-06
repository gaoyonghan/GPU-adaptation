"""Frozen checkpoint-specific dataset and official reference."""
DATASET = {'repo_id': 'ILSVRC/imagenet-1k', 'revision': '49e2ee26f3810fb5a7536bbf732a7b07389a47b5', 'split': 'validation', 'rows': 50000, 'parquet_shards': 14}
MODEL_SPECS = {'apple/MobileCLIP-S2-OpenCLIP': {'protocol': 'clip_80', 'resolution': 256, 'official_top1_percent': 74.4, 'reference_status': 'verified', 'evidence': 'official Apple checkpoint card and MobileCLIP README, S2 ImageNet zero-shot 74.4'}}
