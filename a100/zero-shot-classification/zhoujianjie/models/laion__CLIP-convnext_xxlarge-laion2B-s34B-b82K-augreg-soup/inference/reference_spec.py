"""Frozen checkpoint-specific dataset and official reference."""
DATASET = {'repo_id': 'ILSVRC/imagenet-1k', 'revision': '49e2ee26f3810fb5a7536bbf732a7b07389a47b5', 'split': 'validation', 'rows': 50000, 'parquet_shards': 14}
MODEL_SPECS = {'laion/CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg-soup': {'protocol': 'clip_80', 'resolution': 256, 'official_top1_percent': 79.47, 'reference_status': 'verified', 'evidence': 'official LAION checkpoint card, exact augreg-soup row, ImageNet zero-shot 79.4'}}
