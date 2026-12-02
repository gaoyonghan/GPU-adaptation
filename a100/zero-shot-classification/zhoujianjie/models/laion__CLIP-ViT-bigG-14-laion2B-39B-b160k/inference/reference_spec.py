"""Frozen checkpoint-specific dataset and official reference."""
DATASET = {'repo_id': 'ILSVRC/imagenet-1k', 'revision': '49e2ee26f3810fb5a7536bbf732a7b07389a47b5', 'split': 'validation', 'rows': 50000, 'parquet_shards': 14}
MODEL_SPECS = {'laion/CLIP-ViT-bigG-14-laion2B-39B-b160k': {'protocol': 'clip_80', 'resolution': 224, 'official_top1_percent': 80.09, 'reference_status': 'verified', 'evidence': 'official LAION checkpoint card and OpenCLIP README, ImageNet zero-shot 80.1'}}
