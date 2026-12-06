"""Frozen checkpoint-specific dataset and official reference."""
DATASET = {'repo_id': 'ILSVRC/imagenet-1k', 'revision': '49e2ee26f3810fb5a7536bbf732a7b07389a47b5', 'split': 'validation', 'rows': 50000, 'parquet_shards': 14}
MODEL_SPECS = {'facebook/metaclip-b32-400m': {'protocol': 'clip_80', 'resolution': 224, 'official_top1_percent': 65.5, 'reference_status': 'verified', 'evidence': 'official MetaCLIP repository README, ViT-B/32 400M ImageNet zero-shot'}}
