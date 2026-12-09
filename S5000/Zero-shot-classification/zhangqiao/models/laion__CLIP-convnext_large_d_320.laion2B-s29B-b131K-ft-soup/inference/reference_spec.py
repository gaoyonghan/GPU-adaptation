"""Frozen checkpoint-specific dataset and official reference."""
DATASET = {'repo_id': 'ILSVRC/imagenet-1k', 'revision': '49e2ee26f3810fb5a7536bbf732a7b07389a47b5', 'split': 'validation', 'rows': 50000, 'parquet_shards': 14}
MODEL_SPECS = {'laion/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup': {'protocol': 'clip_80', 'resolution': 320, 'official_top1_percent': 76.9, 'reference_status': 'verified', 'evidence': 'official LAION checkpoint model card, ImageNet zero-shot 76.9'}}
