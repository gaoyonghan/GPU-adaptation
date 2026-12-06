"""Frozen checkpoint-specific dataset and official reference."""
DATASET = {'repo_id': 'ILSVRC/imagenet-1k', 'revision': '49e2ee26f3810fb5a7536bbf732a7b07389a47b5', 'split': 'validation', 'rows': 50000, 'parquet_shards': 14}
MODEL_SPECS = {'google/siglip-base-patch16-224': {'protocol': 'bigvision_81', 'resolution': 224, 'official_top1_percent': 76.2, 'reference_status': 'verified', 'evidence': 'official SigLIP paper, Table 3 (B/16, 196 patches)'}}
