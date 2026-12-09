"""Frozen checkpoint-specific dataset and official reference."""
DATASET = {'repo_id': 'ILSVRC/imagenet-1k', 'revision': '49e2ee26f3810fb5a7536bbf732a7b07389a47b5', 'split': 'validation', 'rows': 50000, 'parquet_shards': 14}
MODEL_SPECS = {'google/siglip2-giant-opt-patch16-384': {'protocol': 'bigvision_81', 'resolution': 384, 'official_top1_percent': 85.0, 'reference_status': 'verified', 'evidence': 'official Big Vision SigLIP 2 README (g-opt/16 384)'}}
