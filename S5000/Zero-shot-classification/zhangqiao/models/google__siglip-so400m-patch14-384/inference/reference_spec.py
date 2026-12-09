"""Frozen checkpoint-specific dataset and official reference."""
DATASET = {'repo_id': 'ILSVRC/imagenet-1k', 'revision': '49e2ee26f3810fb5a7536bbf732a7b07389a47b5', 'split': 'validation', 'rows': 50000, 'parquet_shards': 14}
MODEL_SPECS = {'google/siglip-so400m-patch14-384': {'protocol': 'bigvision_81', 'resolution': 384, 'official_top1_percent': 83.2, 'reference_status': 'verified', 'evidence': 'official SigLIP paper, Table 3 (SO400M/14, 729 patches)'}}
