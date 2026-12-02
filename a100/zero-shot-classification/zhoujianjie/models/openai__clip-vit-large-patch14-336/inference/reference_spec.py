"""Frozen checkpoint-specific dataset and official reference."""
DATASET = {'repo_id': 'ILSVRC/imagenet-1k', 'revision': '49e2ee26f3810fb5a7536bbf732a7b07389a47b5', 'split': 'validation', 'rows': 50000, 'parquet_shards': 14}
MODEL_SPECS = {'openai/clip-vit-large-patch14-336': {'protocol': 'clip_80', 'resolution': 336, 'official_top1_percent': 76.2, 'official_top5_percent': 95.0, 'reference_status': 'verified', 'evidence': 'official OpenAI CLIP paper (ViT-L/14@336px)', 'top5_evidence': 'official OpenAI CLIP paper, Section 3.1.4: ViT-L/14@336px ImageNet zero-shot top-5 accuracy 95%'}}
