# SegFormer B3 clothes on S5000

Model sayeed99/segformer_b3_clothes revision 6c12f0e4edd353fb65d4e3f9d90fdabaefea6d9e. Weights are stored in weights/. Entry point inference.py executes inference and Mask AP scoring on ATR author_seed42_holdout (107 images). Results are in result/.

Classes follow ATR 0..17; 255 ignored. Predictions are resized bilinearly to original dimensions before argmax. COCO Mask AP uses per-image class-union masks and constant scores, a semantic proxy rather than native instance AP. MUSA synchronized forward timing excludes preprocessing, transfers, postprocessing and warmup.

Use wk-musa-s5000 environment with LD_LIBRARY_PATH including its lib and /usr/local/musa/lib. Set MUSA_VISIBLE_DEVICES to one physical GPU. Run python inference.py; --limit N selects a smoke subset.
