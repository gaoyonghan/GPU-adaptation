# BEiT ADE20K semantic segmentation

Model microsoft/beit-base-finetuned-ade-640-640, revision a8b6f5ef4acb2ea55d882989deaa02d39401e2b2. Original pytorch_model.bin SHA256 e0747360d190bd7c0f53d2fe3b2ed560c304d3eefef94574af9c7e93aaf8e7a9.

ADE20K validation: 2000 paired images and pixel masks. Pixel labels 1..150 are mapped to model IDs 0..149, original zero ignored. Predictions are resized to original resolution with bilinear interpolation then argmax. mIoU is averaged over classes with nonzero union; pixel accuracy uses valid pixels. Segmentation metrics are computed in the model entry, since classification/evaluate.py is a classification scorer. Results, PNG prediction maps, confusion matrix, status and run metadata are under result/.

Original processor config resizes to 640x640 bicubic and uses mean/std 0.5. FP32, one image per batch, eager attention, MUSA synchronized forward timing. Run with one visible GPU; --limit 2 is a smoke check and no limit evaluates all images. The CPU check is not a GPU experiment.
