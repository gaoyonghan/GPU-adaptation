# Native ISNet code

model/isnet.py is the model architecture from https://github.com/SkyTNT/anime-segmentation, fetched from the repository main branch for this run. The top-level inference.py uses ISNetDIS directly and follows the repository's AnimeSegmentation.forward behavior: first side-output followed by sigmoid. Input follows the original inference preprocessing: RGB / 255, aspect fit to 1024, centered zero padding. The repository model card reports Apache-2.0.
