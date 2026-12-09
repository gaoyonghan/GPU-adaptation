"""Read the pinned JoyTag Danbooru2022 shard using Camie preprocessing."""
import hashlib
import io
from pathlib import Path, PurePosixPath
import zipfile

ARCHIVE_HASH = "8655665a5adc7fc28b982be075c4e42269b66f50bc5f55b7b33ada4a8924e098"
DATASET_REVISION = "1b0f7054c795b945a77ce0246d43c9597f602c59"
COUNT = 5000


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def normalize(tag):
    return tag.strip().replace("_", " ")


def load_samples(path, names, expected_count=COUNT):
    lookup = {normalize(tag): index for index, tag in enumerate(names)}
    if len(lookup) != len(names):
        raise ValueError("Normalized Camie vocabulary has collisions")
    images, labels = {}, {}
    with zipfile.ZipFile(path) as archive:
        entries = [item.filename for item in archive.infolist() if not item.is_dir()]
        if len(entries) != len(set(entries)):
            raise ValueError("Duplicate ZIP entry paths")
        for entry in entries:
            member = PurePosixPath(entry)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError("Unsafe ZIP entry")
            if member.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                if not member.stem.isdigit() or member.stem in images:
                    raise ValueError("Invalid or duplicate image ID")
                images[member.stem] = entry
            elif member.suffix.lower() == ".txt":
                if not member.stem.isdigit() or member.stem in labels:
                    raise ValueError("Invalid or duplicate label ID")
                labels[member.stem] = entry
        if len(images) != len(labels) or len(images) != expected_count or images.keys() != labels.keys():
            raise ValueError(f"Expected all {expected_count} paired images and labels")
        samples, unknown = [], {}
        for sample_id in sorted(images, key=int):
            source_tags = archive.read(labels[sample_id]).decode("utf-8-sig").strip().split(",")
            if not source_tags or any(not tag.strip() for tag in source_tags):
                raise ValueError(f"Empty source tag: {sample_id}")
            tags = sorted({normalize(tag) for tag in source_tags})
            for tag in tags:
                if tag not in lookup:
                    unknown[tag] = unknown.get(tag, 0) + 1
            samples.append({"sample_id": sample_id, "image_entry": images[sample_id],
                            "label_entry": labels[sample_id], "labels": sorted(lookup[tag] for tag in tags if tag in lookup),
                            "source_tag_count": len(tags), "unmapped_tag_count": sum(tag not in lookup for tag in tags)})
    supported = len({label for row in samples for label in row["labels"]})
    if supported == 0:
        raise ValueError("No source labels match the Camie vocabulary")
    scope = {"source_tag_count": sum(row["source_tag_count"] for row in samples),
             "unmapped_tag_count": sum(row["unmapped_tag_count"] for row in samples),
             "samples_without_in_vocab_tags": sum(not row["labels"] for row in samples),
             "labels_with_positive_support": supported, "unmapped_tags": unknown,
             "mapping": "Exact tag text after converting underscores to spaces; no synthesized year/rating labels",
             "negative_policy": "Unannotated in-vocabulary tags count as negative; source annotations may be incomplete"}
    return samples, scope


def verify_decode(path, samples):
    from PIL import Image

    with zipfile.ZipFile(path) as archive:
        for count, row in enumerate(samples, 1):
            try:
                with Image.open(io.BytesIO(archive.read(row["image_entry"]))) as original:
                    image = original.convert("RGB")
                    image.load()
                    image.close()
            except Exception as error:
                raise ValueError(f"Cannot decode sample {row['sample_id']} / {row['image_entry']}: {error}") from error
            if count % 500 == 0 or count == len(samples):
                print(f"Danbooru2022 RGB checked {count}/{len(samples)}", flush=True)


class ZipImages:
    def __init__(self, archive, samples, version):
        self.archive_path = str(archive)
        self.samples = samples
        self.version = version
        self.archive = None

    def __len__(self):
        return len(self.samples)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["archive"] = None
        return state

    def __getitem__(self, index):
        from PIL import Image
        from torchvision.transforms.functional import normalize, to_tensor

        if self.archive is None:
            self.archive = zipfile.ZipFile(self.archive_path)
        with Image.open(io.BytesIO(self.archive.read(self.samples[index]["image_entry"]))) as original:
            image = original.convert("RGB")
        width, height = image.size
        if width > height:
            size = (512, max(1, int(512 / (width / height))))
        else:
            size = (max(1, int(512 * (width / height))), 512)
        image = image.resize(size, Image.Resampling.LANCZOS)
        color = (0, 0, 0) if self.version == 1 else (124, 116, 104)
        canvas = Image.new("RGB", (512, 512), color)
        canvas.paste(image, ((512 - size[0]) // 2, (512 - size[1]) // 2))
        tensor = to_tensor(canvas)
        if self.version == 2:
            tensor = normalize(tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        return tensor
