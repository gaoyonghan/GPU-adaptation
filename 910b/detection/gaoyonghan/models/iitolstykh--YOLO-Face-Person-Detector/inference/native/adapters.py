"""Prepare the benchmark's COCO-WholeBody person/face annotations."""
import json
from pathlib import Path
import zipfile

import dataset_io as core


def prepare(dataset, root):
    source = json.loads((root / dataset['annotation']).read_text())
    archive = zipfile.ZipFile(root / dataset['image_archive'])
    _, basenames = core.zip_member_index(archive)
    annotations = []
    for original in source['annotations']:
        for name, cat, box, crowd in [
            ('person', 1, original['bbox'], original.get('iscrowd', 0)),
            ('face', 2, original['face_box'] if original['face_valid'] else original['bbox'],
             0 if original['face_valid'] else 1),
        ]:
            if box[2] <= 0 or box[3] <= 0:
                continue
            annotations.append({'id': len(annotations)+1, 'image_id': original['image_id'],
                                'category_id': cat, 'bbox': box, 'area': box[2]*box[3], 'iscrowd': crowd})
    annotation = {'images': source['images'], 'annotations': annotations,
                  'categories': [{'id': 1, 'name': 'person'}, {'id': 2, 'name': 'face'}]}
    def read_image(info):
        return core.image_from_zip(archive, basenames[Path(info['file_name']).name])
    return core.PreparedDataset(core.ensure_coco_fields(annotation), read_image, archive.close)
