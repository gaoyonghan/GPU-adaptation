"""提供 COCO 导出和评测共用的掩码编解码。"""

import operator

import numpy as np


def encode_mask(mask) -> dict:
    """将二维掩码编码为可保存到 JSON 的 COCO RLE。"""
    from pycocotools import mask as coco_mask

    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"COCO masks must be 2D, received shape {array.shape}")
    binary = array.astype(bool, copy=False)
    rle = coco_mask.encode(np.asfortranarray(binary, dtype=np.uint8))
    return {"size": rle["size"], "counts": rle["counts"].decode("ascii")}


def _integer(value, role):
    """校验尺寸及游程字段为非负整数，拒绝布尔值及浮点数。"""
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{role} must be an integer") from exc
    if result < 0:
        raise ValueError(f"{role} must be nonnegative")
    return int(result)


def _compressed_runs(text):
    """解码 COCO 的差分压缩游程，检查字符、符号位和游程长度。"""
    if isinstance(text, bytes):
        try:
            text = text.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError("COCO RLE counts must contain ASCII characters") from exc
    runs = []
    position = 0
    while position < len(text):
        value, shift = (0, 0)
        while True:
            if position == len(text):
                raise ValueError("Truncated COCO RLE integer")
            group = ord(text[position]) - 48
            position += 1
            if not 0 <= group <= 63:
                raise ValueError("Invalid character in COCO RLE counts")
            value |= (group & 31) << shift
            shift += 5
            if not group & 32:
                if group & 16:
                    value |= -1 << shift
                break
        if len(runs) > 2:
            value += runs[-2]
        if value < 0:
            raise ValueError("COCO RLE contains a negative run length")
        runs.append(value)
    return runs


def decode_mask(rle) -> np.ndarray:
    """将字符串、字节串或整数序列中的 COCO 游程解码为二维布尔掩码。"""
    try:
        size, counts = (rle["size"], rle["counts"])
        if len(size) != 2:
            raise ValueError("COCO RLE size must contain height and width")
    except (KeyError, TypeError) as exc:
        raise ValueError("COCO RLE requires size and counts") from exc
    height = _integer(size[0], "height")
    width = _integer(size[1], "width")
    if isinstance(counts, (str, bytes)):
        runs = _compressed_runs(counts)
    elif isinstance(counts, (list, tuple, np.ndarray)):
        runs = [_integer(value, "run length") for value in counts]
    else:
        raise ValueError("COCO RLE counts must be a string, bytes, or integer sequence")
    total = height * width
    if sum(runs) != total:
        raise ValueError("COCO RLE run lengths do not match the declared image size")
    flat = np.zeros(total, dtype=bool)
    offset = 0
    for index, length in enumerate(runs):
        if index & 1:
            flat[offset : offset + length] = True
        offset += length
    return flat.reshape((height, width), order="F")
