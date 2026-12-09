"""Restricted compatibility for the existing byte-packed checkpoint format."""


def load_portable_bundle(checkpoint):
    """Read protocol-2 byte assets with both old and current PyTorch loaders.

    PyTorch 2.3 omits the byte reconstruction function from its weights-only
    allowlist. Add only a restricted Latin-1 decoder during this load, retaining
    the weights-only opcode restrictions. Do not change weights or allow
    unrestricted pickle loading.
    """
    import torch
    from torch import _weights_only_unpickler

    allowed = _weights_only_unpickler._get_allowed_globals()
    key = "_codecs.encode"
    if key in allowed:
        return torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)

    def restore_bytes(value, encoding="latin1", errors="strict"):
        if (
            type(value) is not str
            or encoding not in ("latin1", "latin-1")
            or errors != "strict"
        ):
            raise ValueError("Unsupported byte encoding in model bundle")
        return value.encode("latin1", "strict")

    allowed[key] = restore_bytes
    try:
        return torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    finally:
        if allowed.get(key) is restore_bytes:
            del allowed[key]
