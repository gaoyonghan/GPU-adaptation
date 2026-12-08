"""Validate original iNat2021 IDs and resolve a documented filename alias."""
from pathlib import PurePosixPath

NAME_ALIASES = {9399: ('Malus domestica', 'Malus \u00d7domestica')}


def resolve_species(record, native_labels):
    cid = record['category_id']
    if not isinstance(cid, int) or isinstance(cid, bool) or not 0 <= cid < 10000:
        raise ValueError('Invalid original iNat category_id: ' + repr(cid))
    tokens = PurePosixPath(record['file_name']).parent.name.split('_')
    if len(tokens) < 8 or tokens[0] != '{:05d}'.format(cid):
        raise ValueError('Original iNat filename/category_id mismatch: ' + record['file_name'])
    folder_species = ' '.join(tokens[6:])
    native_species = native_labels.get(str(cid))
    if native_species is not None and folder_species == native_species:
        return native_species, None
    if NAME_ALIASES.get(cid) == (folder_species, native_species):
        return native_species, '{}: {} -> {}'.format(cid, folder_species, native_species)
    raise ValueError('Original iNat species mismatch at category {}: filename={!r}, native={!r}'.format(
        cid, folder_species, native_species))
