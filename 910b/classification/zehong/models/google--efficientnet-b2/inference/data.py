"""Load ImageNet validation and optionally limit its samples for a smoke run."""


class LimitedImages:
    def __init__(self, source, count):
        self.source = source
        self.samples = source.samples[:count]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.source[index]


def load(root, model):
    from .model_data import load_data

    return load_data(root, model)
