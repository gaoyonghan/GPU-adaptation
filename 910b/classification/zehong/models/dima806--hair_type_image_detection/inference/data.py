"""Load the dataset and labels using the model-specific evaluation protocol."""

class LimitedImages:
    def __init__(self,source,count):self.source=source;self.samples=source.samples[:count]
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):return self.source[i]
def load(root,model):
    from .model_data import load_data
    return load_data(root,model)
