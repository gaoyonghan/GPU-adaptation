"""Load the dataset and labels using the model-specific evaluation protocol."""

class LimitedImages:
    def __init__(self,source,count):self.source=source;self.samples=source.samples[:count]
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):return self.source[i]
def load(root,model):
    from .model_data import load_data
    dataset,_,info=load_data(root,model)
    categories=[{'id':i,'name':str(model.config.id2label[i+1])} for i in range(1000)]
    return dataset,categories,dict(info,background_column='excluded_after_forward')
