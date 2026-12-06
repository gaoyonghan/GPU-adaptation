"""Native SuperPoint extraction and mutual nearest-neighbor descriptor matching."""
import torch
import torch.nn.functional as F
from types import SimpleNamespace
from transformers import SuperPointForKeypointDetection

def load_model(path,device):
    model,info=SuperPointForKeypointDetection.from_pretrained(path,local_files_only=True,output_loading_info=True)
    bad={k:v for k,v in info.items() if v}
    if bad:raise RuntimeError("SuperPoint checkpoint mismatch: "+str(bad))
    return model.eval().to(device),info

def extract(model,image,max_keypoints):
    model.keypoint_decoder.max_keypoints=max_keypoints
    outputs=model(pixel_values=image,return_dict=True)
    keep=outputs.mask[0].bool()
    h,w=image.shape[-2:]
    return SimpleNamespace(keypoints=torch.round(outputs.keypoints[0,keep]*image.new_tensor([w,h])),
                           descriptors=outputs.descriptors[0,keep],detection_scores=outputs.scores[0,keep])

def match(model,f0,f1,shape0,shape1):
    # L2-normalized cosine nearest neighbors are equivalent to Euclidean nearest neighbors.
    # Enforce mutual assignments without ratio or descriptor-distance thresholds.
    n0,n1=len(f0.descriptors),len(f1.descriptors)
    if min(n0,n1)==0:
        return torch.empty((0,2),dtype=torch.long,device=f0.descriptors.device),f0.descriptors.new_empty((0,))
    a=F.normalize(f0.descriptors,p=2,dim=-1)
    b=F.normalize(f1.descriptors,p=2,dim=-1)
    similarity=a@b.T
    nearest1=similarity.argmax(dim=1)
    nearest0=similarity.argmax(dim=0)
    source=torch.arange(n0,device=a.device)
    keep=nearest0[nearest1]==source
    source=source[keep]
    destination=nearest1[keep]
    # Exchange scores are mapped cosine similarities, not calibrated probabilities.
    scores=(similarity[source,destination].clamp(-1,1)+1)/2
    return torch.stack((source,destination),dim=-1),scores
