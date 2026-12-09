import torch
from types import SimpleNamespace
from transformers import LightGlueConfig, LightGlueForKeypointMatching

def load_model(path,device):
    from musa_compat import configure_lightglue
    configure_lightglue(device)
    config=LightGlueConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    config.depth_confidence=-1
    config.width_confidence=-1
    model,info=LightGlueForKeypointMatching.from_pretrained(path,config=config,local_files_only=True,
                attn_implementation="eager",output_loading_info=True)
    bad={k:v for k,v in info.items() if v}
    if bad:raise RuntimeError("Weight loading mismatch: "+str(bad))
    model=model.eval().to(device)
    return model,info

def extract(model,image,max_keypoints):
    detector=model.keypoint_detector
    detector.keypoint_decoder.max_keypoints=max_keypoints
    outputs=detector(pixel_values=image,return_dict=True)
    keep=outputs.mask[0].bool()
    height,width=image.shape[-2:]
    # SuperPoint emits integer pixel locations, normalized by [width,height].
    # Restore those integer locations without normalization roundoff.
    points=torch.round(outputs.keypoints[0,keep]*image.new_tensor([width,height]))
    return SimpleNamespace(keypoints=points,descriptors=outputs.descriptors[0,keep],
                           detection_scores=outputs.scores[0,keep])

def match(model, f0, f1, shape0, shape1):
    n0, n1 = len(f0.keypoints), len(f1.keypoints)
    n = max(n0, n1)
    if min(n0,n1) == 0:
        return torch.empty((0,2),dtype=torch.long,device=f0.keypoints.device), f0.keypoints.new_empty((0,))
    kp = f0.keypoints.new_zeros((1, 2, n, 2))
    desc = f0.descriptors.new_zeros((1, 2, n, f0.descriptors.shape[-1]))
    mask = torch.zeros((1, 2, n), dtype=torch.bool, device=kp.device)
    for i, (f, shape) in enumerate(((f0,shape0),(f1,shape1))):
        h,w = shape
        count = len(f.keypoints)
        # Virtual 2x2 coordinates cause HF normalization to return each
        # image's own normalized pixel coordinates, even with unequal sizes.
        size = f.keypoints.new_tensor([w,h])
        kp[0,i,:count] = (f.keypoints-size/2)/(max(w,h)/2)+1
        desc[0,i,:count] = f.descriptors
        mask[0,i,:count] = True
    result = model._match_image_pair(kp, desc, 2, 2, mask=mask)
    indices, scores = result[0][0,:n0], result[1][0,:n0]
    valid = (indices >= 0) & (indices < n1)
    src = torch.arange(n0,device=kp.device)[valid]
    return torch.stack((src,indices[valid]),dim=-1), scores[valid]
