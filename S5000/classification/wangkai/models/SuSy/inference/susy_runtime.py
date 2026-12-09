import numpy as np
import torch
from PIL import Image
from skimage.feature import graycomatrix,graycoprops
from torchvision.transforms.functional import pil_to_tensor,rgb_to_grayscale
CLASSES=["authentic","dalle-3-images","diffusiondb","midjourney-images","midjourney_tti","realisticSDXL"]
QUALIFICATION=("Synthbuster synthetic-only detection: no authentic samples. Report synthetic recall overall and by generator; "
"false-positive rate, specificity, ROC-AUC and full binary performance unavailable. "
"Native six-class probabilities preserved. Image policy: mean probabilities across up to 5 contrast-ranked native 224 patches; "
"synthetic probability=sum of classes 1..5; threshold >0.5, ties authentic. This aggregation is explicitly chosen for this experiment, "
"not claimed to reproduce model-card scores. No six-way attribution ground truth assumed.")

def patches(image):
    image=image.convert("RGB");w,h=image.size
    nx,ny=w//224,h//224
    if nx*ny<1:raise ValueError("Image has no complete 224x224 patch; no resizing allowed")
    crops=[];scores=[];coords=[]
    for i in range(nx):
        for j in range(ny):
            crop=image.crop((i*224,j*224,(i+1)*224,(j+1)*224))
            gray=rgb_to_grayscale(pil_to_tensor(crop)).squeeze(0).numpy()
            glcm=graycomatrix(gray,[5],[0],256,symmetric=True,normed=True)
            scores.append(float(graycoprops(glcm,"contrast")[0,0]))
            crops.append(np.array(crop));coords.append([i*224,j*224])
    ids=np.argsort(scores)[::-1][:5]
    pixels=torch.from_numpy(np.stack([crops[i] for i in ids]).transpose(0,3,1,2))/255.
    return pixels,[dict(xy=coords[i],contrast=scores[i],grid_index=int(i)) for i in ids]
