import numpy as np
import torch
import sys
from safetensors.torch import save_file
from PIL import Image

# usage:
# export_detector.py logits.txt bzhdet/

# read logits file
data=(np.asarray([float(x) for x in open(sys.argv[1]).readlines()]))

# sort and convert to safetensors format
data = np.sort(data)
data_min = data.min()
data_max = data.max()
data_len = data.shape[0]
Ts = []
for i in range(1,7):
    t = 10**-i
    T = data[int(t * data_len)]
    print("t for p=%e: %f : %e" % (t, T, (data < T).mean()))
    Ts.append(T)
zero = np.where(np.diff(np.sign(data)))[0] + 1
t = zero / data_len
T = data[int(t * data_len)]
print("t for p=%e: %f : %e" % (t, T, (data < T).mean()))

data = torch.tensor(data, dtype=torch.float16)
save_file({
    "logits": data
}, "calibration.safetensors")

# read the detector
from transformers import AutoModelForImageClassification, BlipImageProcessor

detector_path = sys.argv[2]

image_processor = BlipImageProcessor(do_resize=True,
                                     size={ "width": 512, "height": 512 },
                                     do_normalize=True,
                                     image_mean = [ 0.5, 0.5, 0.5 ],
                                     image_std = [ 0.5, 0.5, 0.5 ])

detector = AutoModelForImageClassification.from_pretrained(detector_path)

# make it output 2 labels, with label "0" for "watermarked"
detector.eval()
with torch.no_grad():
    w0 = detector.classifier[1].weight
    b0 = detector.classifier[1].bias
    fdim = w0.shape[1]
    w = torch.nn.Parameter(torch.zeros((2, fdim), dtype=w0.dtype))
    w[0, :] = w0
    w[1, :] = -w0
    detector.classifier[1].weight = w
    b = torch.nn.Parameter(torch.zeros((2,), dtype=b0.dtype))
    b[0] = b0
    b[1] = -b0
    detector.classifier[1].bias = b
labels = ["no watermark detected", "watermarked"]
label2id, id2label = dict(), dict()
for i, label in enumerate(labels):
    label2id[label] = str(i)
    id2label[str(i)] = label
detector.config.id2label=id2label
detector.config.label2id=label2id

detector.push_to_hub("imatag/stable-signature-bzh-detector-resnet18")
#image_processor.push_to_hub("imatag/stable-signature-bzh-detector-resnet18")
examples = ['examples/not_watermarked.png', 'examples/watermarked.png']

imgs = [ Image.open(example).convert("RGB") for example in examples ]
inputs = image_processor(imgs, return_tensors="pt")
with torch.no_grad():
    p = torch.sigmoid(detector(**inputs).logits)
print(p)
