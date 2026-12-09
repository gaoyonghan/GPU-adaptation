"""Run native Nemotron inference and its published postprocessing."""
import importlib
import sys


def load_nemotron(weight, task, device, timing):
    import numpy as np
    import torch
    from npu_runtime import use_cpu_postprocess
    root = weight.parent.parent
    package = task['package']
    sys.path.insert(0, str(root))
    config_module = importlib.import_module(package + '.' + task['config_module'])
    model_module = importlib.import_module(package + '.model')
    config = config_module.Exp()
    config.device = device
    model = config.get_model()
    state = torch.load(weight, map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'], strict=True)
    model = model_module.YoloXWrapper(model, config).eval().to(device)
    use_cpu_postprocess(model_module)
    timing.attach(model.model)
    utils = importlib.import_module(package + '.utils')
    names = dict(enumerate(config.labels))
    def predict(image):
        array = np.asarray(image).copy()
        with torch.inference_mode():
            inputs = model.preprocess(array)
            if str(inputs.device) != device or inputs.dtype != torch.float32:
                raise RuntimeError(f"Unexpected model input {inputs.device}, {inputs.dtype}")
            result = model(inputs, array.shape)[0]
        boxes, labels, scores = utils.postprocess_preds_page_element(
            result, model.thresholds_per_class, model.labels,
        )
        if config.normalize_boxes:
            boxes *= np.array([image.width, image.height, image.width, image.height])
        return [(box.tolist(), float(score), int(label)) for box, score, label in
                zip(boxes, scores, labels)]
    return names, predict
