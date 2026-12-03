---
library_name: pytorch
license: apache-2.0
tags:
- real_time
- android
pipeline_tag: object-detection

---

![](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yolox/web-assets/model_demo.png)

# Yolo-X: Optimized for Qualcomm Devices

YoloX is a machine learning model that predicts bounding boxes and classes of objects in an image.

This is based on the implementation of Yolo-X found [here](https://github.com/Megvii-BaseDetection/YOLOX/).
This repository contains pre-exported model files optimized for Qualcomm® devices. You can use the [Qualcomm® AI Hub Models](https://github.com/qualcomm/ai-hub-models/blob/v0.67.0/src/qai_hub_models/models/yolox) library to export with custom configurations. More details on model performance across various devices, can be found [here](#performance-summary).

Qualcomm AI Hub Models uses [Qualcomm AI Hub Workbench](https://workbench.aihub.qualcomm.com) to compile, profile, and evaluate this model. [Sign up](https://myaccount.qualcomm.com/signup) to run these models on a hosted Qualcomm® device.

## Getting Started
There are two ways to deploy this model on your device:

### Option 1: Download Pre-Exported Models

Below are pre-exported model assets ready for deployment.

| Runtime | Precision | Chipset | SDK Versions | Download |
|---|---|---|---|---|
| ONNX | float | Universal | QAIRT 2.51, ONNX Runtime 1.30.0 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yolox/releases/v0.67.0/yolox-onnx-float.zip)
| ONNX | w8a16 | Universal | QAIRT 2.51, ONNX Runtime 1.30.0 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yolox/releases/v0.67.0/yolox-onnx-w8a16.zip)
| ONNX | w8a8 | Universal | QAIRT 2.51, ONNX Runtime 1.30.0 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yolox/releases/v0.67.0/yolox-onnx-w8a8.zip)
| ONNX | w8a8_mixed_int16 | Universal | QAIRT 2.51, ONNX Runtime 1.30.0 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yolox/releases/v0.67.0/yolox-onnx-w8a8_mixed_int16.zip)
| QNN_DLC | float | Universal | QAIRT 2.51 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yolox/releases/v0.67.0/yolox-qnn_dlc-float.zip)
| QNN_DLC | w8a16 | Universal | QAIRT 2.51 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yolox/releases/v0.67.0/yolox-qnn_dlc-w8a16.zip)
| QNN_DLC | w8a8 | Universal | QAIRT 2.51 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yolox/releases/v0.67.0/yolox-qnn_dlc-w8a8.zip)
| QNN_DLC | w8a8_mixed_int16 | Universal | QAIRT 2.51 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yolox/releases/v0.67.0/yolox-qnn_dlc-w8a8_mixed_int16.zip)
| TFLITE | float | Universal | QAIRT 2.51 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yolox/releases/v0.67.0/yolox-tflite-float.zip)
| TFLITE | w8a8 | Universal | QAIRT 2.51 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yolox/releases/v0.67.0/yolox-tflite-w8a8.zip)

For more device-specific assets and performance metrics, visit **[Yolo-X on Qualcomm® AI Hub](https://aihub.qualcomm.com/models/yolox)**.


### Option 2: Export with Custom Configurations

Use the [Qualcomm® AI Hub Models](https://github.com/qualcomm/ai-hub-models/blob/v0.67.0/src/qai_hub_models/models/yolox) Python library to compile and export the model with your own:
- Custom weights (e.g., fine-tuned checkpoints)
- Custom input shapes
- Target device and runtime configurations

This option is ideal if you need to customize the model beyond the default configuration provided here.

See our repository for [Yolo-X on GitHub](https://github.com/qualcomm/ai-hub-models/blob/v0.67.0/src/qai_hub_models/models/yolox) for usage instructions.

## Model Details

**Model Type:** Model_use_case.object_detection

**Model Stats:**
- Input resolution: 640x640
- Model checkpoint: YoloX Small
- Model size (float): 34.3 MB
- Model size (w8a16): 9.53 MB
- Model size (w8a8): 8.96 MB
- Number of parameters: 8.98M

## Performance Summary
| Model | Runtime | Precision | Chipset | Inference Time (ms) | Peak Memory Range (MB) | Primary Compute Unit
|---|---|---|---|---|---|---
| Yolo-X | ONNX | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 6.389 ms | 0 - 160 MB | NPU
| Yolo-X | ONNX | float | Snapdragon® 8 Elite For Galaxy Mobile | 7.649 ms | 22 - 173 MB | NPU
| Yolo-X | ONNX | float | Snapdragon® X2 Elite | 7.84 ms | 5 - 5 MB | NPU
| Yolo-X | ONNX | float | Snapdragon® X Elite | 13.311 ms | 14 - 14 MB | NPU
| Yolo-X | ONNX | float | Snapdragon® 8 Gen 3 Mobile | 9.082 ms | 2 - 177 MB | NPU
| Yolo-X | ONNX | float | Snapdragon® 8 Gen 1 Mobile | 21.449 ms | 1 - 205 MB | NPU
| Yolo-X | ONNX | float | Qualcomm® Dragonwing™ IQ-8275 | 15.111 ms | 5 - 9 MB | NPU
| Yolo-X | ONNX | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 13.345 ms | 0 - 17 MB | NPU
| Yolo-X | ONNX | float | Qualcomm® QCS8450 | 21.449 ms | 1 - 205 MB | NPU
| Yolo-X | ONNX | float | Qualcomm® Dragonwing™ IQ-9075 | 16.826 ms | 5 - 8 MB | NPU
| Yolo-X | ONNX | float | Qualcomm® Dragonwing™ IQ-X7181 | 13.311 ms | 14 - 14 MB | NPU
| Yolo-X | ONNX | float | Qualcomm® Dragonwing™ Q-8750 | 7.649 ms | 22 - 173 MB | NPU
| Yolo-X | ONNX | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 5.48 ms | 5 - 158 MB | NPU
| Yolo-X | ONNX | float | Snapdragon® 8 Elite Gen 6 Mobile | 5.672 ms | 3 - 155 MB | NPU
| Yolo-X | ONNX | w8a16 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 10.751 ms | 2 - 207 MB | NPU
| Yolo-X | ONNX | w8a16 | Snapdragon® 8 Elite For Galaxy Mobile | 8.536 ms | 0 - 198 MB | NPU
| Yolo-X | ONNX | w8a16 | Snapdragon® X2 Elite | 12.215 ms | 2 - 2 MB | NPU
| Yolo-X | ONNX | w8a16 | Snapdragon® X Elite | 14.528 ms | 7 - 7 MB | NPU
| Yolo-X | ONNX | w8a16 | Snapdragon® 8 Gen 3 Mobile | 9.916 ms | 3 - 232 MB | NPU
| Yolo-X | ONNX | w8a16 | Snapdragon® 8 Gen 1 Mobile | 15.098 ms | 3 - 234 MB | NPU
| Yolo-X | ONNX | w8a16 | Qualcomm® Dragonwing™ QCS6490 | 24.225 ms | 2 - 6 MB | NPU
| Yolo-X | ONNX | w8a16 | Qualcomm® Dragonwing™ IQ-8275 | 13.703 ms | 2 - 7 MB | NPU
| Yolo-X | ONNX | w8a16 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 13.626 ms | 0 - 10 MB | NPU
| Yolo-X | ONNX | w8a16 | Qualcomm® QCS8450 | 15.098 ms | 3 - 234 MB | NPU
| Yolo-X | ONNX | w8a16 | Qualcomm® Dragonwing™ IQ-9075 | 14.504 ms | 2 - 6 MB | NPU
| Yolo-X | ONNX | w8a16 | Qualcomm® Dragonwing™ IQ-X7181 | 14.528 ms | 7 - 7 MB | NPU
| Yolo-X | ONNX | w8a16 | Qualcomm® Dragonwing™ Q-6690 | 64.22 ms | 3 - 203 MB | NPU
| Yolo-X | ONNX | w8a16 | Qualcomm® Dragonwing™ Q-7790 | 10.099 ms | 3 - 199 MB | NPU
| Yolo-X | ONNX | w8a16 | Qualcomm® Dragonwing™ Q-8750 | 8.536 ms | 0 - 198 MB | NPU
| Yolo-X | ONNX | w8a16 | Snapdragon® 7 Gen 4 Mobile | 10.099 ms | 3 - 199 MB | NPU
| Yolo-X | ONNX | w8a16 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 9.672 ms | 3 - 202 MB | NPU
| Yolo-X | ONNX | w8a16 | Snapdragon® 8 Elite Gen 6 Mobile | 12.2 ms | 0 - 191 MB | NPU
| Yolo-X | ONNX | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 8.056 ms | 0 - 61 MB | NPU
| Yolo-X | ONNX | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 5.764 ms | 0 - 60 MB | NPU
| Yolo-X | ONNX | w8a8 | Snapdragon® X2 Elite | 8.15 ms | 1 - 1 MB | NPU
| Yolo-X | ONNX | w8a8 | Snapdragon® X Elite | 8.914 ms | 9 - 9 MB | NPU
| Yolo-X | ONNX | w8a8 | Snapdragon® 8 Gen 3 Mobile | 6.146 ms | 1 - 91 MB | NPU
| Yolo-X | ONNX | w8a8 | Snapdragon® 8 Gen 1 Mobile | 8.521 ms | 1 - 96 MB | NPU
| Yolo-X | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS6490 | 11.618 ms | 1 - 4 MB | NPU
| Yolo-X | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 8.01 ms | 1 - 5 MB | NPU
| Yolo-X | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 8.2 ms | 0 - 11 MB | NPU
| Yolo-X | ONNX | w8a8 | Qualcomm® QCS8450 | 8.521 ms | 1 - 96 MB | NPU
| Yolo-X | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 8.316 ms | 1 - 5 MB | NPU
| Yolo-X | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 8.914 ms | 9 - 9 MB | NPU
| Yolo-X | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-6690 | 27.902 ms | 0 - 173 MB | NPU
| Yolo-X | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-7790 | 8.821 ms | 1 - 170 MB | NPU
| Yolo-X | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 5.764 ms | 0 - 60 MB | NPU
| Yolo-X | ONNX | w8a8 | Snapdragon® 7 Gen 4 Mobile | 8.821 ms | 1 - 170 MB | NPU
| Yolo-X | ONNX | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 7.454 ms | 1 - 63 MB | NPU
| Yolo-X | ONNX | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 8.419 ms | 0 - 62 MB | NPU
| Yolo-X | ONNX | w8a8_mixed_int16 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 22.553 ms | 6 - 664 MB | NPU
| Yolo-X | ONNX | w8a8_mixed_int16 | Snapdragon® 8 Elite For Galaxy Mobile | 18.788 ms | 6 - 650 MB | NPU
| Yolo-X | ONNX | w8a8_mixed_int16 | Snapdragon® X2 Elite | 23.784 ms | 7 - 7 MB | NPU
| Yolo-X | ONNX | w8a8_mixed_int16 | Snapdragon® X Elite | 29.055 ms | 17 - 17 MB | NPU
| Yolo-X | ONNX | w8a8_mixed_int16 | Snapdragon® 8 Gen 3 Mobile | 21.754 ms | 6 - 681 MB | NPU
| Yolo-X | ONNX | w8a8_mixed_int16 | Qualcomm® Dragonwing™ IQ-8275 | 29.339 ms | 6 - 9 MB | NPU
| Yolo-X | ONNX | w8a8_mixed_int16 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 32.046 ms | 0 - 22 MB | NPU
| Yolo-X | ONNX | w8a8_mixed_int16 | Qualcomm® Dragonwing™ IQ-X7181 | 29.055 ms | 17 - 17 MB | NPU
| Yolo-X | ONNX | w8a8_mixed_int16 | Qualcomm® Dragonwing™ Q-8750 | 18.788 ms | 6 - 650 MB | NPU
| Yolo-X | ONNX | w8a8_mixed_int16 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 20.742 ms | 6 - 688 MB | NPU
| Yolo-X | ONNX | w8a8_mixed_int16 | Snapdragon® 8 Elite Gen 6 Mobile | 22.744 ms | 6 - 603 MB | NPU
| Yolo-X | QNN_DLC | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 2.474 ms | 5 - 173 MB | NPU
| Yolo-X | QNN_DLC | float | Snapdragon® 8 Elite For Galaxy Mobile | 3.289 ms | 0 - 182 MB | NPU
| Yolo-X | QNN_DLC | float | Snapdragon® X2 Elite | 3.473 ms | 5 - 5 MB | NPU
| Yolo-X | QNN_DLC | float | Snapdragon® X Elite | 5.941 ms | 5 - 5 MB | NPU
| Yolo-X | QNN_DLC | float | Snapdragon® 8 Gen 3 Mobile | 4.855 ms | 5 - 178 MB | NPU
| Yolo-X | QNN_DLC | float | Snapdragon® 8 Gen 1 Mobile | 12.04 ms | 3 - 92 MB | NPU
| Yolo-X | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-8275 | 8.314 ms | 5 - 13 MB | NPU
| Yolo-X | QNN_DLC | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 5.351 ms | 5 - 6 MB | NPU
| Yolo-X | QNN_DLC | float | Qualcomm® QCS8450 | 12.04 ms | 3 - 92 MB | NPU
| Yolo-X | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-9075 | 7.656 ms | 7 - 14 MB | NPU
| Yolo-X | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-X7181 | 5.941 ms | 5 - 5 MB | NPU
| Yolo-X | QNN_DLC | float | Qualcomm® Dragonwing™ Q-8750 | 3.289 ms | 0 - 182 MB | NPU
| Yolo-X | QNN_DLC | float | Qualcomm® SA7255P | 26.906 ms | 4 - 178 MB | NPU
| Yolo-X | QNN_DLC | float | Qualcomm® SA8295P | 11.504 ms | 0 - 60 MB | NPU
| Yolo-X | QNN_DLC | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 2.319 ms | 5 - 176 MB | NPU
| Yolo-X | QNN_DLC | float | Snapdragon® 8 Elite Gen 6 Mobile | 2.751 ms | 5 - 177 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 2.193 ms | 2 - 201 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Snapdragon® 8 Elite For Galaxy Mobile | 2.668 ms | 0 - 191 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Snapdragon® X2 Elite | 2.849 ms | 2 - 2 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Snapdragon® X Elite | 6.063 ms | 2 - 2 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Snapdragon® 8 Gen 3 Mobile | 3.568 ms | 2 - 108 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Snapdragon® 8 Gen 1 Mobile | 7.123 ms | 2 - 114 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Qualcomm® Dragonwing™ QCS6490 | 19.085 ms | 3 - 7 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Qualcomm® Dragonwing™ IQ-8275 | 5.051 ms | 2 - 7 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 5.414 ms | 2 - 4 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Qualcomm® SA8650P | 6.171 ms | 0 - 73 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Qualcomm® SA8255P | 6.171 ms | 0 - 73 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Qualcomm® QCS8450 | 7.123 ms | 2 - 114 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Qualcomm® Dragonwing™ IQ-9075 | 5.686 ms | 1 - 6 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Qualcomm® Dragonwing™ IQ-X7181 | 6.063 ms | 2 - 2 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Qualcomm® Dragonwing™ Q-6690 | 47.776 ms | 2 - 192 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Qualcomm® Dragonwing™ Q-7790 | 6.779 ms | 2 - 188 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Qualcomm® Dragonwing™ Q-8750 | 2.668 ms | 0 - 191 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Qualcomm® SA7255P | 11.481 ms | 0 - 76 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Qualcomm® SA8295P | 7.323 ms | 0 - 79 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Snapdragon® 7 Gen 4 Mobile | 6.779 ms | 2 - 188 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 1.774 ms | 2 - 90 MB | NPU
| Yolo-X | QNN_DLC | w8a16 | Snapdragon® 8 Elite Gen 6 Mobile | 2.279 ms | 2 - 189 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 1.284 ms | 1 - 56 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 1.529 ms | 1 - 53 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Snapdragon® X2 Elite | 1.732 ms | 1 - 1 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Snapdragon® X Elite | 3.376 ms | 1 - 1 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Snapdragon® 8 Gen 3 Mobile | 1.593 ms | 1 - 74 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Snapdragon® 8 Gen 1 Mobile | 3.535 ms | 1 - 82 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ QCS6490 | 9.344 ms | 1 - 5 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 2.831 ms | 1 - 5 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 3.022 ms | 1 - 3 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Qualcomm® QCS8450 | 3.535 ms | 1 - 82 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 3.18 ms | 1 - 5 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 3.376 ms | 1 - 1 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ Q-6690 | 25.004 ms | 1 - 165 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ Q-7790 | 2.922 ms | 1 - 162 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 1.529 ms | 1 - 53 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Qualcomm® SA7255P | 6.579 ms | 1 - 53 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Qualcomm® SA8295P | 4.355 ms | 1 - 52 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Snapdragon® 7 Gen 4 Mobile | 2.922 ms | 1 - 162 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 1.098 ms | 1 - 53 MB | NPU
| Yolo-X | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 1.335 ms | 1 - 52 MB | NPU
| Yolo-X | TFLITE | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 3.21 ms | 0 - 166 MB | NPU
| Yolo-X | TFLITE | float | Snapdragon® 8 Elite For Galaxy Mobile | 3.778 ms | 0 - 162 MB | NPU
| Yolo-X | TFLITE | float | Snapdragon® 8 Gen 3 Mobile | 4.87 ms | 0 - 186 MB | NPU
| Yolo-X | TFLITE | float | Snapdragon® 8 Gen 1 Mobile | 13.957 ms | 0 - 216 MB | NPU
| Yolo-X | TFLITE | float | Qualcomm® Dragonwing™ IQ-8275 | 9.396 ms | 0 - 27 MB | NPU
| Yolo-X | TFLITE | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 6.122 ms | 0 - 4 MB | NPU
| Yolo-X | TFLITE | float | Qualcomm® SA8775P | 42.575 ms | 3 - 31 MB | GPU
| Yolo-X | TFLITE | float | Qualcomm® SA8650P | 42.575 ms | 3 - 31 MB | GPU
| Yolo-X | TFLITE | float | Qualcomm® SA8255P | 42.575 ms | 3 - 31 MB | GPU
| Yolo-X | TFLITE | float | Qualcomm® QCS8450 | 13.957 ms | 0 - 216 MB | NPU
| Yolo-X | TFLITE | float | Qualcomm® Dragonwing™ IQ-9075 | 8.834 ms | 0 - 27 MB | NPU
| Yolo-X | TFLITE | float | Qualcomm® Dragonwing™ Q-8750 | 3.778 ms | 0 - 162 MB | NPU
| Yolo-X | TFLITE | float | Qualcomm® SA7255P | 28.652 ms | 0 - 162 MB | NPU
| Yolo-X | TFLITE | float | Qualcomm® SA8295P | 13.144 ms | 0 - 188 MB | NPU
| Yolo-X | TFLITE | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 2.461 ms | 0 - 163 MB | NPU
| Yolo-X | TFLITE | float | Snapdragon® 8 Elite Gen 6 Mobile | 3.127 ms | 0 - 162 MB | NPU
| Yolo-X | TFLITE | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 0.908 ms | 0 - 49 MB | NPU
| Yolo-X | TFLITE | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 1.153 ms | 0 - 48 MB | NPU
| Yolo-X | TFLITE | w8a8 | Snapdragon® 8 Gen 3 Mobile | 1.584 ms | 0 - 74 MB | NPU
| Yolo-X | TFLITE | w8a8 | Snapdragon® 8 Gen 1 Mobile | 2.761 ms | 0 - 81 MB | NPU
| Yolo-X | TFLITE | w8a8 | Qualcomm® Dragonwing™ QCS6490 | 8.002 ms | 0 - 13 MB | NPU
| Yolo-X | TFLITE | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 2.149 ms | 0 - 14 MB | NPU
| Yolo-X | TFLITE | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 2.335 ms | 0 - 3 MB | NPU
| Yolo-X | TFLITE | w8a8 | Qualcomm® SA8775P | 2.794 ms | 0 - 51 MB | NPU
| Yolo-X | TFLITE | w8a8 | Qualcomm® SA8650P | 2.794 ms | 0 - 51 MB | NPU
| Yolo-X | TFLITE | w8a8 | Qualcomm® SA8255P | 2.794 ms | 0 - 51 MB | NPU
| Yolo-X | TFLITE | w8a8 | Qualcomm® QCS8450 | 2.761 ms | 0 - 81 MB | NPU
| Yolo-X | TFLITE | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 2.353 ms | 0 - 13 MB | NPU
| Yolo-X | TFLITE | w8a8 | Qualcomm® Dragonwing™ Q-6690 | 22.782 ms | 0 - 159 MB | NPU
| Yolo-X | TFLITE | w8a8 | Qualcomm® Dragonwing™ Q-7790 | 2.74 ms | 0 - 49 MB | NPU
| Yolo-X | TFLITE | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 1.153 ms | 0 - 48 MB | NPU
| Yolo-X | TFLITE | w8a8 | Qualcomm® SA7255P | 108.427 ms | 8 - 37 MB | GPU
| Yolo-X | TFLITE | w8a8 | Qualcomm® SA8295P | 3.53 ms | 0 - 48 MB | NPU
| Yolo-X | TFLITE | w8a8 | Snapdragon® 7 Gen 4 Mobile | 2.74 ms | 0 - 49 MB | NPU
| Yolo-X | TFLITE | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 0.794 ms | 0 - 53 MB | NPU
| Yolo-X | TFLITE | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 1.102 ms | 0 - 52 MB | NPU

## License
* The license for the original implementation of Yolo-X can be found
  [here](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE).

## References
* [YOLOX: Exceeding YOLO Series in 2021](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/README.md)
* [Source Model Implementation](https://github.com/Megvii-BaseDetection/YOLOX/)

## Community
* Join [our AI Hub Slack community](https://aihub.qualcomm.com/community/slack) to collaborate, post questions and learn more about on-device AI.
* For questions or feedback please [reach out to us](mailto:ai-hub-support@qti.qualcomm.com).
