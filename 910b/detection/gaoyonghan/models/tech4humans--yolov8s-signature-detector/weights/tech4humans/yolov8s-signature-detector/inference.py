import os
import cv2
import supervision as sv
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from dataset import download_dataset, DATASET_DIR

# Model info
REPO_ID = "tech4humans/yolov8s-signature-detector"
FILENAME = "yolov8s.onnx"
LOCAL_MODEL_DIR = "model"


def download_model():
    """Download the model using Hugging Face Hub"""
    # Ensure model directory exists
    os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)

    try:
        print(f"Downloading model from {REPO_ID}...")
        # Download the model file from Hugging Face Hub
        model_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=FILENAME,
            local_dir=LOCAL_MODEL_DIR,
            cache_dir=None,
        )

        print("Model downloaded successfully!")
        return model_path

    except Exception as e:
        print(f"Error downloading model: {str(e)}")
        raise e


if __name__ == "__main__":
    if not os.path.exists(LOCAL_MODEL_DIR) or FILENAME not in os.listdir(
        LOCAL_MODEL_DIR
    ):
        model_path = download_model()

    if not os.path.exists(DATASET_DIR):
        download_dataset()

    model = YOLO(f"{LOCAL_MODEL_DIR}/{FILENAME}")

    tests_images = [
        os.path.join(DATASET_DIR, "test", "images", d)
        for d in os.listdir(os.path.join(DATASET_DIR, "test", "images"))
        if d.endswith(".jpg")
    ]

    results = model(tests_images[0])

    # Carregar imagem original
    image = cv2.imread(tests_images[0])

    # Converter as caixas de detecção para o formato do supervision
    detections = sv.Detections.from_ultralytics(results[0])

    # Criar uma configuração de visualização
    box_annotator = sv.BoxAnnotator()

    # Desenhar as caixas na imagem
    annotated_image = box_annotator.annotate(scene=image, detections=detections)

    # Mostrar a imagem anotada
    cv2.imshow("Detections", annotated_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
