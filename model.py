
import torch
import timm
import pandas as pd

from PIL import Image
from torchvision import transforms


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load class names
df = pd.read_csv("data/splits.csv")

classes = (
    df[["label_idx", "label"]]
    .drop_duplicates()
    .sort_values("label_idx")["label"]
    .tolist()
)


# Model configurations
MODEL_CONFIGS = {
    "MobileViT-XXS": {
        "model_name": "mobilevit_xxs",
        "checkpoint": "models/mobilevit_xxs_final_seed0.pt",
        "drop_rate": 0.5
    },
    "MobileNetV3-Small": {
        "model_name": "mobilenetv3_small_100",
        "checkpoint": "models/mobilenetv3_small_100_final_seed1.pt",
        "drop_rate": 0.2
    }
}


# Load both models
models = {}
transforms_by_model = {}

for display_name, config in MODEL_CONFIGS.items():

    model = timm.create_model(
        config["model_name"],
        pretrained=False,
        num_classes=len(classes),
        drop_rate=config["drop_rate"]
    )

    state_dict = torch.load(
        config["checkpoint"],
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    models[display_name] = model

    # Use the normalization settings for each architecture
    cfg = timm.models.get_pretrained_cfg(
        config["model_name"]
    ).to_dict()

    transforms_by_model[display_name] = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=cfg["mean"],
            std=cfg["std"]
        )
    ])


def predict_image(image: Image.Image, model_name: str):

    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}")

    image = image.convert("RGB")

    image_tensor = (
        transforms_by_model[model_name](image)
        .unsqueeze(0)
        .to(device)
    )

    with torch.no_grad():
        outputs = models[model_name](image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    top_probabilities, top_indices = torch.topk(
        probabilities, k=3, dim=1
    )

    results = []

    for probability, index in zip(
        top_probabilities[0], top_indices[0]
    ):
        label = classes[index.item()]

        results.append({
            "class": label,
            "display_name": (
                label.replace("___", " — ").replace("_", " ")
            ),
            "confidence": round(
                probability.item() * 100, 2
            )
        })

    return {
        "model": model_name,
        "prediction": results[0],
        "top_3": results
    }
