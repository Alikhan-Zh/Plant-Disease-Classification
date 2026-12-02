
import torch
import timm
import pandas as pd


df = pd.read_csv("data/splits.csv")
classes = (
    df[["label_idx", "label"]]
    .drop_duplicates()
    .sort_values("label_idx")["label"]
    .tolist()
)


model = timm.create_model(
    "mobilevit_xxs",
    pretrained=False,
    num_classes=len(classes),
    drop_rate=0.5
)


state_dict = torch.load(
    "models/mobilevit_xxs_final_seed0.pt",
    map_location="cpu",
    weights_only=True
)


model.load_state_dict(state_dict, strict=True)
model.eval()


dummy_image = torch.randn(1, 3, 224, 224)

with torch.no_grad():
    output = model(dummy_image)

print("Model loaded successfully!")
print("Number of classes:", len(classes))
print("Output shape:", output.shape)
print("First five classes:", classes[:5])
