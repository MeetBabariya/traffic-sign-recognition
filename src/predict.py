"""Run inference on a single traffic-sign image."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

from .classes import CLASS_NAMES
from .model import IMG_SIZE, MEAN, STD, TrafficSignCNN

CKPT_PATH = Path(__file__).resolve().parent.parent / "models" / "gtsrb_cnn.pth"

_tf = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])

_model = None


def _load_model():
    global _model
    if _model is None:
        _model = TrafficSignCNN()
        _model.load_state_dict(torch.load(CKPT_PATH, map_location="cpu"))
        _model.eval()
    return _model


def predict(image: Image.Image, top_k: int = 3) -> list[tuple[str, float]]:
    """Return the top-k (class_name, probability) predictions for an image."""
    model = _load_model()
    x = _tf(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0]
    top = torch.topk(probs, top_k)
    return [(CLASS_NAMES[i], float(p)) for p, i in zip(top.values, top.indices)]


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.predict <image_path>")
        raise SystemExit(1)
    img = Image.open(sys.argv[1])
    for name, prob in predict(img):
        print(f"{prob*100:5.1f}%  {name}")
