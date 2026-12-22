import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL = None

_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def _get_extractor():
    global _MODEL
    if _MODEL is None:
        try:
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT
            net = models.convnext_tiny(weights=weights)
            net.classifier[2] = nn.Identity()
        except Exception as exc:
            print(f"[features] ConvNeXt fallback to ResNet50: {exc}")
            weights = models.ResNet50_Weights.DEFAULT
            net = models.resnet50(weights=weights)
            net.fc = nn.Identity()
        net.eval()
        net.to(_DEVICE)
        _MODEL = net
    return _MODEL


@torch.no_grad()
def extract_features(img_bgr):
    """Extract L2-normalized deep visual embeddings for SVM, KNN, and K-Means."""
    if img_bgr is None:
        raise ValueError("Invalid image")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    tensor = _TRANSFORM(img_rgb).unsqueeze(0).to(_DEVICE)
    model = _get_extractor()
    feat = model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
    norm = np.linalg.norm(feat)
    if norm > 0:
        feat = feat / norm
    return feat


def decode_image(data: bytes):
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)