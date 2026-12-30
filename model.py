"""Shared model logic used by training, command line and web app."""
from pathlib import Path
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image, ImageOps

CHECKPOINT = Path("models/best.pt")
SUN_NAMES = ["Night", "Low", "Medium", "High"]
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRANSFORM = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORMALIZE])


class MicroclimateNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        size = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.numeric = nn.Linear(size, 3)   # temp, hum, wind
        self.sun = nn.Linear(size, 4)

    def forward(self, x):
        features = self.backbone(x)
        return self.numeric(features), self.sun(features)


def load_model(path=CHECKPOINT):
    if not Path(path).exists():
        raise FileNotFoundError("Model not found. Train it with train.py and put best.pt in models/.")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = MicroclimateNet()
    net.load_state_dict(ckpt["weights"])
    net.eval()
    return net, ckpt


def open_image(source):
    """FR-8: accept only readable JPG or PNG."""
    try:
        im = Image.open(source)
        if im.format not in ("JPEG", "PNG", "MPO"):
            raise ValueError
        return ImageOps.exif_transpose(im).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise ValueError("This is not a readable JPG or PNG photo. Please choose another file.")


def predict(source, loaded):
    image = open_image(source)
    net, ckpt = loaded
    with torch.no_grad():
        numeric, sun = net(TRANSFORM(image).unsqueeze(0))
    t, h, w = (numeric[0] * torch.tensor(ckpt["std"]) + torch.tensor(ckpt["mean"])).tolist()
    e = ckpt["wind_mae"]
    return {"temp": t, "hum": min(100.0, max(0.0, h)),
            "wind_low": max(0.0, w - e), "wind_high": max(0.0, w + e),
            "sun": SUN_NAMES[int(sun.argmax())]}
