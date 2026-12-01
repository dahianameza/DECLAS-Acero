"""Piezas compartidas: dataset, modelo y pérdidas.

Arquitectura: U-Net con encoder ResNet34 preentrenado en ImageNet y una
"cabeza auxiliar" de clasificación sobre el encoder. 

A diferencia de YOLO, U-Net trabaja con la imagen completa 1600x256 (no tiles)
y hace segmentación SEMÁNTICA: una máscara por clase, sin instancias.
"""
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from config import NUM_CLASSES, RAW_DIR
from utils import build_masks

# Normalización para una imagen en gris (promedio de la media/desv. de ImageNet)
MEAN, STD = 0.449, 0.226


def read_gray(image_id) -> np.ndarray:
    img = cv2.imread(str(RAW_DIR / "train_images" / image_id), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(image_id)
    if img.ndim == 3:            # por si cv2.imread fue modificado por otra librería
        img = img[..., 0]
    return img


def to_tensor(gray: np.ndarray) -> torch.Tensor:
    """(H, W) uint8 -> (1, H, W) float normalizado."""
    x = (gray.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x))[None]


class SteelDataset(Dataset):
    """Devuelve (imagen (1,H,W), máscaras (4,H,W), etiquetas por imagen (4,))."""

    def __init__(self, image_ids, ann_by_image, augment=False):
        self.ids = list(image_ids)
        self.ann = ann_by_image
        self.augment = augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        image_id = self.ids[i]
        gray = read_gray(image_id)
        masks = build_masks(self.ann, image_id)
        if self.augment:
            # random de Python: PyTorch le da una semilla distinta a cada worker
            if random.random() < 0.5:                       # volteo horizontal
                gray, masks = gray[:, ::-1], masks[:, :, ::-1]
            if random.random() < 0.5:                       # volteo vertical
                gray, masks = gray[::-1, :], masks[:, ::-1, :]
            if random.random() < 0.5:                       # brillo y contraste
                a, b = random.uniform(0.8, 1.2), random.uniform(-20, 20)
                gray = np.clip(gray.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        x = to_tensor(gray)
        y = torch.from_numpy(np.ascontiguousarray(masks)).float()
        labels = (y.flatten(1).amax(1) > 0).float()
        return x, y, labels


def build_model(encoder: str = "resnet34", pretrained: bool = True):
    import segmentation_models_pytorch as smp
    return smp.Unet(
        encoder_name=encoder,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=1,                     # escala de grises
        classes=NUM_CLASSES,               # una máscara por clase
        aux_params={"classes": NUM_CLASSES, "dropout": 0.2},  # cabeza de clasificación
    )


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    inter = (p * target).sum((2, 3))
    den = p.sum((2, 3)) + target.sum((2, 3))
    return 1 - ((2 * inter + eps) / (den + eps)).mean()


def total_loss(mask_logits, masks, cls_logits, labels, cls_weight: float = 0.4):
    """BCE + Dice para las máscaras, BCE para la cabeza de clasificación."""
    mask_logits, cls_logits = mask_logits.float(), cls_logits.float()
    seg = F.binary_cross_entropy_with_logits(mask_logits, masks) + dice_loss(mask_logits, masks)
    cls = F.binary_cross_entropy_with_logits(cls_logits, labels)
    return seg + cls_weight * cls