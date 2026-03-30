"""
Архитектура CNN для классификации таблеток
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional

def create_model(num_classes: int, 
                 pretrained: bool = True,
                 freeze_backbone: bool = True) -> nn.Module:

    model = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
    
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )
    
    if freeze_backbone:
        for param in model.fc.parameters():
            param.requires_grad = True
    
    return model

if __name__ == "__main__":
    model = create_model(100, pretrained=True, freeze_backbone=True)
    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Всего параметров: {total_params:,}")
    print(f"Обучаемых параметров: {trainable_params:,}")