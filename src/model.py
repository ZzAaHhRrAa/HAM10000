"""
model.py — ResNet50 model construction for HAM10000 classification.

freeze_backbone (config): if True, freeze all layers then unfreeze the
last `unfreeze_blocks` of [layer1..layer4] for partial fine-tuning.
If False, train the entire network end-to-end.

Note: expects image_size=224 in config to match ImageNet pretraining.
Using a smaller size (e.g. 64) still runs but
wastes most of the benefit of pretrained weights, since frozen layers
were calibrated for 224x224 inputs.
"""

import torch.nn as nn
import torchvision.models as models


def get_model(cfg):
    num_classes = cfg["data"]["num_classes"]
    freeze_backbone = cfg["model"]["freeze_backbone"]
    unfreeze_blocks = cfg["model"]["unfreeze_blocks"]
    pretrained = cfg["model"]["pretrained"]

    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)

    if freeze_backbone:
        # Freeze everything first...
        for param in model.parameters():
            param.requires_grad = False

        # ...then unfreeze the last `unfreeze_blocks` residual blocks
        # for partial fine-tuning.
        layers = [model.layer1, model.layer2, model.layer3, model.layer4]
        for layer in layers[-unfreeze_blocks:]:
            for param in layer.parameters():
                param.requires_grad = True
    # else: freeze_backbone is False -> leave everything trainable
    # (all params already have requires_grad=True by default)

    # Replace final FC layer for our number of classes. Always trainable,
    # regardless of freeze_backbone, since it's a new layer with random
    # init that must learn from scratch either way.
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    for param in model.fc.parameters():
        param.requires_grad = True

    return model