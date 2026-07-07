import torch.nn as nn
import torchvision.models as models

def get_model(num_classes=10, unfreeze_blocks=2):
    # Step 1: Load pretrained ResNet50
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    # Step 2: Freeze ALL layers first
    for param in model.parameters():
        param.requires_grad = False

    # Step 3: Unfreeze the last `unfreeze_blocks` of [layer1, layer2, layer3, layer4]
    layers = [model.layer1, model.layer2, model.layer3, model.layer4]
    for layer in layers[-unfreeze_blocks:]:
        for param in layer.parameters():
            param.requires_grad = True

    # Step 4: Replace the final fully connected layer
    # ResNet50's fc layer expects 2048 input features
    # You need it to output `num_classes` values instead of 1000
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    for param in model.fc.parameters():
        param.requires_grad = True

    return model