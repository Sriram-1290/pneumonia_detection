import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch
import torch.nn as nn
from torchvision import models

class PneumoniaModel(nn.Module):
    def __init__(self, use_densenet=True, pretrained=True):
        super(PneumoniaModel, self).__init__()
        
        if use_densenet:
            # Use DenseNet121, highly recommended for chest X-rays
            weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
            self.backbone = models.densenet121(weights=weights)
            in_features = self.backbone.classifier.in_features
            # Replace classifier
            self.backbone.classifier = nn.Sequential(
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.Dropout(0.3), # Dropout for regularization
                nn.Linear(512, 1) # Single output for Binary Classification with BCEWithLogitsLoss
            )
        else:
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            self.backbone = models.resnet50(weights=weights)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, 1)
            )

    def forward(self, x):
        return self.backbone(x)

if __name__ == '__main__':
    model = PneumoniaModel()
    dummy_input = torch.randn(2, 3, 224, 224)
    output = model(dummy_input)
    print(f"Model output shape: {output.shape}")
    print(f"Total params: {sum(p.numel() for p in model.parameters())}")
