import torch
from torch import nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class CustomCNN(nn.Module):
    def __init__(
            self,
            input_size: int,
            feature_layers: nn.Sequential,
            classifier: nn.Sequential,
            transform = None
    ):
        super().__init__()

        self.input_size = input_size
        self.transform = transform

        self.feature_extractor = feature_layers
        self.classifier = classifier

    def forward(self, x: torch.Tensor):
        x = self.feature_extractor(x)
        x = torch.flatten(x, 1)

        return self.classifier(x)

