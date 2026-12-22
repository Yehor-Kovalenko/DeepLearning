import torch
from torch import nn

class CustomCNN(nn.Module):
    def __init__(
            self,
            input_channels: int,
            input_img_size: tuple,
            num_classes: int,
            feature_layers: nn.Sequential,
            classifier: nn.Sequential,
            transform = None
    ):
        super.__init__()

        self.input_channels = input_channels
        self.input_img_size = input_img_size
        self.num_classes = num_classes
        self.transform = transform

        self.feature_extractor = feature_layers
        self.classifier = classifier

    def forward(self, x: torch.Tensor):
        x = self.feature_extractor(x)
        x = nn.Flatten()(x)

        return self.classifier(x)

    # TODO use BCEWithLogitLoss (still recheck) and sigmoid to represnet the calssificaitons of multi class cnn without needing two separate classfiers

