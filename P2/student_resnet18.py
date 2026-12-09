"""ResNet-18-based student for matching spatial DINOv3 features."""

from torch import nn
from torchvision.models import resnet18


class StudentResNet18(nn.Module):
    """Map [B, 3, 224, 224] images to [B, 384, 14, 14] features."""

    def __init__(self):
        super().__init__()
        backbone = resnet18(weights=None)

        # Stem downsamples to 56x56. layer2 and layer3 reach 28x28 and 14x14.
        self.encoder = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
        )

        # Match the teacher's channel count without changing the grid.
        # A linear projection allows both positive and negative features.
        self.projection = nn.Conv2d(256, 384, kernel_size=1)

    def forward(self, images):
        return self.projection(self.encoder(images))


if __name__ == "__main__":
    import torch

    model = StudentResNet18().eval()
    with torch.inference_mode():
        features = model(torch.zeros(2, 3, 224, 224))
    assert features.shape == (2, 384, 14, 14), features.shape
    print(features.shape)
