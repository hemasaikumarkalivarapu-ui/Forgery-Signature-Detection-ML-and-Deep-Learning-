import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, ResNet34_Weights, resnet18, resnet34

IMAGE_SIZE = 224
EMBEDDING_SIZE = 256


class SignatureResNet(nn.Module):
    """Pretrained ResNet backbone adapted for 1-channel grayscale signatures."""

    def __init__(self, embedding_size=EMBEDDING_SIZE, pretrained=True, dropout=0.4, backbone_name="resnet18"):
        super().__init__()
        if backbone_name == "resnet34":
            weights = ResNet34_Weights.DEFAULT if pretrained else None
            backbone = resnet34(weights=weights)
        elif backbone_name == "resnet18":
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            backbone = resnet18(weights=weights)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        # Adapt 3-channel conv1 to 1-channel grayscale while preserving pretrained filters.
        old_conv = backbone.conv1
        new_conv = nn.Conv2d(
            1,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        backbone.conv1 = new_conv
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, embedding_size),
        )

    def forward(self, x):
        features = self.backbone(x)
        embeddings = self.head(features)
        return F.normalize(embeddings, p=2, dim=1)


class SiameseResNet(nn.Module):
    """Siamese wrapper around SignatureResNet for embedding and distance computation."""

    def __init__(self, embedding_size=EMBEDDING_SIZE, pretrained=True, dropout=0.4, backbone_name="resnet18"):
        super().__init__()
        self.cnn = SignatureResNet(
            embedding_size=embedding_size,
            pretrained=pretrained,
            dropout=dropout,
            backbone_name=backbone_name,
        )

    def forward(self, image1, image2):
        embedding1 = self.cnn(image1)
        embedding2 = self.cnn(image2)
        distance = F.pairwise_distance(embedding1, embedding2, keepdim=True)
        return embedding1, embedding2, distance


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SiameseResNet(pretrained=False).to(device)
    x1 = torch.randn(2, 1, IMAGE_SIZE, IMAGE_SIZE, device=device)
    x2 = torch.randn(2, 1, IMAGE_SIZE, IMAGE_SIZE, device=device)
    model.eval()
    with torch.no_grad():
        e1, e2, d = model(x1, x2)
    print("Embeddings:", e1.shape, e2.shape, "Distance:", d.shape)
    print("Params:", sum(p.numel() for p in model.parameters() if p.requires_grad))
