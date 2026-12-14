
import torch
from torch import nn
from torchvision import models


class GatedAttentionMIL(nn.Module):
    """Ilse et al. style gated-attention MIL for a bag of ultrasound frames."""

    def __init__(
        self,
        embedding_dim: int = 512,
        attention_dim: int = 128,
        dropout: float = 0.25,
        pretrained: bool = True,
        freeze_early_layers: bool = True,
    ) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.freeze_early_layers = freeze_early_layers

        if self.freeze_early_layers:
            for module in [self.backbone.conv1, self.backbone.bn1, self.backbone.layer1, self.backbone.layer2]:
                for param in module.parameters():
                    param.requires_grad = False

        self.embedding = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attention_v = nn.Sequential(nn.Linear(embedding_dim, attention_dim), nn.Tanh())
        self.attention_u = nn.Sequential(nn.Linear(embedding_dim, attention_dim), nn.Sigmoid())
        self.attention_w = nn.Linear(attention_dim, 1)
        self.classifier = nn.Linear(embedding_dim, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_early_layers:
            self.backbone.bn1.eval()
            self.backbone.layer1.eval()
            self.backbone.layer2.eval()
        return self

    def forward(self, bag: torch.Tensor):
        # bag shape: [instances, 3, H, W]
        h = self.embedding(self.backbone(bag))
        gate = self.attention_v(h) * self.attention_u(h)
        attention_logits = self.attention_w(gate).squeeze(-1)
        attention = torch.softmax(attention_logits, dim=0)
        pooled = torch.sum(attention.unsqueeze(-1) * h, dim=0)
        logit = self.classifier(pooled)
        return logit.squeeze(-1), attention

