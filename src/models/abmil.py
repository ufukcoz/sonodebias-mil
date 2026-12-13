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
    ) -> None:
        super().__init__()
        backbone = models.resnet18(weights=None)
        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.embedding = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attention_v = nn.Sequential(nn.Linear(embedding_dim, attention_dim), nn.Tanh())
        self.attention_u = nn.Sequential(nn.Linear(embedding_dim, attention_dim), nn.Sigmoid())
        self.attention_w = nn.Linear(attention_dim, 1)
        self.classifier = nn.Linear(embedding_dim, 1)

    def forward(self, bag: torch.Tensor):
        # bag shape: [instances, 3, H, W]
        h = self.embedding(self.backbone(bag))
        gate = self.attention_v(h) * self.attention_u(h)
        attention_logits = self.attention_w(gate).squeeze(-1)
        attention = torch.softmax(attention_logits, dim=0)
        pooled = torch.sum(attention.unsqueeze(-1) * h, dim=0)
        logit = self.classifier(pooled)
        return logit.squeeze(-1), attention
