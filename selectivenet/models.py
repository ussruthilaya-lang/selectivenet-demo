"""Models. StandardClassifier and SelectiveNet share the same body and the same f head,
so the only differences are the training objective and the selection mechanism."""
import torch
import torch.nn as nn


def make_backbone(rep_dim=512, dropout=0.3):
    """Compact VGG-style body: (B,3,32,32) -> (B,rep_dim) representation z."""
    def block(cin, cout):
        return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    layers = []
    layers += block(3, 64) + block(64, 64) + [nn.MaxPool2d(2)]        # 32 -> 16
    layers += block(64, 128) + block(128, 128) + [nn.MaxPool2d(2)]    # 16 -> 8
    layers += block(128, 256) + block(256, 256) + [nn.MaxPool2d(2)]   # 8 -> 4
    layers += [nn.Flatten(), nn.Dropout(dropout),
               nn.Linear(256 * 4 * 4, rep_dim, bias=False), nn.BatchNorm1d(rep_dim), nn.ReLU(inplace=True),
               nn.Dropout(dropout)]
    return nn.Sequential(*layers)


class SelectiveNet(nn.Module):
    """Shared body + prediction head f + selection head g + auxiliary head h (training only)."""

    def __init__(self, num_classes=10, rep_dim=512, g_hidden=512):
        super().__init__()
        self.body = make_backbone(rep_dim)
        self.f = nn.Linear(rep_dim, num_classes)
        self.g = nn.Sequential(nn.Linear(rep_dim, g_hidden), nn.BatchNorm1d(g_hidden), nn.ReLU(),
                               nn.Linear(g_hidden, 1))
        self.h = nn.Linear(rep_dim, num_classes)

    def represent(self, x):
        return self.body(x)

    def select(self, z):
        """Selection logit; g(x) = sigmoid(logit). Rank by the logit to avoid float32 ties at 1.0."""
        return self.g(z).squeeze(1)

    def forward(self, x):
        z = self.represent(x)
        g_logit = self.select(z)
        return {"f": self.f(z), "g": torch.sigmoid(g_logit), "g_logit": g_logit,
                "h": self.h(z), "rep": z}


class StandardClassifier(nn.Module):
    """Plain cross-entropy classifier; rejects by Softmax Response."""

    def __init__(self, num_classes=10, rep_dim=512):
        super().__init__()
        self.body = make_backbone(rep_dim)
        self.f = nn.Linear(rep_dim, num_classes)

    def forward(self, x):
        z = self.body(x)
        return {"f": self.f(z), "rep": z}
