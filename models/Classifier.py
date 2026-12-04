from torch import nn


class Classifier(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=64, n_classes=4):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, n_classes),
            # nn.Softmax(dim=-1),
        )

    def forward(self, x):
        return self.classifier(x)
