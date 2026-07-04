import torch
import torch.nn as nn

from config import NUM_FEATURES


class SimpleLinearClassifier(nn.Module):

    def __init__(self, input_dim=NUM_FEATURES, num_classes=2):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        x = x.mean(dim=-1)
        return self.linear(x)


class TwoLayerClassifier(nn.Module):

    def __init__(self, input_dim=NUM_FEATURES, num_classes=2):
        super().__init__()
        hidden = input_dim // 2
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        x = x.mean(dim=-1)
        return self.network(x)


class Conv1DClassifier(nn.Module):

    def __init__(self, input_dim=NUM_FEATURES, num_classes=2):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(input_dim, input_dim // 2, kernel_size=7, stride=2),
            nn.ReLU(),
            nn.Conv1d(input_dim // 2, num_classes, kernel_size=5, stride=2),
        )

    def forward(self, x):
        x = self.conv_layers(x)
        return x.mean(dim=-1)


class BiLSTMClassifier(nn.Module):

    def __init__(self, input_dim=NUM_FEATURES, hidden_size=32, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_size,
            batch_first=True, bidirectional=True,
        )
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        _, (hidden, _) = self.lstm(x)
        combined = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.classifier(combined)


MODEL_REGISTRY = {
    "linear":   SimpleLinearClassifier,
    "nonlinear": TwoLayerClassifier,
    "conv1d":   Conv1DClassifier,
    "bilstm":   BiLSTMClassifier,
}


def create_model(model_name, **kwargs):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. Choose from {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[model_name](**kwargs)
