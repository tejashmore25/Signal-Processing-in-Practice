import torch.nn as nn

class MixUpCNN(nn.Module):
    def __init__(self):
        super(MixUpCNN, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 8 * 8, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 10)
        )

    def forward(self, x, mixup=False, layer_k=None, lam=None, index=None):
        if mixup and layer_k == 0:
            x = (lam*x) + ((1-lam)*x[index,:])
        out = self.conv1(x)
        
        if mixup and layer_k == 1:
            out = (lam*out) + ((1-lam)*out[index,:])
        out = self.conv2(out)

        if mixup and layer_k == 2:
            out = (lam*out) + ((1-lam)*out[index,:])
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out
    
    