import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

def get_mixup_params(x, alpha = 0.1):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    return lam, index

def weighted_loss(loss_fn, pred, ya, yb, lam):
    res = (lam * loss_fn(pred, ya)) + ((1-lam) * loss_fn(pred, yb))
    return res

def unnormalize(img_tensor):
    img = (img_tensor / 2) + 0.5
    img = np.clip(img.permute(1, 2, 0).numpy(), 0, 1)
    return img

def evaluate_model(model, dataloader, Loss_fn, device, showProgressBar=True):
    model.eval()
    correct = 0
    total = 0
    running_loss = 0.0
    with torch.no_grad():
        if showProgressBar:
            bar = tqdm(dataloader)
            bar.set_description(f"Testing")
        else:
            bar = dataloader
        for inp, targets in bar:
            inp, targets = inp.to(device), targets.to(device)
            output = model(inp)
            running_loss += Loss_fn(output, targets).item()
            value, predicted = torch.max(output.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
    acc = 100 * correct / total
    avg_loss = running_loss / len(dataloader)
    return acc, avg_loss

def train_model(model, dataLoader, Loss_fn, optimizer, device, EPOCHS = 20, mode='raw', alpha = 1.0, k=None, showEvaluation=True, valLoader = None, showProgressBar = True):
    train_losses, val_accuracies, val_losses,  = [], [], []

    if not showProgressBar:
        E_bar = tqdm(range(EPOCHS))
    else:
        E_bar = range(EPOCHS)
        
    for epoch in E_bar:
        model.train()
        running_loss = 0.0

        if showProgressBar:
            bar = tqdm(dataLoader)
            bar.set_description(f"Training")
        else:
            bar = dataLoader
        for inp, targets in bar:
            inp, targets = inp.to(device), targets.to(device)
            optimizer.zero_grad()

            if mode == 'raw' or mode == 'traditional':
                outputs = model(inp)
                loss = Loss_fn(outputs, targets)
            elif mode == 'mixup' or mode == 'manifold':
                if mode == 'mixup':
                    current_k = 0
                else:
                    if k == 'random':
                        current_k = np.random.randint(0, 3)
                    else:
                        current_k = k

                lam, index = get_mixup_params(inp, alpha)
                targets_a, targets_b = targets, targets[index]
                outputs = model(inp, mixup=True, layer_k=current_k, lam=lam, index=index)
                loss = weighted_loss(Loss_fn, outputs, targets_a, targets_b, lam)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        epoch_loss = running_loss / len(dataLoader)
        train_losses.append(epoch_loss)

        if showEvaluation:
            if valLoader:
                val_acc, val_loss = evaluate_model(model, valLoader, Loss_fn, device, showProgressBar)
            else:
                val_acc, val_loss = evaluate_model(model, dataLoader, Loss_fn, device, showProgressBar)
                
            val_accuracies.append(val_acc)
            val_losses.append(val_loss)
            if showProgressBar:
                print(f"Epoch: {epoch + 1}/{EPOCHS} | Train_Loss: {epoch_loss:<5.3f}| Val_Loss: {val_loss:<5.3f} | Val_Acc: {val_acc:.3f}%")
        else:
            if showProgressBar:
                print(f"Epoch: {epoch + 1}/{EPOCHS} | Train_Loss: {epoch_loss:<5.3f}")
    return train_losses, val_accuracies, val_losses

class AddGaussianNoise(object):
    def __init__(self, mean=0.0, std=0.05):
        self.mean = mean
        self.std = std
        
    def __call__(self, tensor):
        img_np = tensor.numpy()
        noise = np.random.normal(self.mean, self.std, img_np.shape)
        noisy_np = img_np + noise
        return torch.from_numpy(noisy_np).float()
    
        