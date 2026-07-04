import torch
import torch.nn.functional as F
from tqdm import tqdm

def train_model(model, labeled_loader, unlabeled_loader, val_loader, optimizer, device, threshold, lambda_u, epochs = 20, showProgressBar = True):
    total_losses, total_losses_s, total_losses_u, val_acc_list  = [], [], [], []
    best_val_acc, best_state = 0, None
    
    if not showProgressBar:
        E_bar = tqdm(range(epochs))
    else:
        E_bar = range(epochs)

    for epoch in E_bar:
        total_loss, total_loss_s, total_loss_u = 0, 0, 0
        model.train()
        labeled_iter = iter(labeled_loader)
        unlabeled_iter = iter(unlabeled_loader)

        # 1. FIXED: We keep 'steps' safely as a constant
        steps = len(labeled_loader) 

        if showProgressBar:
            bar = tqdm(range(steps))
            bar.set_description('Training')
        else:
            bar = range(steps)
            
        for batch_idx in bar: 
            try:
                inputs_x, targets_x = next(labeled_iter)
            except StopIteration:
                labeled_iter = iter(labeled_loader)
                inputs_x, targets_x = next(labeled_iter)

            try:
                inputs_u_w, inputs_u_s = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(unlabeled_loader) 
                inputs_u_w, inputs_u_s = next(unlabeled_iter)

            inputs_x, targets_x = inputs_x.to(device), targets_x.to(device)
            inputs_u_w, inputs_u_s = inputs_u_w.to(device), inputs_u_s.to(device)
            batch_size_l = inputs_x.shape[0]

            inputs = torch.cat((inputs_x, inputs_u_w, inputs_u_s))
            logits = model(inputs)
            logits_x = logits[:batch_size_l]
            logits_u_w, logits_u_s = logits[batch_size_l:].chunk(2)

            loss_s = F.cross_entropy(logits_x, targets_x)

            with torch.no_grad():
                probs_u_w = torch.softmax(logits_u_w, dim = 1)
                max_probs, pseudo_labels = torch.max(probs_u_w, dim = 1)
                mask = max_probs.ge(threshold).float()
            
            loss_u_unmasked = F.cross_entropy(logits_u_s, pseudo_labels, reduction='none')
            loss_u = (loss_u_unmasked * mask).mean()
            loss = loss_s + (lambda_u * loss_u)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_loss_s += loss_s.item()
            total_loss_u += loss_u.item()

        epoch_loss = total_loss / steps
        epoch_loss_s = total_loss_s / steps
        epoch_loss_u = total_loss_u / steps
        val_acc = evaluate_model(model, val_loader, device, showProgressBar)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}


        total_losses.append(epoch_loss)
        total_losses_s.append(epoch_loss_s)
        total_losses_u.append(epoch_loss_u)
        val_acc_list.append(val_acc)

        if showProgressBar:
            print(f"Epoch: {epoch + 1}/{epochs} | Total Loss: {epoch_loss:<5.3f} | SupervisedLoss: {epoch_loss_s:<5.3f} | UnSupervisedLoss: {epoch_loss_u:<5.3f} | Validation Accuracy: {val_acc:<5.2f}%")
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return total_losses, total_losses_s, total_losses_u, val_acc_list, best_val_acc, model

def evaluate_model(model, dataLoader, device, showProgressBar=True):
    model.eval()
    correct = 0
    total = 0

    if showProgressBar:
        bar = tqdm(dataLoader)
        bar.set_description("Evaluating")
    else:
        bar = dataLoader
    with torch.no_grad():
        for inputs, targets in bar:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
    acc = 100 * correct / total
    return acc



