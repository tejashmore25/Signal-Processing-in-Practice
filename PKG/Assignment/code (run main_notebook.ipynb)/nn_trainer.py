import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix
from tqdm import tqdm

from config import (
    DEVICE, MODEL_DIR, NUM_EPOCHS, BATCH_SIZE, LEARNING_RATE,
)
from features import SpeechDataset
from nn_models import create_model
from visualization import plot_confusion_heatmap


def train_one_epoch(dataloader, model, loss_function, optimizer):
    model.train()
    batch_losses, all_preds, all_labels = [], [], []

    for spectrograms, labels, _ in tqdm(dataloader, leave=False):
        spectrograms = spectrograms.to(DEVICE)
        labels = labels.to(DEVICE)

        logits = model(spectrograms)
        loss = loss_function(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_losses.append(loss.item())
        all_preds.append(logits.argmax(dim=1).cpu())
        all_labels.append(labels.cpu())

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    acc = (all_preds == all_labels).float().mean().item()
    return float(np.mean(batch_losses)), acc


def evaluate_model(dataloader, model, label="Model"):
    model.eval()
    model.to(DEVICE)

    all_preds, all_labels, all_files = [], [], []

    with torch.no_grad():
        for spectrograms, labels, files in tqdm(dataloader, leave=False):
            spectrograms = spectrograms.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(spectrograms)
            preds = logits.argmax(dim=1)

            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_files.extend(files)

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    acc = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)

    print(f"    [{label}] Accuracy: {acc:.4f}")
    print(f"    Confusion Matrix:\n{cm}")
    plot_confusion_heatmap(cm, title=label, accuracy=acc)

    return all_labels, all_preds, acc, cm


def train_model(
    train_loader, model, num_epochs=NUM_EPOCHS, lr=LEARNING_RATE,
):
    model.to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        avg_loss, train_acc = train_one_epoch(
            train_loader, model, loss_fn, optimizer
        )
        print(
            f"    Epoch {epoch + 1}/{num_epochs} — "
            f"Loss: {avg_loss:.4f}, Acc: {train_acc:.4f}"
        )

    return model


def load_or_train(
    model_name, checkpoint_name,
    train_files, train_labels,
    test_files=None, test_labels=None,
    num_epochs=NUM_EPOCHS, batch_size=BATCH_SIZE, lr=LEARNING_RATE,
    eval_label=None,
):
    checkpoint_path = os.path.join(MODEL_DIR, checkpoint_name)
    model = create_model(model_name).to(DEVICE)

    if os.path.exists(checkpoint_path):
        model.load_state_dict(
            torch.load(checkpoint_path, map_location=DEVICE)
        )
        print(f"    Loaded checkpoint: {checkpoint_name}")
    else:
        print(f"    Training {model_name} ({checkpoint_name}) ...")
        train_ds = SpeechDataset(train_files, train_labels, is_training=True)
        train_dl = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=0
        )
        model = train_model(train_dl, model, num_epochs, lr)
        os.makedirs(MODEL_DIR, exist_ok=True)
        torch.save(model.state_dict(), checkpoint_path)
        print(f"    Saved checkpoint: {checkpoint_name}")

    results = None
    if test_files is not None and test_labels is not None:
        test_ds = SpeechDataset(test_files, test_labels, is_training=False)
        test_dl = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False, num_workers=0
        )
        label = eval_label or model_name
        true, pred, acc, cm = evaluate_model(test_dl, model, label=label)
        results = {"true": true, "pred": pred, "acc": acc, "cm": cm}

    return model, results


def make_dataloader(files, labels, is_training=False, batch_size=BATCH_SIZE):
    ds = SpeechDataset(files, labels, is_training=is_training)
    return DataLoader(
        ds, batch_size=batch_size,
        shuffle=is_training, num_workers=0,
    )
