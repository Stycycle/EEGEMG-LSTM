import torch
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

def evaluate(model, test_loader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            pred = torch.argmax(logits, dim=1)
            preds.extend(pred.cpu().numpy())
            labels.extend(y.cpu().numpy())
    # preds = np.concatenate(preds)
    # labels = np.concatenate(labels)
    cm = confusion_matrix(labels, preds)
    acc = accuracy_score(labels, preds)
    return acc, cm