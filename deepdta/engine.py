import torch

from .metrics import regression_metrics


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        *xs, y = [t.to(device) for t in batch]      # last tensor is the label, the rest are model inputs
        optimizer.zero_grad()
        loss = loss_fn(model(*xs), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, trues = [], []
    for batch in loader:
        *xs, y = batch
        preds.append(model(*[t.to(device) for t in xs]).cpu())
        trues.append(y)
    return torch.cat(preds).numpy(), torch.cat(trues).numpy()


def evaluate(model, loader, device):
    preds, trues = predict(model, loader, device)
    return regression_metrics(trues, preds), preds, trues
