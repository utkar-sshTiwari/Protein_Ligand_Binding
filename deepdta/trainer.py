"""One training routine shared by train_graphdta.py and benchmark.py (any model whose batches are (*inputs, label))."""
import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn

from .engine import evaluate, train_one_epoch


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def fit_model(model, train_loader, val_loader, test_loader, epochs, lr, device, ckpt_path=None, ckpt_extra=None,
              writer=None, log=print):
    """Adam + MSE. The epoch with the best VALIDATION MSE is kept; the test set is scored once, at the end."""
    t0 = time.time()
    model = model.to(device)
    optimizer, loss_fn = torch.optim.Adam(model.parameters(), lr=lr), nn.MSELoss()
    history, best_val, best_state, best_epoch = [], float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        train_mse = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_m, _, _ = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_m["mse"], "val_ci": val_m["ci"]})
        if writer is not None:
            writer.add_scalar("MSE/train", train_mse, epoch); writer.add_scalar("MSE/val", val_m["mse"], epoch)
            writer.add_scalar("CI/val", val_m["ci"], epoch)
        if log:
            log(f"epoch {epoch:3d} | train MSE {train_mse:.4f} | val MSE {val_m['mse']:.4f} | val CI {val_m['ci']:.4f}")
        if val_m["mse"] < best_val:
            best_val, best_epoch, best_state = val_m["mse"], epoch, copy.deepcopy(model.state_dict())
            if ckpt_path is not None:
                torch.save({"model_state": best_state, "epoch": epoch, **(ckpt_extra or {})}, ckpt_path)
    model.load_state_dict(best_state)
    test_m, preds, trues = evaluate(model, test_loader, device)
    return {"model": model, "history": history, "best_epoch": best_epoch, "val_best_mse": best_val, "test": test_m,
            "preds": preds, "trues": trues, "n_params": sum(p.numel() for p in model.parameters()),
            "seconds": time.time() - t0}
