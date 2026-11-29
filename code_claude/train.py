"""train.py - train and evaluate ONE (model, noise) configuration.

Example:
    python train.py --data data/radar_60ghz.pkl --model lstm --noise white
    python train.py --data synthetic.pkl --model mmt --noise pareto --noise-factor 1 --epochs 30
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, roc_auc_score,
                             roc_curve)

from code_claude.data import LAYOUTS, NOISE_KINDS, NoiseConfig, prepare_data
from code_claude.models import DEFAULT_LR, FEATURE_KIND, MODEL_NAMES, build_model, count_parameters


# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_optimizer(model: nn.Module, lr: float, weight_decay: float):
    """Adam. Models exposing l2_parameters() (the MMT) get weight decay on those layers only."""
    dense = list(model.l2_parameters()) if hasattr(model, "l2_parameters") else []
    ids = {id(p) for p in dense}
    groups = [{"params": [p for p in model.parameters() if id(p) not in ids], "weight_decay": 0.0}]
    if dense:
        groups.append({"params": dense, "weight_decay": weight_decay})
    return torch.optim.Adam(groups, lr=lr)


def run_epoch(model, loader, criterion, device, optimizer=None, grad_clip=1.0):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            if train:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
    return total_loss / n, correct / n


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, labels = [], []
    for xb, yb in loader:
        logits.append(model(xb.to(device)).cpu())
        labels.append(yb)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def compute_metrics(y_true, logits, class_names):
    prob = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    y_pred = prob.argmax(1)
    k = len(class_names)
    auc = {}
    for c, name in enumerate(class_names):  # one-vs-rest ROC-AUC (the paper reports per-class AUC)
        pos = (y_true == c).astype(int)
        auc[name] = float(roc_auc_score(pos, prob[:, c])) if 0 < pos.sum() < len(pos) else None
    valid = [v for v in auc.values() if v is not None]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "auc_per_class": auc,
        "auc_macro": float(np.mean(valid)) if valid else None,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(k)).tolist(),
    }, prob


def save_plots(out_dir: Path, y_true, prob, cm, class_names, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for c, name in enumerate(class_names):
        pos = (y_true == c).astype(int)
        if 0 < pos.sum() < len(pos):
            fpr, tpr, _ = roc_curve(pos, prob[:, c])
            ax[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(pos, prob[:, c]):.2f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(title="ROC (one-vs-rest)", xlabel="False positive rate", ylabel="True positive rate")
    ax[0].legend(fontsize=8)
    cm = np.array(cm)
    ax[1].imshow(cm, cmap="Blues")
    ax[1].set(title="Confusion matrix", xlabel="Predicted", ylabel="True",
              xticks=range(len(class_names)), yticks=range(len(class_names)))
    ax[1].set_xticklabels(class_names, rotation=30, ha="right", fontsize=8)
    ax[1].set_yticklabels(class_names, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax[1].text(j, i, cm[i, j], ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax[2].plot([h["train_loss"] for h in history], label="train")
    ax[2].plot([h["val_loss"] for h in history], label="val")
    ax[2].set(title="Loss", xlabel="epoch")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "report.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--data", required=True, help="path to .pkl file")
    g.add_argument("--layout", choices=LAYOUTS, default="complex", help="how the raw array encodes I/Q")
    g.add_argument("--time-axis", type=int, default=1, help="axis of the raw array that is slow-time")
    g.add_argument("--x-key"), g.add_argument("--y-key"), g.add_argument("--group-key")
    g.add_argument("--split", choices=["block", "random"], default="block")
    g.add_argument("--limit-per-class", type=int, default=None, help="debug: use only N samples per class")
    g.add_argument("--scaler", choices=["zscore", "robust"], default="zscore")
    n = p.add_argument_group("noise (paper defaults)")
    n.add_argument("--noise", choices=NOISE_KINDS, default="none")
    n.add_argument("--noise-on", choices=["all", "test"], default="all",
                   help="all = train/val/test noisy (paper); test = train clean, test noisy")
    n.add_argument("--noise-factor", type=float, default=10.0)
    n.add_argument("--pareto-alpha", type=float, default=1.5)
    n.add_argument("--impulse-ratio", type=float, default=1.0)
    n.add_argument("--n-paths", type=int, default=10)
    n.add_argument("--max-delay", type=int, default=10)
    n.add_argument("--max-intensity", type=float, default=10.0)
    t = p.add_argument_group("training")
    t.add_argument("--model", choices=MODEL_NAMES, default="lstm")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--lr", type=float, default=None, help="default depends on model")
    t.add_argument("--weight-decay", type=float, default=1e-3, help="L2 on MMT dense layers")
    t.add_argument("--patience", type=int, default=10, help="early stopping on val loss")
    t.add_argument("--grad-clip", type=float, default=1.0)
    t.add_argument("--class-weight", action="store_true", help="inverse-frequency loss weights")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="auto")
    t.add_argument("--out-dir", default="runs")
    t.add_argument("--no-plots", action="store_true")
    t.add_argument("--quiet", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    set_seed(args.seed)
    device = pick_device(args.device)
    noise = NoiseConfig(kind=args.noise, factor=args.noise_factor, alpha=args.pareto_alpha,
                        impulse_ratio=args.impulse_ratio, n_paths=args.n_paths,
                        max_delay=args.max_delay, max_intensity=args.max_intensity)
    data = prepare_data(
        args.data, FEATURE_KIND[args.model], noise, noise_on=args.noise_on, layout=args.layout,
        time_axis=args.time_axis, x_key=args.x_key, y_key=args.y_key, group_key=args.group_key,
        split=args.split, scaler=args.scaler, seed=args.seed, batch_size=args.batch_size,
        limit_per_class=args.limit_per_class,
    )
    classes, loaders = data["classes"], data["loaders"]
    model = build_model(args.model, data["in_dim"], len(classes), data["seq_len"]).to(device)
    lr = args.lr or DEFAULT_LR[args.model]
    optimizer = make_optimizer(model, lr, args.weight_decay)
    weight = None
    if args.class_weight:
        cnt = np.bincount(data["train_labels"], minlength=len(classes)).astype(np.float32)
        weight = torch.tensor(cnt.sum() / (len(cnt) * np.maximum(cnt, 1)), device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)

    log = (lambda *a: None) if args.quiet else print
    log(f"[{args.model} | noise={args.noise}] device={device} params={count_parameters(model):,} "
        f"in_dim={data['in_dim']} T={data['seq_len']} splits={data['split_sizes']} classes={classes}")

    history, best_state, best_val, bad, t0 = [], None, float("inf"), 0, time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer, args.grad_clip)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc})
        log(f"  epoch {epoch:3d} | train {tr_loss:.4f}/{tr_acc:.3f} | val {va_loss:.4f}/{va_acc:.3f}")
        if va_loss < best_val - 1e-4:
            best_val, bad, best_state = va_loss, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= args.patience:
                log(f"  early stop at epoch {epoch}")
                break
    model.load_state_dict(best_state)

    logits, y_true = predict(model, loaders["test"], device)
    metrics, prob = compute_metrics(y_true, logits, classes)
    result = {"model": args.model, "noise": args.noise, "seed": args.seed, "classes": classes,
              "params": count_parameters(model), "train_seconds": round(time.time() - t0, 1),
              "epochs_run": len(history), "best_val_loss": best_val, "split_sizes": data["split_sizes"],
              "test": metrics, "args": vars(args), "history": history}
    out = Path(args.out_dir) / f"{args.model}_{args.noise}_{args.noise_on}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    torch.save(best_state, out / "best.pt")
    if not args.no_plots:
        save_plots(out, y_true, prob, metrics["confusion_matrix"], classes, history)
    log(f"  TEST acc={metrics['accuracy']:.4f} macroF1={metrics['macro_f1']:.4f} "
        f"AUC={metrics['auc_per_class']}  -> {out}")
    return result


if __name__ == "__main__":
    main()
