"""
scripts/train.py
Full training pipeline for Synaptix-Kinesis SLR model.
Supports: MLflow tracking, early stopping, LR scheduling, checkpointing.

Usage:
    python scripts/train.py --config mlops/configs/slr_config.yaml
    python scripts/train.py --config mlops/configs/slr_config.yaml --fast_dev  # quick test run
"""

import sys
import argparse
import yaml
import time
import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.slr.dataset import get_dataloaders
from src.slr.model import build_model


# ── Metrics ──────────────────────────────────────────────────────────────────

def accuracy(logits: torch.Tensor, labels: torch.Tensor, top_k: int = 1) -> float:
    preds = logits.topk(top_k, dim=1).indices
    correct = preds.eq(labels.view(-1, 1).expand_as(preds))
    return correct.any(dim=1).float().mean().item()


# ── Train / Val loops ─────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    total_loss, total_acc, n = 0, 0, 0

    for x, y in tqdm(loader, desc="Train", leave=False, ncols=80):
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=scaler is not None):
            logits = model(x)
            loss = criterion(logits, y)

        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc  += accuracy(logits, y) * bs
        n          += bs

    return total_loss / n, total_acc / n


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, total_acc, total_acc5, n = 0, 0, 0, 0

    for x, y in tqdm(loader, desc="Eval", leave=False, ncols=80):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc  += accuracy(logits, y, top_k=1) * bs
        total_acc5 += accuracy(logits, y, top_k=5) * bs
        n          += bs

    return total_loss / n, total_acc / n, total_acc5 / n


# ── Main training loop ────────────────────────────────────────────────────────

def train(config: dict, fast_dev: bool = False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🧠 Synaptix-Kinesis SLR Training")
    print(f"   Device   : {device}")
    print(f"   Config   : {config['experiment_name']}\n")

    # ── Data ──────────────────────────────────────────────────
    train_dl, val_dl, test_dl, n_classes, idx_to_class = get_dataloaders(
        data_dir=config["data_dir"],
        batch_size=config["batch_size"],
        max_seq_len=config["max_seq_len"],
        num_workers=config.get("num_workers", 2),
        top_k_classes=config.get("top_k_classes", None),
    )
    config["n_classes"] = n_classes
    print(f"   Classes  : {n_classes}")
    print(f"   Train    : {len(train_dl.dataset)} | Val: {len(val_dl.dataset)} | Test: {len(test_dl.dataset)}\n")

    # ── Model ─────────────────────────────────────────────────
    model = build_model(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   Model    : {config['architecture']} | {n_params:,} parameters\n")

    # ── Optimizer & Scheduler ─────────────────────────────────
    optimizer = AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    n_epochs = 2 if fast_dev else config["epochs"]

    warmup = LinearLR(optimizer, start_factor=0.1, total_iters=config.get("warmup_epochs", 5))
    cosine = CosineAnnealingLR(optimizer, T_max=n_epochs - config.get("warmup_epochs", 5), eta_min=1e-6)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[config.get("warmup_epochs", 5)])

    # ── Loss ──────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(label_smoothing=config.get("label_smoothing", 0.1))

    # ── Mixed precision ───────────────────────────────────────
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    # ── MLflow ────────────────────────────────────────────────
    mlflow.set_experiment(config["experiment_name"])
    ckpt_dir = Path("models/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0
    patience_counter = 0
    patience = config.get("patience", 10)

    with mlflow.start_run(run_name=f"{config['architecture']}_top{n_classes}"):
        mlflow.log_params({
            "architecture" : config["architecture"],
            "n_classes"    : n_classes,
            "d_model"      : config.get("d_model", "-"),
            "n_layers"     : config.get("n_layers"),
            "lr"           : config["lr"],
            "batch_size"   : config["batch_size"],
            "max_seq_len"  : config["max_seq_len"],
            "n_params"     : n_params,
        })

        for epoch in range(1, n_epochs + 1):
            t0 = time.time()

            train_loss, train_acc = train_epoch(model, train_dl, optimizer, criterion, device, scaler)
            val_loss, val_acc, val_acc5 = eval_epoch(model, val_dl, criterion, device)
            scheduler.step()

            elapsed = time.time() - t0
            lr = optimizer.param_groups[0]["lr"]

            print(
                f"Epoch {epoch:03d}/{n_epochs} | "
                f"Train loss {train_loss:.4f} acc {train_acc*100:.1f}% | "
                f"Val loss {val_loss:.4f} acc {val_acc*100:.1f}% top5 {val_acc5*100:.1f}% | "
                f"LR {lr:.2e} | {elapsed:.1f}s"
            )

            mlflow.log_metrics({
                "train_loss" : train_loss,
                "train_acc"  : train_acc,
                "val_loss"   : val_loss,
                "val_acc"    : val_acc,
                "val_acc5"   : val_acc5,
                "lr"         : lr,
            }, step=epoch)

            # ── Best checkpoint ────────────────────────────────
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                ckpt_path = ckpt_dir / f"best_{config['architecture']}.pt"
                torch.save({
                    "epoch"      : epoch,
                    "model_state": model.state_dict(),
                    "config"     : config,
                    "val_acc"    : val_acc,
                    "idx_to_class": idx_to_class,
                }, ckpt_path)
                print(f"  ✅ New best! val_acc={val_acc*100:.2f}% → saved {ckpt_path}")
                mlflow.log_artifact(str(ckpt_path))
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n⏹ Early stopping triggered at epoch {epoch}")
                    break

        # ── Final test evaluation ──────────────────────────────
        print("\n🔬 Final test evaluation...")
        best_ckpt = torch.load(ckpt_dir / f"best_{config['architecture']}.pt", map_location=device)
        model.load_state_dict(best_ckpt["model_state"])
        test_loss, test_acc, test_acc5 = eval_epoch(model, test_dl, criterion, device)
        print(f"   Test acc   : {test_acc*100:.2f}%")
        print(f"   Test top-5 : {test_acc5*100:.2f}%")

        mlflow.log_metrics({"test_acc": test_acc, "test_acc5": test_acc5})
        mlflow.pytorch.log_model(model, "slr_model")
        print(f"\n🎉 Training complete! Best val acc: {best_val_acc*100:.2f}%")
        print(f"   MLflow run logged. View with: mlflow ui")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="YAML config file path")
    parser.add_argument("--fast_dev", action="store_true", help="Quick 2-epoch test run")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    train(config, fast_dev=args.fast_dev)


if __name__ == "__main__":
    main()
