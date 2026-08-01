"""Train the traffic-sign CNN and save the best checkpoint + metrics.

Run:
    python -m src.train --epochs 8
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from .data import get_loaders
from .model import TrafficSignCNN

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
CKPT_PATH = MODELS_DIR / "gtsrb_cnn.pth"
METRICS_PATH = MODELS_DIR / "metrics.json"


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return correct / total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_loader, test_loader = get_loaders(args.batch_size)
    model = TrafficSignCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    MODELS_DIR.mkdir(exist_ok=True)
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        t0 = time.time()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        scheduler.step()

        train_loss = running / len(train_loader.dataset)
        acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch}/{args.epochs} | loss {train_loss:.4f} | "
              f"test acc {acc*100:.2f}% | {time.time()-t0:.0f}s")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), CKPT_PATH)

    METRICS_PATH.write_text(json.dumps({
        "best_test_accuracy": round(best_acc, 4),
        "epochs": args.epochs,
        "params": sum(p.numel() for p in model.parameters()),
    }, indent=2))
    print(f"Best test accuracy: {best_acc*100:.2f}% — saved to {CKPT_PATH.name}")


if __name__ == "__main__":
    main()
