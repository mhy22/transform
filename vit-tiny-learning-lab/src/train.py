"""Train ViT-Tiny. Test data is not used for model selection."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from src.data import build_dataloaders
from src.model import ViTTiny


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def save_checkpoint(path, model, optimizer, epoch, best_val_acc, config):
    state = {
        "epoch": epoch, "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_acc": best_val_acc, "config": config,
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    torch.save(state, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, _ = build_dataloaders(config)

    model = ViTTiny(
        image_size=config["image_size"], patch_size=config["patch_size"],
        in_channels=config["in_channels"], num_classes=config["num_classes"],
        embed_dim=config["embed_dim"], depth=config["depth"],
        num_heads=config["num_heads"], mlp_ratio=config["mlp_ratio"],
        dropout=config["dropout"], attention_dropout=config["attention_dropout"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    criterion = nn.CrossEntropyLoss()
    start_epoch, best_val_acc = 0, 0.0

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"]  # number of completed epochs
        best_val_acc = checkpoint["best_val_acc"]
        torch.set_rng_state(checkpoint["torch_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        random.setstate(checkpoint["python_rng_state"])
        if torch.cuda.is_available() and checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        print(f"Resumed after epoch {start_epoch}; best val acc={best_val_acc:.4f}")

    if start_epoch >= config["epochs"]:
        print(f"Checkpoint already reached {start_epoch} epochs; configured total is {config['epochs']}. Increase epochs to continue.")
        return

    history_path = output_dir / "history.csv"
    mode = "a" if history_path.exists() and start_epoch > 0 else "w"
    with history_path.open(mode, encoding="utf-8") as log:
        if mode == "w":
            log.write("epoch,train_loss,val_loss,val_accuracy\n")
        for epoch in range(start_epoch, config["epochs"]):
            model.train()
            running_loss, seen = 0.0, 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(images), labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * labels.size(0)
                seen += labels.size(0)
            train_loss = running_loss / seen
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            completed = epoch + 1
            print(f"Epoch {completed}/{config['epochs']} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
            log.write(f"{completed},{train_loss:.6f},{val_loss:.6f},{val_acc:.6f}\n")
            log.flush()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    "model_state_dict": model.state_dict(), "config": config,
                    "best_val_acc": best_val_acc, "epoch": completed,
                }, output_dir / "best_model.pth")
            save_checkpoint(output_dir / "latest_checkpoint.pth", model, optimizer, completed, best_val_acc, config)


if __name__ == "__main__":
    main()
