"""Evaluate the held-out CIFAR-10 test set using best validation checkpoint."""
import argparse
from pathlib import Path
import torch
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from src.data import build_dataloaders
from src.model import ViTTiny


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="artifacts/best_model.pth")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    _, _, test_loader = build_dataloaders(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ViTTiny(
        image_size=config["image_size"], patch_size=config["patch_size"],
        in_channels=config["in_channels"], num_classes=config["num_classes"],
        embed_dim=config["embed_dim"], depth=config["depth"],
        num_heads=config["num_heads"], mlp_ratio=config["mlp_ratio"],
        dropout=config["dropout"], attention_dropout=config["attention_dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    labels_all, preds_all = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            preds_all.extend(model(images.to(device)).argmax(1).cpu().tolist())
            labels_all.extend(labels.tolist())
    classes = test_loader.dataset.classes
    print(classification_report(labels_all, preds_all, target_names=classes))
    cm = confusion_matrix(labels_all, preds_all)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("ViT-Tiny CIFAR-10 Confusion Matrix")
    plt.tight_layout()
    output = Path(config["output_dir"]) / "test_confusion_matrix.png"
    plt.savefig(output, dpi=160)
    print(f"Saved confusion matrix to {output}")


if __name__ == "__main__":
    main()
