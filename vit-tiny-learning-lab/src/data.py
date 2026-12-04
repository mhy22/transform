"""CIFAR-10 train/validation/test loaders."""
import torch
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms


def build_dataloaders(config):
    mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(mean, std)
    ])
    data_dir = config["data_dir"]
    train_aug = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_transform)
    train_eval = datasets.CIFAR10(data_dir, train=True, download=True, transform=eval_transform)
    test_set = datasets.CIFAR10(data_dir, train=False, download=True, transform=eval_transform)

    val_size = int(len(train_aug) * config["val_ratio"])
    train_size = len(train_aug) - val_size
    generator = torch.Generator().manual_seed(config["seed"])
    train_subset, val_subset = random_split(train_aug, [train_size, val_size], generator=generator)
    val_subset = Subset(train_eval, val_subset.indices)

    kwargs = {"num_workers": config["num_workers"], "pin_memory": torch.cuda.is_available()}
    train_loader = DataLoader(train_subset, batch_size=config["batch_size"], shuffle=True, **kwargs)
    val_loader = DataLoader(val_subset, batch_size=config["eval_batch_size"], shuffle=False, **kwargs)
    test_loader = DataLoader(test_set, batch_size=config["eval_batch_size"], shuffle=False, **kwargs)
    return train_loader, val_loader, test_loader
