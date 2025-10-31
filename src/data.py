import os
from typing import Tuple, Optional

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(img_size: int, is_train: bool) -> transforms.Compose:
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])


def build_dataloaders(
    train_dir: str,
    val_dir: Optional[str],
    img_size: int,
    batch_size: int,
    num_workers: int = 4,
    auto_split: Optional[Tuple[float, float, float]] = None,
):
    train_tf = build_transforms(img_size, True)
    eval_tf = build_transforms(img_size, False)

    if auto_split is not None:
        total_ds = datasets.ImageFolder(train_dir, transform=train_tf)
        n_total = len(total_ds)
        train_p, val_p, test_p = auto_split
        n_train = int(n_total * train_p)
        n_val = int(n_total * val_p)
        n_test = n_total - n_train - n_val
        train_ds, val_ds, test_ds = random_split(total_ds, [n_train, n_val, n_test])
        # Assign eval transforms to val/test
        val_ds.dataset.transform = eval_tf
        test_ds.dataset.transform = eval_tf
        class_names = total_ds.classes
    else:
        if val_dir is None:
            raise ValueError("val_dir must be provided when auto_split is None")
        train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
        val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)
        test_dir = os.path.join(os.path.dirname(train_dir), 'test')
        test_ds = datasets.ImageFolder(test_dir, transform=eval_tf) if os.path.isdir(test_dir) else None
        class_names = train_ds.classes

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = (
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        if test_ds is not None else None
    )

    return train_loader, val_loader, test_loader, class_names


