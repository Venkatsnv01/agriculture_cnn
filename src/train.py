import argparse
import os
from typing import Dict

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm

from data import build_dataloaders
from model import create_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--train_dir', type=str, required=True)
    p.add_argument('--val_dir', type=str, default=None)
    p.add_argument('--auto_split', type=float, nargs=3, default=None, help='e.g., 0.7 0.15 0.15 on a single folder')
    p.add_argument('--img_size', type=int, default=224)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--out_dir', type=str, default='runs/exp')
    p.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


def evaluate(model: nn.Module, loader, device: str) -> Dict[str, float]:
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.cpu())
            all_targets.append(targets.cpu())
    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_targets).numpy()
    acc = accuracy_score(y_true, y_pred)
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    return {'acc': acc, 'precision': pr, 'recall': rc, 'f1': f1}


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train_loader, val_loader, test_loader, class_names = build_dataloaders(
        args.train_dir, args.val_dir, args.img_size, args.batch_size, args.num_workers, args.auto_split
    )

    model = create_model(num_classes=len(class_names)).to(args.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = 0.0
    best_path = os.path.join(args.out_dir, 'best.pt')

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{args.epochs}')
        running_loss = 0.0
        for images, targets in pbar:
            images = images.to(args.device)
            targets = targets.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            pbar.set_postfix(loss=loss.item())

        scheduler.step()

        metrics = evaluate(model, val_loader, args.device)
        epoch_loss = running_loss / len(train_loader.dataset)
        print(f"Epoch {epoch}: loss={epoch_loss:.4f} val_acc={metrics['acc']:.4f} val_f1={metrics['f1']:.4f}")

        if metrics['f1'] > best_f1:
            best_f1 = metrics['f1']
            torch.save({'model_state': model.state_dict(), 'classes': class_names, 'args': vars(args)}, best_path)

    print(f'Best val F1: {best_f1:.4f}. Checkpoint: {best_path}')

    if test_loader is not None:
        ckpt = torch.load(best_path, map_location=args.device)
        model.load_state_dict(ckpt['model_state'])
        test_metrics = evaluate(model, test_loader, args.device)
        print(f"Test: acc={test_metrics['acc']:.4f} precision={test_metrics['precision']:.4f} recall={test_metrics['recall']:.4f} f1={test_metrics['f1']:.4f}")


if __name__ == '__main__':
    main()


