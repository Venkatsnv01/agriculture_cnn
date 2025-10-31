import argparse

import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets

from data import build_transforms
from model import create_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--test_dir', type=str, required=True)
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--img_size', type=int, default=224)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


def main():
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location=args.device)
    class_names = ckpt['classes']
    model = create_model(num_classes=len(class_names))
    model.load_state_dict(ckpt['model_state'])
    model.to(args.device)

    eval_tf = build_transforms(args.img_size, False)
    test_ds = datasets.ImageFolder(args.test_dir, transform=eval_tf)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, 
                            num_workers=args.num_workers, pin_memory=True)

    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(args.device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1)
            y_true.extend(targets.tolist())
            y_pred.extend(preds.cpu().tolist())

    print(classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0))
    print('Confusion matrix:')
    print(confusion_matrix(y_true, y_pred))


if __name__ == '__main__':
    main()

