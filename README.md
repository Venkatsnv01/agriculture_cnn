# Smart Agriculture CNN (Soil Type Classification)

A Convolutional Neural Network implementation for classifying soil images into 7 types: Alluvial Soil, Arid Soil, Black Soil, Laterite Soil, Mountain Soil, Red Soil, and Yellow Soil.

## Setup

1. Create and activate a Python 3.9+ environment
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset

The project includes a script to download and organize the dataset from GitHub:
```bash
python scripts/fetch_soil_dataset.py --output_dir data --split 0.7 0.15 0.15
```

This downloads the dataset, extracts images from class directories, and splits them into train/val/test sets (70%/15%/15%) organized as:
```
data/
  train/
    Alluvial_Soil/
    Arid_Soil/
    Black_Soil/
    Laterite_Soil/
    Mountain_Soil/
    Red_Soil/
    Yellow_Soil/
  val/
    [same structure]
  test/
    [same structure]
```

## Training

Train the model:
```bash
python src/train.py \
  --train_dir data/train \
  --val_dir data/val \
  --img_size 224 \
  --batch_size 32 \
  --epochs 50 \
  --lr 1e-3 \
  --out_dir runs/exp1
```

The script trains the CNN, saves the best checkpoint based on validation F1 score, and optionally evaluates on the test set.

## Evaluation

Evaluate a trained model:
```bash
python src/eval.py \
  --test_dir data/test \
  --checkpoint runs/exp1/best.pt
```

Reports classification metrics (precision, recall, F1-score) per class, overall accuracy, and confusion matrix.

## Model Architecture

- **Architecture**: 3-block CNN with BasicBlock modules (32→64→128 channels)
- **Input**: 224×224 RGB images
- **Preprocessing**: Resize, center-crop, normalize with ImageNet statistics
- **Augmentation**: RandomResizedCrop and RandomHorizontalFlip during training
- **Optimizer**: Adam (lr=1e-3, weight_decay=1e-4)
- **Loss**: CrossEntropyLoss
- **Scheduler**: CosineAnnealingLR
- **Defaults**: 50 epochs, batch size 32
