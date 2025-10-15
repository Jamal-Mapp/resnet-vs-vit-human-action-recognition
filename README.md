# ResNet18 vs ViT — Human Action Recognition

This project compares **ResNet18** and **Vision Transformer (ViT-B/16)** on the **Human Action Recognition Dataset** from Kaggle.  
It demonstrates training, evaluation, and visualization of sample predictions in PyTorch.

---

## Dataset
Dataset: [Human Action Recognition Dataset (Kaggle)](https://www.kaggle.com/datasets/shashankrapolu/human-action-recognition-dataset)

___

The dataset contains images of human actions including:
- Jumping
- Running
- Pull Ups
- Push Ups
- Cycling
- Sit Ups

The script will automatically download and unzip the dataset if it is not present.

___


## Model Comparison

| Model       | Pretrained | Learning Rate | Epochs | Notes |
|------------|------------|---------------|--------|-------|
| ResNet18   |  Yes     | 1e-3          | 5      | CNN-based baseline |
| ViT-B/16   |  Yes     | 1e-4          | 5      | Transformer-based |

---

## Training & Evaluation

Run the following command:

```bash
python har-resnet-vit.py --epochs 5 --batch-size 32
```
