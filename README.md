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

The script will automatically download and unzip the dataset if it is not present. The download uses the Kaggle CLI, so Kaggle credentials must be configured first (`YOUR_KAGGLE_USERNAME` / `YOUR_KAGGLE_KEY` placeholders in `har-resnet-vit.py`).

___


## Model Comparison

| Model       | Pretrained | Learning Rate | Epochs | Notes |
|------------|------------|---------------|--------|-------|
| ResNet18   |  Yes     | 1e-3          | 5      | CNN-based baseline |
| ViT-B/16   |  Yes     | 1e-4          | 5      | Transformer-based |

---

## Setup

You can install dependencies using either **conda** or **pip**:

### Option 1: Conda (recommended for GPU support)

```bash
conda env create -f environment.yml
conda activate har-resnet-vit
```
### Option 2: pip (CPU-only or lightweight setup)

```bash
pip install -r requirements.txt
```

---

## Usage

Run the following command:

```bash
python har-resnet-vit.py --epochs 5 --batch-size 32
```

The script will:  
- Download the dataset (if not already downloaded)  
- Train ResNet18 and ViT-B/16  
- Save training logs to resnet18_training_log.txt and vit_training_log.txt  
- Print test accuracy and classification reports  
- Display sample predictions with images

## Sample Output

===== Training resnet18 =====  
Epoch 1/5, Loss: 1.24  
...  
===== Evaluation for resnet18 =====  
Test Accuracy: 92.3%  

Classification Report:  

| Class    | Precision | Recall | F1-Score | Support |
|----------|-----------|--------|----------|---------|
| Cycling  | 0.95      | 0.93   | 0.94     | 100     |
| Jumping  | 0.90      | 0.91   | 0.91     | 100     |
...

> **Illustrative only.** The sample output above, including "Test Accuracy: 92.3%", is an example of the print format. It is not a recorded result: no training logs or result files are stored in this repository. Do not cite these numbers.

---

## Repository Contents

| File | Description |
|------|-------------|
| `har-resnet-vit.py` | Script version (supports `--epochs` and `--batch-size`). |
| `notebooks/har-resnet-vit.ipynb` | Notebook version. |
| `requirements.txt`, `environment.yml` | Dependencies (not pinned). |
| `CITATION.cff` | Citation metadata. |
| `LICENSE` | MIT License. |
