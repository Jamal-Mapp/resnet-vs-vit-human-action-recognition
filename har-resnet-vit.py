## ---------------------------
# train_eval.py
# Train and evaluate
# ResNet18 vs ViT on
# Human Action Recognition dataset
# ---------------------------

import os
import torch
import torchvision
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import numpy as np
from torchvision.models import vit_b_16

# ---------------------------
# Kaggle Dataset Download
# ---------------------------
def download_dataset():
    os.environ['KAGGLE_USERNAME'] = 'YOUR_KAGGLE_USERNAME'
    os.environ['KAGGLE_KEY'] = 'YOUR_KAGGLE_KEY'

    if not os.path.exists('har_data'):
        os.system('kaggle datasets download -d shashankrapolu/human-action-recognition-dataset')
        os.system('unzip -q human-action-recognition-dataset.zip -d har_data')

# ---------------------------
# Training function
# ---------------------------
def train_model(model, trainloader, criterion, optimizer, device, epochs=5, log_file="training_log.txt"):
    with open(log_file, "w") as f:
        for epoch in range(epochs):
            running_loss = 0.0
            model.train()
            for inputs, labels in trainloader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            avg_loss = running_loss / len(trainloader)
            log_line = f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}"
            print(log_line)
            f.write(log_line + "\n")

# ---------------------------
# Evaluation function
# ---------------------------
def evaluate_model(model, testloader, device, class_names):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))

# ---------------------------
# Show sample predictions
# ---------------------------
def show_predictions(model, testloader, device, class_names, num=4):
    def imshow(inp, title=None):
        inp = inp.numpy().transpose((1, 2, 0))
        inp = np.clip(inp * np.array([0.229,0.224,0.225]) + np.array([0.485,0.456,0.406]),0,1)
        plt.imshow(inp)
        if title is not None:
            plt.title(title)
        plt.pause(0.001)

    dataiter = iter(testloader)
    images, labels = next(dataiter)
    images = images.to(device)
    outputs = model(images)
    _, preds = torch.max(outputs, 1)

    for i in range(min(num, len(images))):
        plt.figure()
        imshow(images[i].cpu(), title=f"Predicted: {class_names[preds[i]]}")

# ---------------------------
# Main
# ---------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    args, _ = parser.parse_known_args()  # ignore unknown args (Colab)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Download dataset if not exists
    download_dataset()

    # Paths
    train_path = './har_data/Structured/train'
    test_path = './har_data/Structured/test'

    # Transforms
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    # Datasets & loaders
    trainset = datasets.ImageFolder(root=train_path, transform=transform)
    testset = datasets.ImageFolder(root=test_path, transform=transform)
    trainloader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True)
    testloader = DataLoader(testset, batch_size=args.batch_size, shuffle=False)
    class_names = trainset.classes

    # Train both models sequentially
    for model_name in ["resnet18","vit"]:
        print(f"\n===== Training {model_name} =====\n")

        if model_name=="resnet18":
            model = models.resnet18(pretrained=True)
            model.fc = nn.Linear(model.fc.in_features, len(class_names))
            lr = 1e-3
        else:
            model = vit_b_16(pretrained=True)
            model.heads.head = nn.Linear(model.heads.head.in_features, len(class_names))
            lr = 1e-4
        model = model.to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)
        log_file = f"{model_name}_training_log.txt"

        # Train
        train_model(model, trainloader, criterion, optimizer, device, args.epochs, log_file)

        # Evaluate
        print(f"\n===== Evaluation for {model_name} =====\n")
        evaluate_model(model, testloader, device, class_names)

        # Sample predictions
        show_predictions(model, testloader, device, class_names, num=4)

if __name__=="__main__":
    main()