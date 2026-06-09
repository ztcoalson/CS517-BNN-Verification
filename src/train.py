import os
import torch
import argparse
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

from model import (
    SimpleBNN, 
    BinarizeImage, 
    bnn_forward_from_saved, 
    binarize
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a simple BNN on MNIST and save binary weights for verification.")
    parser.add_argument('--data-dir', type=str, default='../data', help='Directory to download/load MNIST data')
    parser.add_argument('--save-path', type=str, required=True, help='Path to save the trained model\'s binary weights (e.g., weights/bnn_weights.pt)')
    parser.add_argument('--dataset', type=str, default='MNIST', choices=['MNIST', 'FashionMNIST'], help='Dataset to use for training')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')

    # Model
    parser.add_argument('--hidden-size', type=int, default=128, help='Number of hidden units in the BNN')
    parser.add_argument('--image-size', type=int, default=14, help='Size to which MNIST images will be resized (image-size x image-size)')

    # Training
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=256, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if os.path.exists(args.save_path):
        print(f"Error: File {args.save_path} already exists. Please choose a different path or remove the existing file.")
        return
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    # Data Loading and Transformation
    transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        BinarizeImage() 
    ])

    if args.dataset == 'MNIST':
        train_dataset = datasets.MNIST(root=args.data_dir, train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST(root=args.data_dir, train=False, download=True, transform=transform)
    else:
        train_dataset = datasets.FashionMNIST(root=args.data_dir, train=True, download=True, transform=transform)
        test_dataset = datasets.FashionMNIST(root=args.data_dir, train=False, download=True, transform=transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Training Setup
    model = SimpleBNN(
        input_size=args.image_size * args.image_size,
        hidden_size=args.hidden_size,
        output_size=10
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Training Loop
    epochs = args.epochs
    print(f"Starting training on {device}...")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
        accuracy = 100. * correct / total
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f} | Accuracy: {accuracy:.2f}%")

    model.eval()

    # Save the trained model's binary weights
    print("Extracting binary weights and BN parameters...")
    saved = {
        'fc1.weight': binarize(model.fc1.weight).detach().cpu(),
        'bn1.gamma':  model.bn1.weight.detach().cpu(),
        'bn1.beta':   model.bn1.bias.detach().cpu(),
        'bn1.mean':   model.bn1.running_mean.detach().cpu(),
        'bn1.var':    model.bn1.running_var.detach().cpu(),
        'bn1.eps':    model.bn1.eps,

        'fc2.weight': binarize(model.fc2.weight).detach().cpu(),
    }

    # Sanity check
    print("Checking saved tensors vs. trained model...")
    with torch.no_grad():
        mismatches = 0
        total = 0
        for data, target in test_loader:
            saved_pred = bnn_forward_from_saved(data, saved)
            model_pred = model(data.to(device)).argmax(-1).cpu()
            mismatches += (saved_pred != model_pred).sum().item()
            total += data.size(0)
        print(f"Saved-vs-trained mismatches: {mismatches} / {total}")
        assert mismatches == 0, "Saved representation does not match trained model predictions!"

    torch.save(saved, args.save_path)
    print(f"Model weights saved to {args.save_path}")


if __name__ == "__main__":
    main()