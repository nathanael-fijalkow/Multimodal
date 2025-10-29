"""
Part 1: Vision Transformer (ViT) Training on MNIST
Demonstrates how to train a Vision Transformer from scratch
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
import numpy as np
import time
from vit_model import VisionTransformer


class MNISTColorDataset(Dataset):
    """Convert MNIST to RGB for ViT training"""
    
    def __init__(self, mnist_split):
        self.mnist_split = mnist_split
    
    def __len__(self):
        return len(self.mnist_split)
    
    def __getitem__(self, idx):
        batch_item = {}
        mnist_image = self.mnist_split[idx][0]
        # Convert grayscale to RGB
        batch_item["input"] = torch.cat([mnist_image, mnist_image, mnist_image], axis=0)
        batch_item["label"] = torch.LongTensor(np.array([self.mnist_split[idx][1]]))
        return batch_item


def train_vit_mnist(
    subset_size: int = 10_000,
    num_epochs: int = 5,
    batch_size: int = 128,
    learning_rate: float = 1e-3
):
    """
    Train a Vision Transformer on MNIST dataset.
    
    Args:
        subset_size: Number of training samples to use
        num_epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate
    """
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")
    
    # Load MNIST datasets
    print("Loading MNIST dataset...")
    mnist_trainset = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transforms.ToTensor()
    )
    subset_indices = range(subset_size)
    mnist_trainset = Subset(mnist_trainset, subset_indices)
    
    mnist_testset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transforms.ToTensor()
    )
    
    # Create datasets
    mnist_train = MNISTColorDataset(mnist_trainset)
    mnist_test = MNISTColorDataset(mnist_testset)
    
    # Create data loaders
    train_loader = DataLoader(mnist_train, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(mnist_test, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # Initialize the model
    print("Initializing Vision Transformer...")
    model = VisionTransformer(
        img_size=28,
        patch_size=4,
        in_channels=3,
        num_classes=10,
        embed_dim=192,
        num_heads=6,
        num_layers=6,
        mlp_dim=384,
        dropout_rate=0.1
    ).to(device)
    
    # Move position embeddings to device
    model.image_embedding.position_embeding = model.image_embedding.position_embeding.to(device)
    
    # Define loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    
    # Training loop
    print(f"\nStarting training for {num_epochs} epochs...")
    train_losses = []
    test_losses = []
    test_accuracies = []
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        start_time = time.time()
        
        for i, batch in enumerate(train_loader):
            inputs, labels = batch['input'].to(device), batch['label'][:, 0].to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        epoch_train_loss = running_loss / len(train_loader)
        train_losses.append(epoch_train_loss)
        scheduler.step()
        
        # Evaluation
        model.eval()
        correct = 0
        total = 0
        test_loss = 0.0
        
        with torch.no_grad():
            for batch in test_loader:
                inputs, labels = batch['input'].to(device), batch['label'][:, 0].to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                test_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_test_loss = test_loss / len(test_loader)
        test_losses.append(epoch_test_loss)
        accuracy = 100 * correct / total
        test_accuracies.append(accuracy)
        
        epoch_duration = time.time() - start_time
        
        print(f"Epoch [{epoch+1}/{num_epochs}], "
              f"Train Loss: {epoch_train_loss:.4f}, "
              f"Test Loss: {epoch_test_loss:.4f}, "
              f"Test Accuracy: {accuracy:.2f}%, "
              f"Time: {epoch_duration:.2f}s")
    
    print("\nTraining finished!")
    print(f"Final Test Accuracy: {test_accuracies[-1]:.2f}%")
    
    return model, train_losses, test_losses, test_accuracies


if __name__ == "__main__":
    # Train the model
    model, train_losses, test_losses, test_accuracies = train_vit_mnist(
        subset_size=10_000,
        num_epochs=5,
        batch_size=128
    )
    
    print("\n" + "="*50)
    print("Demo completed! Vision Transformer trained on MNIST.")
    print("="*50)
