import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


BATCH_SIZE = 128

# Convert images into PyTorch tensors
transform = transforms.Compose([
    transforms.ToTensor()
])

# Download training dataset
train_dataset = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

# Create batches for training
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

if __name__ == "__main__":

    print("Training samples:", len(train_dataset))

    images, labels = next(iter(train_loader))

    print("Batch shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("Minimum pixel value:", images.min().item())
    print("Maximum pixel value:", images.max().item())

    # Display sample images
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))

    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].squeeze(), cmap="gray")
        ax.set_title(f"Digit: {labels[i].item()}")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("outputs/mnist_samples.png")
    plt.show()