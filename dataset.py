from torchvision import datasets
from torchvision import transforms
from torch.utils.data import DataLoader


# Convert images to tensors
transform = transforms.ToTensor()


# Download training dataset
train_dataset = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)


# Download testing dataset
test_dataset = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)


# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)