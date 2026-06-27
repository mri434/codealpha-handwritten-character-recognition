# predict.py

import torch
from PIL import Image
from torchvision import transforms

from model import CNN


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CNN().to(device)
model.load_state_dict(torch.load("character_model.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

image_path = "samples/OIP.jpg"

image = Image.open(image_path)
image = transform(image)
image = image.unsqueeze(0).to(device)

with torch.no_grad():
    output = model(image)
    prediction = torch.argmax(output, dim=1)

print(f"Predicted Digit: {prediction.item()}")