import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import time

# 1. Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

# 2. Data Loading
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 3. Load Pre-trained Model
model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)

# 4. Modify the Model
for param in model.parameters():
    param.requires_grad = False  # Freeze all layers

num_classes = 10  # CIFAR-10 has 10 classes
model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)

# move model to device
model = model.to(device)

# 5. Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier[6].parameters(), lr=0.001)

# 6. Evaluation Function
@torch.no_grad()
def evaluate(model, test_loader, criterion=criterion):
    model.eval()
    correct = 0
    total = 0
    test_loss = 0.0

    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        
        loss = criterion(outputs, labels)
        test_loss += loss.item() * images.size(0)
       
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = test_loss / total
    accuracy = correct / total
    print(f'Test Loss: {avg_loss:.4f}, Test Accuracy: {accuracy:.4f}')


# 7. Training Loop
def train_model(model, train_loader, test_loader, criterion, optimizer, epochs):
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            inputs, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            correct = (outputs.argmax(dim=1) == labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_accuracy = correct / len(train_dataset)
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {train_loss:.4f}, Accuracy: {train_accuracy:.4f}')

        evaluate(model, test_loader)

# 8. Save the Model
torch.save(model.state_dict(), 'vgg_pretrained_cifar10.h5')
print("Model saved as 'vgg2_pretrained_cifar10.h5'")


time_start = time.time()
# 9. Start Training
print("Starting training...")
train_model(model, train_loader, test_loader, criterion, optimizer, epochs=10)
time_end = time.time()
print(f"Training completed in {time_end - time_start:.2f} seconds")
print("Training finished successfully!")