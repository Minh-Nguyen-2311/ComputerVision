#--Train a simple CNN model that detects digits--#

import torch 
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import torchvision.utils as utils
import torch.nn.functional as functional

from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image
from torchmetrics import Accuracy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#--1. Select GPU --#

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("Using: ", device);

if torch.cuda.is_available():
    print("GPU: ", torch.cuda.get_device_name(0))

#--2. Dataset --#
#--Number of images used for training purposes
batch_size = 10 

train_dataset = datasets.MNIST(root="data", download=True, train=True, transform=transforms.ToTensor())

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

test_dataset = datasets.MNIST(root="data", download=True, train=False, transform=transforms.ToTensor())

test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=True)

print(f"Training samples: {len(train_dataset)}")
print(f"Testing samples: {len(test_dataset)}")
print(f"Batch size:  {batch_size}")

def imshow(img):
   npimg = img.numpy()
   plt.imshow(np.transpose(npimg, (1, 2, 0)))
   plt.show()

# get some random training images
dataiter = iter(train_loader)
images, labels = next(dataiter)
labels
# show images
imshow(utils.make_grid(images))

#--3. CNN model --#
class CNN(nn.Module):
    def __init__(self, in_channels, num_classes):
        # in_channels: Number of channels in the input image
        # num_classes: Number of classes to predict
        # Assign module before __init__ call
        super(CNN, self).__init__()

        # 1st convolutional layer (2-dimensions picture)
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=8, kernel_size=3, padding=1)
        # Max pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        # 2nd convolutional layer (2-dimensions picture)
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1)
        # Fully connected layer
        self.fc1 = nn.Linear(16*7*7, num_classes)

    def forward(self, x):
        # define the forward pass of the neural network
        x = functional.relu(self.conv1(x))  # Apply first convolution and ReLU activation
        x = self.pool(x)           # Apply max pooling
        x = functional.relu(self.conv2(x))  # Apply second convolution and ReLU activation
        x = self.pool(x)           # Apply max pooling
        x = x.reshape(x.shape[0], -1)  # Flatten the tensor
        x = self.fc1(x)            # Apply fully connected layer
        return x

#--4. Create model --#
custom_model = CNN(in_channels=1, num_classes=10).to(device)
print(custom_model)

#--5. Loss function and optimizer --#
criterion = nn.CrossEntropyLoss()
# Adam optimizer with 0.001 learning rate
optimizer = optim.Adam(custom_model.parameters(), lr=0.001)

#--6. Training function --#
num_epochs = 20
for epoch in range(num_epochs):
 # Iterate over training batches
   print(f"Epoch [{epoch + 1}/{num_epochs}]")

   for batch_index, (data, targets) in enumerate(tqdm(train_loader)):
       data = data.to(device)
       targets = targets.to(device)
       scores = custom_model(data)
       loss = criterion(scores, targets)
       optimizer.zero_grad()
       loss.backward()
       optimizer.step()

#--7. Test CNN --#
acc = Accuracy(task="multiclass", num_classes=10).to(device)
custom_model.eval()

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = custom_model(images)
        _, predict_prob = torch.max(outputs, 1)
        acc(predict_prob, labels)

#--8. Compute total accuracy --#
test_accuracy = acc.compute()
print(f"Accuracy: {test_accuracy}")

#--9. Save the model --#
torch.save(custom_model.state_dict(), 'NumberDetectCNN.pth')

loaded_model = CNN(in_channels=1, num_classes=10)

loaded_model.load_state_dict(torch.load('NumberDetectCNN.pth'))
print(loaded_model)
