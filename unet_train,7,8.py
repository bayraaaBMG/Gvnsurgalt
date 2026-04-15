import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision import datasets, transforms
from torch.utils.tensorboard import SummaryWriter
from torch.optim import SGD
from torch.nn import MSELoss, CrossEntropyLoss

class Unet(nn.Module):
    def __init__(self, image_size=32, in_channels=3, out_channels=3):
     super(Unet, self).__init__()
     self.image_size = image_size
     self.in_channels = in_channels
     self.out_channels = out_channels
     self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
            )
     self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
     )
     self.layer3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
     self.layer4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
     self.bottleneck = nn.Sequential(
                nn.Conv2d(512, 1024, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(1024, 1024, kernel_size=3, padding=1),
                nn.ReLU()
            )
     self.deconv_layer1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
     self.upconv_layer1 = nn.Sequential(
            nn.Conv2d(768, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU()
        )
     self.deconv_layer2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
     self.upconv_layer2 = nn.Sequential(
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU()
        )
     self.deconv_layer3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
     self.upconv_layer3 = nn.Sequential(
            nn.Conv2d(192, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU()
        )
     self.deconv_layer4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
     self.upconv_layer4 = nn.Sequential(
            nn.Conv2d(67, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
     self.final_layer = nn.Conv2d(64, out_channels, kernel_size=1, stride=1)
    def forward(self, x):
        # Encoder
        enc1 = self.layer1(x)  # (N, 64, 16, 16)
        # print("enc1 shape:", enc1.shape)
        enc2 = self.layer2(enc1)  # (N, 128, 8, 8)
        # print("enc2 shape:", enc2.shape)
        enc3 = self.layer3(enc2)  # (N, 256, 4, 4)
        # print('enc3 shape:', enc3.shape)
        enc4 = self.layer4(enc3)  # (N, 512, 2, 2)
        # print("enc4 shape:", enc4.shape)

        # Bottleneck
        bottleneck = self.bottleneck(enc4)  # (N, 1024, 2, 2)
        # print("bottleneck shape:", bottleneck.shape)

        # Decoder
        dec1 = self.deconv_layer1(bottleneck)  # (N, 512, 4, 4)
        # print("dec1 shape:", dec1.shape)
        dec1 = torch.cat((dec1, enc3), dim=1)  # Skip connection
        # print("dec1 after concat shape:", dec1.shape)
        dec1 = self.upconv_layer1(dec1)  # (N, 768, 4, 4)
        # print("dec1 after upconv shape:", dec1.shape)
        dec2 = self.deconv_layer2(dec1)  # (N, 256, 8, 8)
        # print("dec2 shape:", dec2.shape)
        dec2 = torch.cat((dec2, enc2), dim=1)  # Skip connection
        # print("dec2 after concat shape:", dec2.shape)
        dec2 = self.upconv_layer2(dec2)  # (N, 256, 8, 8)
        # print("dec2 after upconv shape:", dec2.shape)

        dec3 = self.deconv_layer3(dec2)  # (N, 128, 16, 16)
        # print("dec3 shape:", dec3.shape)
        dec3 = torch.cat((dec3, enc1), dim=1)  # Skip connection
        # print("dec3 after concat shape:", dec3.shape)
        dec3 = self.upconv_layer3(dec3)  # (N, 128, 16, 16)
        # print("dec3 after upconv shape:", dec3.shape)
        dec4 = self.deconv_layer4(dec3)  # (N, 64, 32, 32)
        # print("dec4 shape:", dec4.shape)
        dec4 = torch.cat((dec4, x), dim=1)  # Skip connection
        # print("dec4 after concat shape:", dec4.shape)
        dec4 = self.upconv_layer4(dec4)  # (N, 64, 32, 32)
        # print("dec4 after upconv shape:", dec4.shape)
        out = self.final_layer(dec4)  # (N, out_channels, 32, 32)
        return out
model = Unet()

# print(model)
dummy_input = torch.randn(32, 3, 32, 32)
output = model(dummy_input)
print(output.shape)

def train_unet(model, train_loader, criterion, optimizer, num_epochs=5):
    model.train()
    model.float()
    # summary = SummaryWriter('runs/unet_experiment_1')
    for epoch in range(num_epochs):
        running_loss = 0.0
        for i, (inputs, labels) in enumerate(train_loader):
            inputs = inputs.float()
            # labels = labels.float()
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, inputs)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if i % 100 == 99:  # Log every 100 mini-batches
                print(f'Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_loader)}], Loss: {running_loss / 100:.4f}')
                # summary.add_scalar('training loss', running_loss / 100, epoch * len(train_loader) + i)
                running_loss = 0.0
    print('Finished Training')
    # summary.close()
    return model

loss = MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms.ToTensor())
train_loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
trained_model = train_unet(model, train_loader, loss, optimizer, num_epochs=5)
# w=112, h=112