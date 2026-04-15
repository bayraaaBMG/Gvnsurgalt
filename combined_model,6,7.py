# Required imports
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import transforms
import matplotlib.pyplot as plt
import numpy as np
import os
from torch.utils.data import DataLoader, TensorDataset
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2

# Settings
latent_dims = 20  # Increased to reduce loss
batch_size = 64   # Reduced for stability on CPU
num_epochs = 100
learning_rate = 1e-3
variational_beta = 1.0
capacity = 64
use_gpu = torch.cuda.is_available()
device = torch.device('cuda' if use_gpu else 'cpu')
print(f'Using device: {device}')

# VAE Classes
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.nn1 = nn.Linear(33*3, 256)  # Increased capacity
        self.nn2 = nn.Linear(256, 128)
        self.nn3 = nn.Linear(128, 64)
        self.fc_mu = nn.Linear(64, latent_dims)
        self.fc_logvar = nn.Linear(64, latent_dims)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.nn1(x))
        x = F.dropout(x, 0.3, self.training)
        x = F.relu(self.nn2(x))
        x = F.relu(self.nn3(x))
        x_mu = self.fc_mu(x)
        x_logvar = self.fc_logvar(x)
        return x_mu, x_logvar

class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.fc = nn.Linear(latent_dims, 64)
        self.nn3 = nn.Linear(64, 128)
        self.nn2 = nn.Linear(128, 256)
        self.nn1 = nn.Linear(256, 33*3)

    def forward(self, x):
        x = F.relu(self.fc(x))
        x = F.relu(self.nn3(x))
        x = F.relu(self.nn2(x))
        x = self.nn1(x)
        x = x.view(x.size(0), 33, 3)
        return torch.tanh(x)  # [-1,1]

class VariationalAutoencoder(nn.Module):
    def __init__(self):
        super(VariationalAutoencoder, self).__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self, x):
        latent_mu, latent_logvar = self.encoder(x)
        latent = self.latent_sample(latent_mu, latent_logvar)
        x_recon = self.decoder(latent)
        return x_recon, latent_mu, latent_logvar

    def latent_sample(self, mu, logvar):
        if self.training:
            std = logvar.mul(0.5).exp_()
            eps = torch.randn_like(std)
            return eps.mul(std).add_(mu)
        else:
            return mu

def vae_loss(recon_x, x, mu, logvar):
    # Weight lower body (23-32) higher
    lower_weight = 2.0
    recon_loss_upper = F.mse_loss(recon_x[:, :23, :], x[:, :23, :], reduction='sum')
    recon_loss_lower = F.mse_loss(recon_x[:, 23:, :], x[:, 23:, :], reduction='sum')
    recon_loss = recon_loss_upper + lower_weight * recon_loss_lower
    kldivergence = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + variational_beta * kldivergence

# Custom Dataset
class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, data_path, show=False):
        self.data_path = data_path
        self.list_dir = os.path.join(self.data_path, 'train2017')
        self.list_files = [f for f in os.listdir(self.list_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        self.base_options = python.BaseOptions(model_asset_path='pose_landmarker.task')
        self.options = vision.PoseLandmarkerOptions(
            base_options=self.base_options,
            output_segmentation_masks=False,
            running_mode=vision.RunningMode.IMAGE,
            min_pose_detection_confidence=0.5
        )
        self.detector = vision.PoseLandmarker.create_from_options(self.options)
        self.show = show
        self.transform = transforms.ToTensor()  # For consistent image processing

    def __len__(self):
        return len(self.list_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.list_dir, self.list_files[idx])
        try:
            image = mp.Image.create_from_file(img_path)
            detection_result = self.detector.detect(image)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            return self._fallback()

        if detection_result.pose_landmarks:
            landmarks = detection_result.pose_landmarks[0]
            x_coords = np.array([lm.x for lm in landmarks])
            y_coords = np.array([lm.y for lm in landmarks])
            z_coords = np.array([lm.z for lm in landmarks])
            # Normalize z to [-1,1] (assuming z range ~[-1,1] from MediaPipe)
            z_coords = np.clip(z_coords / np.max(np.abs(z_coords) + 1e-6), -1, 1)
            full_pose = np.stack([x_coords, y_coords, z_coords], axis=1)
            partial_pose = full_pose.copy()
            partial_pose[23:, :] = 0.0

            # Load image with cv2 to ensure RGB
            img_array = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if img_array is None:
                return self._fallback()
            img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)  # Ensure RGB
            h_img, w_img = img_array.shape[:2]

            # Bbox from upper body landmarks
            upper_x = x_coords[:23]
            upper_y = y_coords[:23]
            min_x = max(0, np.min(upper_x) * w_img - 0.1 * w_img)
            max_x = min(w_img, np.max(upper_x) * w_img + 0.1 * w_img)
            min_y = max(0, np.min(upper_y) * h_img - 0.1 * h_img)
            max_y = min(h_img, np.max(upper_y) * h_img + 0.1 * h_img)

            # Ensure valid crop
            if max_x <= min_x or max_y <= min_y:
                return self._fallback()

            # Crop and resize
            cropped = img_array[int(min_y):int(max_y), int(min_x):int(max_x)]
            cropped = cv2.resize(cropped, (56, 112))  # w=56, h=112

            # Estimate hip line
            max_upper_y_norm = np.max(upper_y)
            estimated_hip_y_norm = min(1.0, max_upper_y_norm + 0.15)
            crop_h_norm = (max_y - min_y) / h_img
            hip_y_crop = ((estimated_hip_y_norm * h_img - min_y) / (max_y - min_y)) * 112
            hip_y_crop = min(112, max(0, int(hip_y_crop)))

            # Partial image
            partial_cropped = cropped.copy().astype(np.float32)
            partial_cropped[hip_y_crop:, :] = 0
            partial_image = torch.from_numpy(partial_cropped).permute(2, 0, 1) / 255.0
            full_image = torch.from_numpy(cropped).permute(2, 0, 1).float() / 255.0

            if self.show:
                plt.figure(figsize=(5, 10))
                plt.imshow(cv2.cvtColor(partial_cropped.astype(np.uint8), cv2.COLOR_RGB2BGR))
                plt.title('Partial Cropped Image')
                plt.axis('off')
                plt.show()

            return (torch.tensor(partial_pose).float(),
                    torch.tensor(full_pose).float(),
                    partial_image,
                    full_image)
        else:
            return self._fallback()

    def _fallback(self):
        partial_pose = np.zeros((33, 3))
        full_pose = np.random.rand(33, 3)
        partial_pose[23:] = 0.0
        partial_image = torch.zeros(3, 112, 56)
        full_image = torch.zeros(3, 112, 56)
        return (torch.tensor(partial_pose).float(),
                torch.tensor(full_pose).float(),
                partial_image,
                full_image)

# Initialize dataset
data_path = '/Users/jargalsaikhanorgil/Downloads/pixelcnn-pytorch/tiny_coco_dataset/tiny_coco'
dataset = CustomDataset(data_path, show=False)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)  # num_workers=0 for macOS compatibility

# VAE Training
vae = VariationalAutoencoder().to(device)
num_params = sum(p.numel() for p in vae.parameters() if p.requires_grad)
print(f'VAE Number of parameters: {num_params}')

optimizer_vae = optim.Adam(vae.parameters(), lr=learning_rate, weight_decay=1e-5)
scheduler = optim.lr_scheduler.StepLR(optimizer_vae, step_size=30, gamma=0.1)
vae.train()
train_loss_avg = []
print('Training VAE...')
for epoch in range(num_epochs):
    train_loss_avg.append(0)
    num_batches = 0
    for partial_pose_batch, full_pose_batch, _, _ in dataloader:
        partial_pose_batch = partial_pose_batch.to(device)
        full_pose_batch = full_pose_batch.to(device)
        recon_pose, latent_mu, latent_logvar = vae(partial_pose_batch)
        loss = vae_loss(recon_pose, full_pose_batch, latent_mu, latent_logvar)
        optimizer_vae.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), max_norm=1.0)  # Prevent exploding gradients
        optimizer_vae.step()
        train_loss_avg[-1] += loss.item()
        num_batches += 1
    scheduler.step()
    train_loss_avg[-1] /= num_batches
    print(f'Epoch [{epoch+1}/{num_epochs}] average loss: {train_loss_avg[-1]:.4f}')

# Collect full images for PixelCNN
full_images_list = []
for i in range(len(dataset)):
    try:
        _, _, _, full_img = dataset[i]
        full_images_list.append(full_img)
    except:
        continue
train_images = torch.stack(full_images_list)

# PixelCNN Classes (unchanged except padding fix)
class MaskedConv2d(nn.Conv2d):
    def __init__(self, mask_type, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False):
        super(MaskedConv2d, self).__init__(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        kH, kW = kernel_size, kernel_size
        self.register_buffer('mask', torch.ones(out_channels, in_channels, kH, kW))
        self.mask[:, :, kH // 2, kW // 2 + (mask_type == 'B'):] = 0.0
        self.mask[:, :, kH // 2 + 1:, :] = 0.0

    def forward(self, x):
        self.weight.data *= self.mask
        return super(MaskedConv2d, self).forward(x)

class AutoregressiveMaskedConv2d(nn.Conv2d):
    def __init__(self, mask_type, in_channels, out_channels, kernel_size, data_channels=3, padding=0, bias=False):
        super(AutoregressiveMaskedConv2d, self).__init__(in_channels, out_channels, kernel_size, padding=padding, bias=bias)
        mask = np.zeros((out_channels, in_channels, kernel_size, kernel_size), dtype=np.float32)
        kH, kW = kernel_size, kernel_size
        mask[:, :, :kH//2, :] = 1.0
        mask[:, :, kH//2, :kW//2] = 1.0
        mask[:, :, kH//2, kW//2] = (mask_type != 'A')
        for out_c in range(data_channels):
            for in_c in range(out_c):
                mask[out_channels//data_channels * out_c : (out_channels//data_channels) * (out_c + 1),
                     in_channels//data_channels * in_c : (in_channels//data_channels) * (in_c + 1),
                     kH//2, kW//2] = 0.0
        self.register_buffer('mask', torch.from_numpy(mask))

    def forward(self, x):
        self.weight.data *= self.mask
        return super(AutoregressiveMaskedConv2d, self).forward(x)

class AutoregressiveResidualMaskedConv2d(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            AutoregressiveMaskedConv2d('B', in_dim, in_dim//2, kernel_size=1, padding=0),
            nn.ReLU(),
            AutoregressiveMaskedConv2d('B', in_dim//2, in_dim//2, kernel_size=7, padding=3),
            nn.ReLU(),
            AutoregressiveMaskedConv2d('B', in_dim//2, in_dim, kernel_size=1, padding=0)
        )

    def forward(self, x):
        return self.net(x) + x

class AutoregressiveColorPixelRCNN(nn.Module):
    def __init__(self, in_channels, out_channels, conv_filters):
        super().__init__()
        self.net = nn.Sequential(
            MaskedConv2d('A', in_channels, conv_filters, kernel_size=7, padding=3),
            nn.BatchNorm2d(conv_filters),
            nn.ReLU(),
            AutoregressiveResidualMaskedConv2d(conv_filters),
            nn.BatchNorm2d(conv_filters), nn.ReLU(),
            AutoregressiveResidualMaskedConv2d(conv_filters),
            nn.BatchNorm2d(conv_filters), nn.ReLU(),
            AutoregressiveResidualMaskedConv2d(conv_filters),
            nn.BatchNorm2d(conv_filters), nn.ReLU(),
            AutoregressiveResidualMaskedConv2d(conv_filters),
            nn.BatchNorm2d(conv_filters), nn.ReLU(),
            AutoregressiveMaskedConv2d('B', conv_filters, out_channels, kernel_size=1, padding=0)
        )

    def forward(self, x):
        return self.net(x)

# PixelCNN utilities
def normalize(x):
    return (x - 0.5) / 0.5  # [0,1] -> [-1,1]

def get_proba(output, output_bits=4, C=3):
    return F.softmax(output.reshape(output.shape[0], output_bits, C, *output.shape[2:]), dim=1)

def cross_entropy_loss(batch, output, output_bits=4, C=3):
    per_bit_output = output.reshape(batch.shape[0], output_bits, C, *batch.shape[2:])
    return nn.CrossEntropyLoss()(per_bit_output, (batch * 255 / 64).long().clamp(0, 3))

def get_test_loss(dataset, model):
    test_loss = []
    model.eval()
    with torch.no_grad():
        for batch in torch.split(dataset, batch_size):
            batch = batch.to(device)
            out = model(normalize(batch))
            loss = cross_entropy_loss(batch, out)
            test_loss.append(loss.item())
    model.train()
    return np.mean(test_loss)

def main(train_data, test_data=None, image_shape=(112, 56, 3)):
    H, W, C = image_shape
    output_bits = 4
    def quantize(data):
        data = (data * 255).clamp(0, 255)
        data = torch.floor(data / 64).clamp(0, 3)
        return data

    if train_data is not None:
        train_data = quantize(train_data)
        if test_data is None:
            split_idx = int(0.8 * len(train_data))
            train_data, test_data = train_data[:split_idx], train_data[split_idx:]
        else:
            test_data = quantize(test_data)

    train_data = train_data.to(device)
    test_data = test_data.to(device) if test_data is not None else train_data[:1000]

    epochs = 10
    lr = 1e-3
    no_channels = C
    out_channels = C * output_bits
    conv_filters = 64
    pixelrcnn = AutoregressiveColorPixelRCNN(no_channels, out_channels, conv_filters).to(device)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    optimizer = optim.Adam(pixelrcnn.parameters(), lr=lr)
    train_losses = []
    test_losses = [get_test_loss(test_data, pixelrcnn)]
    for epoch in range(epochs):
        for batch in train_loader:
            optimizer.zero_grad()
            output = pixelrcnn(normalize(batch))
            loss = cross_entropy_loss(batch, output)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        test_loss = get_test_loss(test_data, pixelrcnn)
        test_losses.append(test_loss)
        print(f'Epoch {epoch+1}/{epochs}, Test Loss: {test_loss:.4f}')

    pixelrcnn.eval()
    samples = torch.zeros((100, C, H, W), device=device)
    with torch.no_grad():
        for i in range(H):
            for j in range(W):
                for c in range(C):
                    out = pixelrcnn(normalize(samples))
                    proba = get_proba(out)
                    samples[:, c, i, j] = torch.multinomial(proba[:, :, c, i, j], 1).squeeze().float()

    samples = np.transpose(samples.cpu().numpy(), [0, 2, 3, 1])
    return np.array(train_losses), np.array(test_losses), samples, pixelrcnn

# Train PixelCNN
print('Training PixelCNN...')
train_losses_pc, test_losses_pc, samples, pixelrcnn = main(train_images)

# Visualization
print(f"VAE Train losses shape: {np.array(train_loss_avg).shape}")
print(f"PixelCNN Train losses shape: {train_losses_pc.shape}")

fig, axs = plt.subplots(10, 10, figsize=(10, 10))
for i, ax in enumerate(axs.flat):
    if i < len(samples):
        sample_img = samples[i].astype(np.uint8) * 64
        ax.imshow(sample_img)
        ax.axis('off')
plt.savefig('generated_crops.png')
plt.show()

# Connection Experiment
def connect_experiment(partial_pose_batch, partial_img_batch, full_pose_batch, vae, pixelrcnn, detector):
    vae.eval()
    pixelrcnn.eval()
    with torch.no_grad():
        # VAE reconstruction
        partial_pose_batch = partial_pose_batch.to(device)
        recon_pose_vae, _, _ = vae(partial_pose_batch)

        # Generate full image
        H, W, C = partial_img_batch.shape[1:]
        generated_imgs = partial_img_batch.clone().to(device)
        hip_y_crop = 60  # Adjust per image if possible
        # Set upper part (quantized)
        generated_imgs[:, :, :hip_y_crop, :] = quantize(partial_img_batch[:, :, :hip_y_crop, :])
        # Sample lower part
        for b in range(generated_imgs.shape[0]):
            gen_img = generated_imgs[b:b+1]
            for i in range(hip_y_crop, H):
                for j in range(W):
                    for c in range(C):
                        out = pixelrcnn(normalize(gen_img))
                        proba = get_proba(out)
                        gen_img[0, c, i, j] = torch.multinomial(proba[0, :, c, i, j], 1).float()
            generated_imgs[b] = gen_img[0]

        # Extract poses from generated images
        extracted_poses = []
        for b in range(generated_imgs.shape[0]):
            gen_np = (generated_imgs[b].permute(1, 2, 0).cpu().numpy() * 64).astype(np.uint8)
            gen_mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=gen_np)
            det_result = detector.detect(gen_mp_image)
            if det_result.pose_landmarks:
                lms = det_result.pose_landmarks[0]
                x_e = np.array([lm.x for lm in lms])
                y_e = np.array([lm.y for lm in lms])
                z_e = np.array([lm.z for lm in lms])
                z_e = np.clip(z_e / np.max(np.abs(z_e) + 1e-6), -1, 1)
                extracted_pose = np.stack([x_e, y_e, z_e], axis=1)
                extracted_poses.append(extracted_pose)
            else:
                extracted_poses.append(np.zeros((33, 3)))
        extracted_poses = torch.tensor(np.array(extracted_poses)).float().to(device)

        # MSE for lower body (23-32)
        lower_mse_vae = F.mse_loss(recon_pose_vae[:, 23:, :], full_pose_batch[:, 23:, :], reduction='mean')
        lower_mse_extracted = F.mse_loss(extracted_poses[:, 23:, :], full_pose_batch[:, 23:, :], reduction='mean')

        # Combine VAE and extracted poses (weighted average)
        w_vae = 0.3
        combined_pose = w_vae * recon_pose_vae + (1 - w_vae) * extracted_poses
        combined_mse = F.mse_loss(combined_pose[:, 23:, :], full_pose_batch[:, 23:, :], reduction='mean')

        return recon_pose_vae, extracted_poses, combined_pose, lower_mse_vae, lower_mse_extracted, combined_mse

# Run connection experiment
partial_pose_ex, full_pose_ex, partial_img_ex, full_img_ex = next(iter(dataloader))
recon_vae, extracted, combined, mse_vae, mse_ext, mse_comb = connect_experiment(
    partial_pose_ex, partial_img_ex, full_pose_ex, vae, pixelrcnn, dataset.detector
)
print(f'VAE lower body MSE: {mse_vae.item():.4f}')
print(f'Extracted from generated image MSE: {mse_ext.item():.4f}')
print(f'Combined MSE: {mse_comb.item():.4f}')

# Save models
torch.save(vae.state_dict(), 'vae_pose.pth')
torch.save(pixelrcnn.state_dict(), 'pixelcnn_crop.pth')
print('Models saved.')