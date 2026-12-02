
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torchvision.utils import save_image
from tqdm import tqdm

from dataset import train_loader
from gan import Generator, Discriminator, LATENT_DIM


# ==========================================
# Training configuration
# ==========================================

EPOCHS = 30

G_LEARNING_RATE = 0.0002
D_LEARNING_RATE = 0.00005

OUTPUT_DIR = "outputs/gan_v2"
MODEL_DIR = "models/gan_v2"

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

torch.manual_seed(42)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ==========================================
# Initialize models
# ==========================================

generator = Generator().to(device)
discriminator = Discriminator().to(device)

generator.train()
discriminator.train()


# ==========================================
# Loss function
# ==========================================

criterion = nn.BCEWithLogitsLoss()


# ==========================================
# Optimizers
# ==========================================

optimizer_G = optim.Adam(
    generator.parameters(),
    lr=G_LEARNING_RATE,
    betas=(0.5, 0.999)
)

optimizer_D = optim.Adam(
    discriminator.parameters(),
    lr=D_LEARNING_RATE,
    betas=(0.5, 0.999)
)


# ==========================================
# Fixed noise for visualization
# ==========================================

fixed_noise = torch.randn(
    64, LATENT_DIM, device=device
)


# ==========================================
# Loss history
# ==========================================

g_loss_history = []
d_loss_history = []


print("=" * 50)
print("GAN Training - Version 2")
print("=" * 50)

print("Training device:", device)
print("Epochs:", EPOCHS)
print("Generator learning rate:", G_LEARNING_RATE)
print("Discriminator learning rate:", D_LEARNING_RATE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

start_time = time.time()


# ==========================================
# Training loop
# ==========================================

for epoch in range(EPOCHS):

    total_d_loss = 0.0
    total_g_loss = 0.0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for real_images, _ in progress:

        # Flatten MNIST images
        real_images = real_images.view(-1, 784).to(device)

        batch_size = real_images.size(0)

        # BatchNorm requires more than one sample
        # during training
        if batch_size < 2:
            continue

        # One-sided label smoothing
        real_labels = torch.full(
            (batch_size, 1),
            0.9,
            device=device
        )

        fake_labels = torch.zeros(
            batch_size, 1,
            device=device
        )

        generator_labels = torch.ones(
            batch_size, 1,
            device=device
        )

        # ==========================================
        # Phase 1: Train Discriminator
        # ==========================================

        optimizer_D.zero_grad()

        # Real image predictions
        real_predictions = discriminator(real_images)

        real_loss = criterion(
            real_predictions,
            real_labels
        )

        # Generate random noise
        noise = torch.randn(
            batch_size,
            LATENT_DIM,
            device=device
        )

        # Generate fake images
        fake_images = generator(noise)

        # Detach Generator computational graph
        fake_predictions = discriminator(
            fake_images.detach()
        )

        fake_loss = criterion(
            fake_predictions,
            fake_labels
        )

        # Combined Discriminator loss
        d_loss = (real_loss + fake_loss) / 2

        # Backpropagation
        d_loss.backward()

        # Update Discriminator weights
        optimizer_D.step()


        # ==========================================
        # Phase 2: Train Generator
        # ==========================================

        optimizer_G.zero_grad()

        # Freeze Discriminator parameters
        discriminator.requires_grad_(False)

        # Pass generated images to Discriminator
        predictions = discriminator(fake_images)

        # Generator wants predictions to be real
        g_loss = criterion(
            predictions,
            generator_labels
        )

        # Backpropagate through Discriminator
        # into Generator
        g_loss.backward()

        # Update Generator weights
        optimizer_G.step()

        # Unfreeze Discriminator
        discriminator.requires_grad_(True)


        # ==========================================
        # Track losses
        # ==========================================

        total_d_loss += d_loss.item()
        total_g_loss += g_loss.item()

        progress.set_postfix(
            D_loss=f"{d_loss.item():.4f}",
            G_loss=f"{g_loss.item():.4f}"
        )


    # ==========================================
    # Calculate average epoch losses
    # ==========================================

    avg_d_loss = total_d_loss / len(train_loader)
    avg_g_loss = total_g_loss / len(train_loader)

    d_loss_history.append(avg_d_loss)
    g_loss_history.append(avg_g_loss)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"D Loss: {avg_d_loss:.4f} "
        f"G Loss: {avg_g_loss:.4f}"
    )


    # ==========================================
    # Generate sample images
    # ==========================================

    # Use BatchNorm running statistics
    generator.eval()

    with torch.no_grad():

        generated = generator(fixed_noise)

        generated = generated.view(
            -1, 1, 28, 28
        )

        save_image(
            generated,
            os.path.join(
                OUTPUT_DIR,
                f"epoch_{epoch + 1:02d}.png"
            ),
            nrow=8
        )

    # Switch back to training mode
    generator.train()


# ==========================================
# Save trained models
# ==========================================

torch.save(
    generator.state_dict(),
    os.path.join(MODEL_DIR, "generator.pth")
)

torch.save(
    discriminator.state_dict(),
    os.path.join(MODEL_DIR, "discriminator.pth")
)


# ==========================================
# Save loss history
# ==========================================

torch.save(
    {
        "generator_loss": g_loss_history,
        "discriminator_loss": d_loss_history
    },
    os.path.join(MODEL_DIR, "loss_history.pth")
)


# ==========================================
# Plot training losses
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, EPOCHS + 1),
    g_loss_history,
    label="Generator Loss"
)

plt.plot(
    range(1, EPOCHS + 1),
    d_loss_history,
    label="Discriminator Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GAN V2 Training Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "training_loss.png"),
    dpi=150
)

plt.close()


# ==========================================
# Training summary
# ==========================================

elapsed_time = time.time() - start_time

print("\n" + "=" * 50)
print("GAN training completed successfully")
print("=" * 50)

print(f"Training time: {elapsed_time / 60:.2f} minutes")
print(f"Final Generator Loss: {g_loss_history[-1]:.4f}")
print(f"Final Discriminator Loss: {d_loss_history[-1]:.4f}")

print("Model weights saved in:", MODEL_DIR)
print("Generated images saved in:", OUTPUT_DIR)
