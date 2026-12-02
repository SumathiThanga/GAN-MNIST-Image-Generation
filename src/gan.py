import torch
import torch.nn as nn


LATENT_DIM = 100
IMAGE_DIM = 28 * 28


class Generator(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(LATENT_DIM, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),

            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),

            nn.Linear(1024, IMAGE_DIM),
            nn.Sigmoid()
        )

    def forward(self, z):
        return self.network(z)


class Discriminator(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(IMAGE_DIM, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(256, 1)
        )

    def forward(self, images):
        return self.network(images)


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    generator = Generator().to(device)
    discriminator = Discriminator().to(device)

    noise = torch.randn(
        128, LATENT_DIM, device=device
    )

    fake_images = generator(noise)
    predictions = discriminator(fake_images)

    print("Noise shape:", noise.shape)
    print("Generated images:", fake_images.shape)
    print("Discriminator output:", predictions.shape)

    print("\nGenerator architecture:")
    print(generator)

    print("\nDiscriminator architecture:")
    print(discriminator)