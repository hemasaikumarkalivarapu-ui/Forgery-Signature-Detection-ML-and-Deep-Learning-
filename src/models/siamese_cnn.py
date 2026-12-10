import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# CONFIGURATION
# ==========================================

IMAGE_SIZE = 224
EMBEDDING_SIZE = 256


# ==========================================
# CNN FEATURE EXTRACTOR
# ==========================================

class SignatureCNN(nn.Module):

    def __init__(self):

        super(SignatureCNN, self).__init__()

        # Block 1

        self.block1 = nn.Sequential(

            nn.Conv2d(1, 32, kernel_size=3, padding=1),

            nn.BatchNorm2d(32),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(2)

        )

        # Block 2

        self.block2 = nn.Sequential(

            nn.Conv2d(32, 64, kernel_size=3, padding=1),

            nn.BatchNorm2d(64),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(2)

        )

        # Block 3

        self.block3 = nn.Sequential(

            nn.Conv2d(64, 128, kernel_size=3, padding=1),

            nn.BatchNorm2d(128),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(2)

        )

        # Block 4

        self.block4 = nn.Sequential(

            nn.Conv2d(128, 256, kernel_size=3, padding=1),

            nn.BatchNorm2d(256),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(2)

        )

        # Adaptive Pooling

        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        # Fully Connected Layers

        self.fc = nn.Sequential(

            nn.Linear(256 * 4 * 4, 512),

            nn.ReLU(inplace=True),

            nn.Dropout(0.3),

            nn.Linear(512, EMBEDDING_SIZE)

        )


    def forward(self, x):

        x = self.block1(x)

        x = self.block2(x)

        x = self.block3(x)

        x = self.block4(x)

        x = self.adaptive_pool(x)

        x = torch.flatten(x, start_dim=1)

        x = self.fc(x)

        # Normalize feature embeddings

        x = F.normalize(x, p=2, dim=1)

        return x


# ==========================================
# SIAMESE NEURAL NETWORK
# ==========================================

class SiameseNetwork(nn.Module):

    def __init__(self):

        super(SiameseNetwork, self).__init__()

        # Shared CNN architecture

        self.cnn = SignatureCNN()


    def forward(self, image1, image2):

        # Extract features from both signatures

        embedding1 = self.cnn(image1)

        embedding2 = self.cnn(image2)

        # Calculate Euclidean distance

        distance = F.pairwise_distance(
            embedding1,
            embedding2,
            keepdim=True
        )

        return embedding1, embedding2, distance


# ==========================================
# MODEL TESTING
# ==========================================

if __name__ == "__main__":

    print("\n========== SIAMESE CNN TEST ==========")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    model = SiameseNetwork().to(device)

    # Random test signatures

    image1 = torch.randn(
        2, 1, IMAGE_SIZE, IMAGE_SIZE
    ).to(device)

    image2 = torch.randn(
        2, 1, IMAGE_SIZE, IMAGE_SIZE
    ).to(device)

    # Forward pass

    model.eval()

    with torch.no_grad():

        emb1, emb2, distance = model(
            image1,
            image2
        )

    # Display results

    print("\nMODEL VERIFICATION")

    print("Input shape:", image1.shape)

    print("Embedding 1:", emb1.shape)

    print("Embedding 2:", emb2.shape)

    print("Distance:", distance.shape)

    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )

    print("\nSIAMESE CNN CREATED SUCCESSFULLY!")