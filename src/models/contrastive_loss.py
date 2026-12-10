import torch
import torch.nn as nn


# ==========================================
# CONTRASTIVE LOSS
# ==========================================

class ContrastiveLoss(nn.Module):

    def __init__(self, margin=1.0):

        super(ContrastiveLoss, self).__init__()

        self.margin = margin

    def forward(self, distance, labels):

        distance = distance.view(-1)

        labels = labels.view(-1).float()

        # Genuine pair: minimize distance

        positive_loss = labels * torch.pow(distance, 2)

        # Forged pair: push distance beyond margin

        negative_loss = (1 - labels) * torch.pow(
            torch.clamp(
                self.margin - distance,
                min=0.0
            ),
            2
        )

        loss = positive_loss + negative_loss

        return loss.mean()


# ==========================================
# TEST CONTRASTIVE LOSS
# ==========================================

if __name__ == "__main__":

    print("\n========== CONTRASTIVE LOSS TEST ==========")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    criterion = ContrastiveLoss(margin=1.0)

    # Simulated pair distances

    distances = torch.tensor(
        [[0.2], [0.8], [1.5], [0.4]],
        requires_grad=True,
        device=device
    )

    # 1 = Genuine pair
    # 0 = Forged pair

    labels = torch.tensor(
        [1, 1, 0, 0],
        dtype=torch.float32,
        device=device
    )

    # Calculate loss

    loss = criterion(distances, labels)

    print("Device:", device)

    print("Distances:", distances.detach().flatten().tolist())

    print("Labels:", labels.tolist())

    print("Contrastive Loss:", loss.item())

    # Test backward propagation

    loss.backward()

    print(
        "Gradient calculated:",
        distances.grad is not None
    )

    print(
        "Gradient values:",
        distances.grad.flatten().tolist()
    )

    print("\nCONTRASTIVE LOSS WORKING SUCCESSFULLY!")