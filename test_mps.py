import torch

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Using device:", device)

x = torch.randn(2000, 2000, device=device)
y = torch.randn(2000, 2000, device=device)

z = x @ y

print(z.shape)
print(z.device)