import torch


print("PyTorch version:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())
print("MPS built:", torch.backends.mps.is_built())

if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using:", device)
else:
    device = torch.device("cpu")
    print("Using:", device)