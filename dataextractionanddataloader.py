import os
import numpy as np
import torch
from torch_geometric.data import Dataset, Data

# ---------------------------
# Paths
# ---------------------------
base_dir = r"C:\Users\chlak\Downloads\CircuitNet-Vortex-small"
route_dir = os.path.join(base_dir, "route_npz")
irdrop_dir = os.path.join(base_dir, "irdrop_npz")
raw_dir = os.path.join(base_dir, "Vortex-small")  # your raw folder

# ---------------------------
# List files
# ---------------------------
route_files = sorted([f for f in os.listdir(route_dir) if f.endswith(".npz")])
irdrop_files = sorted([f for f in os.listdir(irdrop_dir) if f.endswith(".npz")])
raw_files = sorted([f for f in os.listdir(raw_dir) if f.endswith(".npz")])

assert len(route_files) == len(irdrop_files) == len(raw_files), "File counts mismatch!"
matching = all(r == i == x for r, i, x in zip(route_files, irdrop_files, raw_files))
assert matching, "Filenames do not match across folders!"

print(f"✅ Found {len(route_files)} files in each folder, filenames match.")

# ---------------------------
# PyG Dataset
# ---------------------------
class VortexDataset(Dataset):
    def __init__(self, root):
        super().__init__(root)
        self.route_files = route_files
        self.irdrop_files = irdrop_files
        self.raw_files = raw_files

    def len(self):
        return len(self.route_files)

    def get(self, idx):
        route_data = np.load(os.path.join(route_dir, self.route_files[idx]), allow_pickle=True)
        irdrop_data = np.load(os.path.join(irdrop_dir, self.irdrop_files[idx]), allow_pickle=True)
        raw_data = np.load(os.path.join(raw_dir, self.raw_files[idx]), allow_pickle=True)

        x = np.concatenate([route_data['data'], raw_data['data']], axis=1)
        y_congestion = route_data['data']
        y_irdrop = irdrop_data['data']

        return Data(
            x=torch.tensor(x, dtype=torch.float),
            y_congestion=torch.tensor(y_congestion, dtype=torch.float),
            y_irdrop=torch.tensor(y_irdrop, dtype=torch.float)
        )

# ---------------------------
# Load dataset and check one sample
# ---------------------------
dataset = VortexDataset(base_dir)
print(f"Dataset length: {len(dataset)}")

sample = dataset[0]
print(f"x shape: {sample.x.shape}")
print(f"y_congestion shape: {sample.y_congestion.shape}")
print(f"y_irdrop shape: {sample.y_irdrop.shape}")




# ---------------------------
# Create DataLoader and check batch
# ---------------------------
from torch_geometric.loader import DataLoader

loader = DataLoader(dataset, batch_size=4, shuffle=True)

for batch in loader:
    print("Batch x shape:", batch.x.shape)
    print("Batch y_congestion shape:", batch.y_congestion.shape)
    print("Batch y_irdrop shape:", batch.y_irdrop.shape)
    break

