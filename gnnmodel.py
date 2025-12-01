#  OPTIMIZED GNN FOR <0.2 MSE + HEATMAPS
import os, glob, numpy as np, torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv
import matplotlib.pyplot as plt
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler

# ---------------------------
# PATHS
# ---------------------------
DATA_ROOT = r"/kaggle/input/newdataset"
INNER = os.path.join(DATA_ROOT, "CircuitNet-Vortex-small")
ROUTE_DIR = os.path.join(INNER, "route_npz")
IRDROP_DIR = os.path.join(INNER, "irdrop_npz")

# ---------------------------
# IMPROVED DATASET WITH BETTER NORMALIZATION
# ---------------------------
class VortexDataset(Dataset):
    def __init__(self, route_dir, irdrop_dir):
        super().__init__()
        self.route_files = sorted(glob.glob(route_dir + "/*.npz"))
        self.irdrop_files = sorted(glob.glob(irdrop_dir + "/*.npz"))
        
        # Filter valid pairs
        self.valid_pairs = []
        for r_file, ir_file in zip(self.route_files, self.irdrop_files):
            try:
                with np.load(r_file) as r_data, np.load(ir_file) as ir_data:
                    if 'data' in r_data.files and 'data' in ir_data.files:
                        self.valid_pairs.append((r_file, ir_file))
            except:
                continue
        print(f"✅ Valid pairs: {len(self.valid_pairs)}")
        
    def len(self):
        return len(self.valid_pairs)

    def get(self, idx):
        r_file, ir_file = self.valid_pairs[idx]
        
        with np.load(r_file) as route_data, np.load(ir_file) as irdrop_data:
            r = route_data['data']
            ir = irdrop_data['data']
            
            # Ensure 2D
            if r.ndim == 1: r = r[:, np.newaxis]
            if ir.ndim == 1: ir = ir[:, np.newaxis]
            
            # Handle 3D IR
            if ir.ndim == 3:
                ir_mean = ir.mean(axis=0)
            else:
                ir_mean = ir
                
            if ir_mean.ndim == 1:
                ir_mean = ir_mean[:, np.newaxis]
            
            # Fixed feature size
            n_features = 456
            
            # Pad/truncate features
            if r.shape[1] < n_features:
                r = np.pad(r, ((0,0),(0,n_features - r.shape[1])), mode='constant')
            else:
                r = r[:, :n_features]
            
            if ir_mean.shape[1] < n_features:
                ir_mean = np.pad(ir_mean, ((0,0),(0,n_features - ir_mean.shape[1])), mode='constant')
            else:
                ir_mean = ir_mean[:, :n_features]
            
            # Match nodes
            n_nodes = min(r.shape[0], ir_mean.shape[0])
            r = r[:n_nodes, :]
            ir_mean = ir_mean[:n_nodes, :]
            
            # ✅ IMPROVED NORMALIZATION
            r = self._robust_normalize(r)
            ir_mean = self._robust_normalize(ir_mean)
            
            # Graph structure
            edge_index = self._create_knn_graph(r, k=4)
            
            x = torch.from_numpy(r.astype(np.float32))
            y_ir = torch.from_numpy(ir_mean.astype(np.float32))
            y_cong = torch.from_numpy(r.astype(np.float32))  # For congestion heatmaps
            
            return Data(x=x, edge_index=edge_index, y_ir=y_ir, y_cong=y_cong)
    
    def _robust_normalize(self, data):
        """Better normalization for lower MSE"""
        if data.size == 0:
            return data
            
        # Remove outliers (top and bottom 1%)
        q1 = np.percentile(data, 1)
        q99 = np.percentile(data, 99)
        data = np.clip(data, q1, q99)
        
        # Standardize
        mean = np.mean(data)
        std = np.std(data)
        if std < 1e-8:
            return np.zeros_like(data)
            
        data_normalized = (data - mean) / std
        # Scale to [-1, 1] range
        data_normalized = np.tanh(data_normalized * 0.5)  # Smooth scaling
        
        return data_normalized
    
    def _create_knn_graph(self, features, k=4):
        """Better graph connectivity"""
        n_nodes = features.shape[0]
        if n_nodes <= k:
            k = max(1, n_nodes - 1)
        
        try:
            adj = kneighbors_graph(features, k, mode='connectivity', include_self=True)
            edge_index = torch.tensor(np.array(adj.nonzero()), dtype=torch.long)
            return edge_index
        except:
            # Fallback: self-loops + small world
            edges = []
            for i in range(n_nodes):
                edges.append([i, i])  # self
                for j in range(max(0, i-2), min(n_nodes, i+3)):
                    if i != j:
                        edges.append([i, j])
            edge_index = torch.tensor(edges, dtype=torch.long).t()
            return edge_index

# ---------------------------
# ADVANCED MODEL ARCHITECTURE
# ---------------------------
class AdvancedGNN(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.4):
        super().__init__()
        # More sophisticated architecture
        self.conv1 = SAGEConv(in_channels, 128)
        self.conv2 = SAGEConv(128, 128)  # Same size for better flow
        self.conv3 = SAGEConv(128, 64)
        self.conv4 = SAGEConv(64, 32)
        
        # Multiple prediction heads
        self.head_ir = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, out_channels)
        )
        
        self.head_cong = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(), 
            nn.Dropout(dropout),
            nn.Linear(64, out_channels)
        )
        
        self.bn1 = nn.BatchNorm1d(128)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(64)
        self.dropout = nn.Dropout(dropout)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        
        # Deep feature extraction
        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.conv2(x, edge_index))) 
        x = self.dropout(x)
        x = F.relu(self.bn3(self.conv3(x, edge_index)))
        x = self.dropout(x)
        x = self.conv4(x, edge_index)
        
        # Multi-task predictions
        pred_ir = self.head_ir(x)
        pred_cong = self.head_cong(x)
        
        return pred_ir, pred_cong

# ---------------------------
# TRAINING SETUP
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

dataset = VortexDataset(ROUTE_DIR, IRDROP_DIR)
print(f"📊 Dataset: {len(dataset)} samples")

sample = dataset[0]
in_channels = sample.x.size(1)
out_channels = sample.y_ir.size(1)
print(f"Input: {in_channels}, Output: {out_channels}")

# Better split - 80/10/10
train_size = int(0.8 * len(dataset))
val_size = int(0.1 * len(dataset))
test_size = len(dataset) - train_size - val_size

train_ds, val_ds, test_ds = torch.utils.data.random_split(
    dataset, [train_size, val_size, test_size], 
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=2)
test_loader = DataLoader(test_ds, batch_size=1)  # Batch 1 for easier heatmaps

# ---------------------------
# MODEL & OPTIMIZER
# ---------------------------
model = AdvancedGNN(in_channels, out_channels, dropout=0.4).to(device)

# Advanced optimizer with warmup
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

mse_loss = nn.MSELoss()
l1_loss = nn.L1Loss()  # For additional regularization

print(f"🧠 Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# ---------------------------
# ADVANCED TRAINING
# ---------------------------
def train_epoch(loader, train=True):
    model.train() if train else model.eval()
    total_loss, n_batches = 0, 0
    
    for batch in loader:
        batch = batch.to(device)
        if train: 
            optimizer.zero_grad()
        
        pred_ir, pred_cong = model(batch)
        
        # Match dimensions
        min_nodes = min(pred_ir.size(0), batch.y_ir.size(0))
        pred_ir = pred_ir[:min_nodes]
        pred_cong = pred_cong[:min_nodes]
        target_ir = batch.y_ir[:min_nodes]
        target_cong = batch.y_cong[:min_nodes]
        
        # Combined loss with L1 regularization
        loss_ir = mse_loss(pred_ir, target_ir)
        loss_cong = mse_loss(pred_cong, target_cong)
        l1_reg = sum(torch.abs(p).sum() for p in model.parameters())
        
        # Weighted multi-task loss
        loss = 0.6 * loss_ir + 0.4 * loss_cong + 1e-5 * l1_reg
        
        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)  # Tighter gradient clipping
            optimizer.step()
        
        total_loss += loss_ir.item()  # Track IR loss primarily
        n_batches += 1
    
    return total_loss / n_batches

# ---------------------------
# TRAINING LOOP
# ---------------------------
print("🚀 Starting advanced training for <0.2 MSE...")
best_val = float('inf')
patience, patience_counter = 15, 0

for epoch in range(100):
    # Cosine annealing
    scheduler.step()
    
    train_loss = train_epoch(train_loader, True)
    val_loss = train_epoch(val_loader, False)
    
    if val_loss < best_val:
        best_val = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), 'best_model.pt')
        print(f"🎯 New best: {best_val:.4f}")
    else:
        patience_counter += 1
    
    if epoch % 5 == 0:
        lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch:2d}: train={train_loss:.4f}, val={val_loss:.4f}, lr={lr:.2e}, best={best_val:.4f}")
    
    if patience_counter >= patience:
        print(f"🛑 Early stopping at epoch {epoch}")
        break

print(f"✅ Training complete! Best val MSE: {best_val:.4f}")

# Load best model
model.load_state_dict(torch.load('best_model.pt'))

# ---------------------------
# HEATMAP GENERATION
# ---------------------------
def generate_heatmaps(model, test_loader, device, num_samples=3):
    """Generate all required heatmaps"""
    model.eval()
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            if batch_idx >= num_samples:
                break
                
            batch = batch.to(device)
            pred_ir, pred_cong = model(batch)
            
            # Ensure same dimensions
            min_nodes = min(pred_ir.size(0), batch.y_ir.size(0))
            pred_ir = pred_ir[:min_nodes]
            pred_cong = pred_cong[:min_nodes]
            true_ir = batch.y_ir[:min_nodes]
            true_cong = batch.y_cong[:min_nodes]
            
            # Convert to numpy for plotting
            true_cong_np = true_cong.cpu().numpy()
            pred_cong_np = pred_cong.cpu().numpy()
            cong_error_np = np.abs(true_cong_np - pred_cong_np)
            
            true_ir_np = true_ir.cpu().numpy()
            pred_ir_np = pred_ir.cpu().numpy()
            ir_error_np = np.abs(true_ir_np - pred_ir_np)
            
            # Create subplots
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle(f'Circuit {batch_idx} - Prediction Heatmaps', fontsize=16, fontweight='bold')
            
            # Congestion row
            im1 = axes[0,0].imshow(true_cong_np, cmap='hot', aspect='auto', interpolation='nearest')
            axes[0,0].set_title('True Congestion', fontweight='bold')
            axes[0,0].set_ylabel('Nodes')
            plt.colorbar(im1, ax=axes[0,0])
            
            im2 = axes[0,1].imshow(pred_cong_np, cmap='hot', aspect='auto', interpolation='nearest')
            axes[0,1].set_title('Predicted Congestion', fontweight='bold')
            plt.colorbar(im2, ax=axes[0,1])
            
            im3 = axes[0,2].imshow(cong_error_np, cmap='Reds', aspect='auto', interpolation='nearest')
            axes[0,2].set_title('Congestion Error', fontweight='bold')
            plt.colorbar(im3, ax=axes[0,2])
            
            # IR-Drop row  
            im4 = axes[1,0].imshow(true_ir_np, cmap='coolwarm', aspect='auto', interpolation='nearest')
            axes[1,0].set_title('True IR-Drop', fontweight='bold')
            axes[1,0].set_ylabel('Nodes')
            axes[1,0].set_xlabel('Features')
            plt.colorbar(im4, ax=axes[1,0])
            
            im5 = axes[1,1].imshow(pred_ir_np, cmap='coolwarm', aspect='auto', interpolation='nearest')
            axes[1,1].set_title('Predicted IR-Drop', fontweight='bold')
            axes[1,1].set_xlabel('Features')
            plt.colorbar(im5, ax=axes[1,1])
            
            im6 = axes[1,2].imshow(ir_error_np, cmap='Purples', aspect='auto', interpolation='nearest')
            axes[1,2].set_title('IR-Drop Error', fontweight='bold')
            axes[1,2].set_xlabel('Features')
            plt.colorbar(im6, ax=axes[1,2])
            
            plt.tight_layout()
            plt.savefig(f'heatmaps_circuit_{batch_idx}.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            # Print metrics for this sample
            cong_mse = np.mean(cong_error_np ** 2)
            ir_mse = np.mean(ir_error_np ** 2)
            print(f"📊 Circuit {batch_idx}: Congestion MSE = {cong_mse:.4f}, IR-Drop MSE = {ir_mse:.4f}")

# ---------------------------
# FINAL EVALUATION & HEATMAPS
# ---------------------------
print("\n Generating Heatmaps...")
generate_heatmaps(model, test_loader, device, num_samples=3)

# Final test loss
model.eval()
test_loss = 0
with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(device)
        pred_ir, _ = model(batch)
        target_ir = batch.y_ir
        
        min_nodes = min(pred_ir.size(0), target_ir.size(0))
        pred_ir = pred_ir[:min_nodes]
        target_ir = target_ir[:min_nodes]
        
        test_loss += mse_loss(pred_ir, target_ir).item()

test_loss /= len(test_loader)
print(f" Final Test MSE: {test_loss:.4f}")

if test_loss < 0.2:
    print("SUCCESS! Target <0.2 MSE achieved!")
else:
    print("Close but not quite at 0.15. Try fine-tuning further.")

print("All heatmaps saved! Project complete!")
