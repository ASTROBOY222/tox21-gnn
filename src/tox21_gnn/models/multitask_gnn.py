import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool

class MultiTaskTox21GNN(nn.Module):
    """
    Multi-task GNN for Tox21 toxicity prediction.
    Supports optional RDKit global features.
    """
    def __init__(self, num_node_features, num_tasks,
                 hidden_dim=128, dropout=0.3,
                 use_rdkit=True, rdkit_feat_dim=5):
        super().__init__()

        self.use_rdkit = use_rdkit and rdkit_feat_dim > 0

        # ------------------------ GNN LAYER 1 ------------------------
        mlp1 = nn.Sequential(
            nn.Linear(num_node_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.gnn1 = GINConv(mlp1)

        # ------------------------ GNN LAYER 2 ------------------------
        mlp2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.gnn2 = GINConv(mlp2)

        # ----------------- OPTIONAL RDKit FEATURE PROJECTION -----------------
        if self.use_rdkit:
            self.rdkit_proj = nn.Linear(rdkit_feat_dim, hidden_dim)   # (5 → 128)
            final_dim = hidden_dim * 2  # 128 (GNN) + 128 (RDKit) = 256
        else:
            final_dim = hidden_dim

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(final_dim, num_tasks)  # final prediction

    # ---------------------------------------------------
    # FORWARD PASS (GNN + optional RDKit pooling)
    # ---------------------------------------------------
    def forward(self, batch):
        x, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch

        # ----- GNN PATH -----
        x = self.gnn1(x, edge_index)
        x = F.relu(x)
        x = self.gnn2(x, edge_index)
        x = F.relu(x)

        g = global_mean_pool(x, batch_idx)  # (batch, 128)

        # ----- RDKit FEATURES (MUST BE POOLED PER GRAPH) -----
        if self.use_rdkit and hasattr(batch, "rdkit_feats"):
            rd_node = self.rdkit_proj(batch.rdkit_feats)          # (all_nodes, 128)
            rd_pooled = global_mean_pool(rd_node, batch.batch)   # (batch, 128)
            g = torch.cat([g, rd_pooled], dim=1)                 # (batch, 256)

        g = self.dropout(g)
        return self.fc(g)

    # ---------------------------------------------------
    # TRAINING STEP
    # ---------------------------------------------------
    def training_step(self, batch):
        logits = self.forward(batch)
        y = batch.y.view(logits.size(0), -1).float()  # [B, 12]

        mask = ~torch.isnan(y)
        if mask.sum() == 0:
            return torch.tensor(0.0, requires_grad=True)

        y_clean = torch.nan_to_num(y, nan=0.0)
        loss = F.binary_cross_entropy_with_logits(logits, y_clean, reduction="none")
        return loss[mask].mean()

    # ---------------------------------------------------
    # VALIDATION STEP
    # ---------------------------------------------------
    def validation_step(self, batch):
        logits = self.forward(batch)
        y = batch.y.view(logits.size(0), -1).float()

        mask = ~torch.isnan(y)
        if mask.sum() == 0:
            return 0.0

        y_clean = torch.nan_to_num(y, nan=0.0)
        loss = F.binary_cross_entropy_with_logits(logits, y_clean, reduction="none")
        return loss[mask].mean()
