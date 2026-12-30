"""
Transformer-based GNN for Tox21 Toxicity Prediction
Uses TransformerConv layers instead of GIN for better feature learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool
from .TransformerConv import TransformerConv


class MultiTaskTransformerGNN(nn.Module):
    """
    Multi-task Transformer-based GNN for Tox21 toxicity prediction.
    Uses attention-based graph convolution instead of message-passing convolution.
    
    Args:
        num_node_features (int): Input node feature dimension (17 for Tox21)
        num_tasks (int): Number of prediction tasks (12 for Tox21)
        hidden_dim (int): Hidden layer dimension (default: 128)
        num_heads (int): Number of attention heads (default: 8)
        num_layers (int): Number of transformer layers (default: 3)
        dropout (float): Dropout rate (default: 0.3)
        use_rdkit (bool): Whether to use RDKit features (default: True)
        rdkit_feat_dim (int): RDKit feature dimension (default: 5)
    """
    
    def __init__(
        self,
        num_node_features: int,
        num_tasks: int = 12,
        hidden_dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 3,
        dropout: float = 0.3,
        use_rdkit: bool = True,
        rdkit_feat_dim: int = 5,
    ):
        super().__init__()
        
        self.num_layers = num_layers
        self.use_rdkit = use_rdkit and rdkit_feat_dim > 0
        self.hidden_dim = hidden_dim
        
        # ==================== INITIAL NODE EMBEDDING ====================
        self.node_embed = nn.Linear(num_node_features, hidden_dim)
        
        # ==================== TRANSFORMER LAYERS ====================
        self.transformer_layers = nn.ModuleList([
            TransformerConv(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                heads=num_heads,
                dropout=dropout,
                concat=True,
            )
            for _ in range(num_layers)
        ])
        
        # Layer normalization for stable training
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim)
            for _ in range(num_layers)
        ])
        
        # ==================== OPTIONAL RDKit FEATURES ====================
        if self.use_rdkit:
            self.rdkit_proj = nn.Linear(rdkit_feat_dim, hidden_dim)
            final_dim = hidden_dim * 2  # Concatenate GNN + RDKit
        else:
            final_dim = hidden_dim
        
        # ==================== PREDICTION HEAD ====================
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(final_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_tasks)
    
    def forward(self, batch):
        """
        Forward pass through the Transformer GNN
        
        Args:
            batch: PyG Data batch with x, edge_index, batch indices
        
        Returns:
            logits: Prediction logits [batch_size, num_tasks]
        """
        
        x = batch.x
        edge_index = batch.edge_index
        batch_idx = batch.batch
        
        # ==================== INITIAL EMBEDDING ====================
        x = self.node_embed(x)  # [num_nodes, hidden_dim]
        x = F.relu(x)
        
        # ==================== TRANSFORMER LAYERS ====================
        for i in range(self.num_layers):
            # Transformer convolution
            x_out = self.transformer_layers[i](x, edge_index)
            
            # Residual connection + layer norm
            x = self.layer_norms[i](x + x_out)
            x = F.relu(x)
        
        # ==================== GRAPH-LEVEL POOLING ====================
        # Mean pool to get graph representation
        g = global_mean_pool(x, batch_idx)  # [batch_size, hidden_dim]
        
        # ==================== OPTIONAL RDKit FEATURES ====================
        if self.use_rdkit and hasattr(batch, "rdkit_feats"):
            rd_node = self.rdkit_proj(batch.rdkit_feats)
            rd_pooled = global_mean_pool(rd_node, batch.batch)
            g = torch.cat([g, rd_pooled], dim=1)  # [batch_size, 2*hidden_dim]
        
        # ==================== PREDICTION HEAD ====================
        g = self.dropout(g)
        g = self.fc1(g)
        g = F.relu(g)
        g = self.dropout(g)
        logits = self.fc2(g)  # [batch_size, num_tasks]
        
        return logits
    
    def training_step(self, batch):
        """Compute training loss"""
        logits = self.forward(batch)
        y = batch.y.view(logits.size(0), -1).float()
        
        # Mask out NaN labels
        mask = ~torch.isnan(y)
        if mask.sum() == 0:
            return torch.tensor(0.0, requires_grad=True)
        
        y_clean = torch.nan_to_num(y, nan=0.0)
        loss = F.binary_cross_entropy_with_logits(logits, y_clean, reduction="none")
        
        return loss[mask].mean()
    
    def validation_step(self, batch):
        """Compute validation loss"""
        logits = self.forward(batch)
        y = batch.y.view(logits.size(0), -1).float()
        
        # Mask out NaN labels
        mask = ~torch.isnan(y)
        if mask.sum() == 0:
            return 0.0
        
        y_clean = torch.nan_to_num(y, nan=0.0)
        loss = F.binary_cross_entropy_with_logits(logits, y_clean, reduction="none")
        
        return loss[mask].mean()
    
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"hidden_dim={self.hidden_dim}, "
            f"num_layers={self.num_layers}, "
            f"use_rdkit={self.use_rdkit})"
        )
