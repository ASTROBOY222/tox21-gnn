import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv

class GNNEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, heads=1, dropout=0.2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.dropout = dropout

        # --- Layer 1 ---
        # Maps input features to hidden dimension
        self.convs.append(GATConv(input_dim, hidden_dim, heads=heads))

        # --- Subsequent Layers ---
        # Input size is (hidden_dim * heads) because GAT concatenates heads by default
        for _ in range(num_layers - 1):
            self.convs.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads))

    def forward(self, x, edge_index):
        # Pass through all graph convolution layers
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)

            # Apply activation and dropout to all but the last layer
            if i < len(self.convs) - 1:
                x = F.elu(x) # ELU is standard activation for GAT
                x = F.dropout(x, p=self.dropout, training=self.training)

        return x