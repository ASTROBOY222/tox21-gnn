import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, global_add_pool

try:
    from .TransformerConv import TransformerConv
except ImportError:
    from TransformerConv import TransformerConv


class MultiTaskTransformerGNN(nn.Module):
    """
    Multi-task Transformer-based Graph Neural Network for Tox21 toxicity prediction
    
    Architecture:
    1. Node embedding: Project atom features to hidden space
    2. Transformer layers: Apply attention-based convolution
    3. Graph pooling: Aggregate node representations to molecule level
    4. RDKit features: Optionally concatenate molecular descriptors
    5. Prediction heads: Dense layers for multi-task classification
    
    Args:
        num_node_features (int): Dimension of input node features (default: 17 for Tox21)
        num_tasks (int): Number of prediction tasks (default: 12 for Tox21)
        hidden_dim (int): Internal feature dimension (default: 128)
        num_heads (int): Number of attention heads (default: 8)
        num_layers (int): Number of transformer layers (default: 3)
        dropout (float): Dropout rate (default: 0.3)
        use_rdkit (bool): Whether to use RDKit features (default: True)
        rdkit_feat_dim (int): Dimension of RDKit features (default: 5)
        pooling (str): Pooling method - 'mean' or 'add' (default: 'mean')
    """
    
    def __init__(
        self,
        num_node_features: int = 17,
        num_tasks: int = 12,
        hidden_dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 3,
        dropout: float = 0.3,
        use_rdkit: bool = True,
        rdkit_feat_dim: int = 5,
        pooling: str = 'mean',
    ):
        super(MultiTaskTransformerGNN, self).__init__()
        
        self.num_node_features = num_node_features
        self.num_tasks = num_tasks
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.use_rdkit = use_rdkit
        self.rdkit_feat_dim = rdkit_feat_dim
        self.pooling = pooling
        
        # Input projection
        self.node_embedding = nn.Linear(num_node_features, hidden_dim)
        
        # Transformer layers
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
        
        # Layer normalization and dropout
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim)
            for _ in range(num_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)
        
        # Graph-level representation dimension
        graph_feat_dim = hidden_dim
        if use_rdkit:
            graph_feat_dim += rdkit_feat_dim
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(graph_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_tasks),
        )
    
    def forward(self, data, return_attention_weights=False):
        """
        Forward pass
        
        Args:
            data: PyG Data object with attributes:
                - x: Node features [num_nodes, num_node_features]
                - edge_index: Edge indices [2, num_edges]
                - batch: Batch indices [num_nodes]
                - rdkit_features (optional): RDKit features [num_graphs, rdkit_feat_dim]
            return_attention_weights (bool): Whether to return attention weights
            
        Returns:
            logits: Predictions [num_graphs, num_tasks]
            Optional[attention_weights]: Attention weights from last layer
        """
        
        x = data.x
        edge_index = data.edge_index
        batch = data.batch
        
        # Project node features
        x = self.node_embedding(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Apply transformer layers
        attention_weights = None
        for i, (conv, norm) in enumerate(zip(self.transformer_layers, self.layer_norms)):
            # Apply transformer convolution
            if i == len(self.transformer_layers) - 1 and return_attention_weights:
                # Return attention weights from last layer
                x_new, attention_weights = conv(
                    x, edge_index, return_attention_weights=True
                )
            else:
                x_new = conv(x, edge_index)
            
            # Residual connection + normalization
            x = norm(x + x_new)
            x = F.relu(x)
            x = self.dropout(x)
        
        # Graph-level pooling
        if self.pooling == 'mean':
            graph_repr = global_mean_pool(x, batch)
        elif self.pooling == 'add':
            graph_repr = global_add_pool(x, batch)
        else:
            raise ValueError(f"Unknown pooling method: {self.pooling}")
        
        # Optionally concatenate RDKit features
        if self.use_rdkit and hasattr(data, 'rdkit_features'):
            rdkit_feats = data.rdkit_features
            graph_repr = torch.cat([graph_repr, rdkit_feats], dim=1)
        
        # Classification
        logits = self.classifier(graph_repr)
        
        if return_attention_weights:
            return logits, attention_weights
        
        return logits


class TransformerGNNWithAuxTasks(MultiTaskTransformerGNN):
    """
    Extended Transformer GNN with auxiliary tasks for better learned representations
    
    Adds auxiliary prediction heads (e.g., graph classification, node classification)
    alongside main tasks to improve feature learning through multi-task learning.
    """
    
    def __init__(
        self,
        num_node_features: int = 17,
        num_tasks: int = 12,
        hidden_dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 3,
        dropout: float = 0.3,
        use_rdkit: bool = True,
        rdkit_feat_dim: int = 5,
        pooling: str = 'mean',
        num_aux_tasks: int = 0,
    ):
        super(TransformerGNNWithAuxTasks, self).__init__(
            num_node_features=num_node_features,
            num_tasks=num_tasks,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            use_rdkit=use_rdkit,
            rdkit_feat_dim=rdkit_feat_dim,
            pooling=pooling,
        )
        
        self.num_aux_tasks = num_aux_tasks
        
        # Auxiliary task heads
        if num_aux_tasks > 0:
            self.aux_classifier = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, num_aux_tasks),
            )
    
    def forward(self, data, return_attention_weights=False, return_aux=False):
        """
        Forward pass with optional auxiliary task predictions
        
        Args:
            data: PyG Data object
            return_attention_weights (bool): Whether to return attention weights
            return_aux (bool): Whether to return auxiliary task predictions
            
        Returns:
            If return_aux=False:
                logits: Main task predictions [num_graphs, num_tasks]
            If return_aux=True:
                (logits, aux_logits): Tuple of main and auxiliary predictions
        """
        
        x = data.x
        edge_index = data.edge_index
        batch = data.batch
        
        # Project node features
        x = self.node_embedding(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Apply transformer layers
        attention_weights = None
        for i, (conv, norm) in enumerate(zip(self.transformer_layers, self.layer_norms)):
            if i == len(self.transformer_layers) - 1 and return_attention_weights:
                x_new, attention_weights = conv(
                    x, edge_index, return_attention_weights=True
                )
            else:
                x_new = conv(x, edge_index)
            
            x = norm(x + x_new)
            x = F.relu(x)
            x = self.dropout(x)
        
        # Save node-level representation for auxiliary tasks
        node_repr = x
        
        # Graph-level pooling
        if self.pooling == 'mean':
            graph_repr = global_mean_pool(x, batch)
        elif self.pooling == 'add':
            graph_repr = global_add_pool(x, batch)
        else:
            raise ValueError(f"Unknown pooling method: {self.pooling}")
        
        # Optionally concatenate RDKit features
        if self.use_rdkit and hasattr(data, 'rdkit_features'):
            rdkit_feats = data.rdkit_features
            graph_repr = torch.cat([graph_repr, rdkit_feats], dim=1)
        
        # Main classification
        logits = self.classifier(graph_repr)
        
        # Auxiliary classification
        if return_aux and self.num_aux_tasks > 0:
            aux_logits = self.aux_classifier(global_mean_pool(node_repr, batch))
            if return_attention_weights:
                return logits, aux_logits, attention_weights
            return logits, aux_logits
        
        if return_attention_weights:
            return logits, attention_weights
        
        return logits


if __name__ == "__main__":
    import torch_geometric
    from torch_geometric.data import Batch, Data
    
    print("MultiTaskTransformerGNN")
    print("=" * 50)
    
    # Create synthetic data
    num_graphs = 4
    num_nodes_per_graph = 15
    num_edges_per_graph = 25
    
    graphs = []
    for _ in range(num_graphs):
        x = torch.randn(num_nodes_per_graph, 17)
        edge_index = torch.randint(0, num_nodes_per_graph, (2, num_edges_per_graph))
        y = torch.randint(0, 2, (12,)).float()  # 12 binary tasks
        
        graphs.append(Data(x=x, edge_index=edge_index, y=y))
    
    batch = Batch.from_data_list(graphs)
    
    # Create model
    model = MultiTaskTransformerGNN(
        num_node_features=17,
        num_tasks=12,
        hidden_dim=128,
        num_heads=8,
        num_layers=3,
        dropout=0.3,
        use_rdkit=False,
    )
    
    # Forward pass
    logits = model(batch)
    print(f"Input: {num_graphs} graphs with {num_nodes_per_graph} nodes each")
    print(f"Output shape: {logits.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Forward pass with attention weights
    logits, attn = model(batch, return_attention_weights=True)
    print(f"\nWith attention weights:")
    print(f"Output shape: {logits.shape}")
    print(f"Attention weights shape: {attn.shape}")
