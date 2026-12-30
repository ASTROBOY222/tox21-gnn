import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree
import math


class TransformerConv(MessagePassing):
    """
    Transformer-based Graph Convolutional Layer
    
    Applies multi-head attention mechanisms to molecular graphs, enabling
    learnable attention-weighted aggregation of neighbor features.
    
    Args:
        in_channels (int): Input feature dimension
        out_channels (int): Output feature dimension
        heads (int, optional): Number of attention heads (default: 8)
        dropout (float, optional): Dropout rate for attention (default: 0.0)
        concat (bool, optional): Whether to concatenate heads or average them (default: True)
        bias (bool, optional): Whether to use bias in linear layers (default: True)
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 8,
        dropout: float = 0.0,
        concat: bool = True,
        bias: bool = True,
        **kwargs
        ):
        super(TransformerConv, self).__init__(aggr='add', **kwargs)
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = dropout
        self.concat = concat
        
        # Calculate head dimension
        if out_channels % heads != 0:
            raise ValueError(
                f"out_channels ({out_channels}) must be divisible by "
                f"heads ({heads})"
            )
        
        self.head_dim = out_channels // heads
        
        # Query, Key, Value projections
        self.query_proj = nn.Linear(in_channels, out_channels, bias=bias)
        self.key_proj = nn.Linear(in_channels, out_channels, bias=bias)
        self.value_proj = nn.Linear(in_channels, out_channels, bias=bias)
        
        # Output projection
        self.out_proj = nn.Linear(out_channels, out_channels, bias=bias)
        
        # Attention dropout
        self.attn_dropout = nn.Dropout(dropout)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize parameters"""
        self.query_proj.reset_parameters()
        self.key_proj.reset_parameters()
        self.value_proj.reset_parameters()
        self.out_proj.reset_parameters()
    
    def forward(self, x, edge_index, return_attention_weights=False):
        """
        Forward pass
        
        Args:
            x (Tensor): Node feature matrix [num_nodes, in_channels]
            edge_index (LongTensor): Edge indices [2, num_edges]
            return_attention_weights (bool, optional): Whether to return attention weights
            
        Returns:
            Tensor: Output node features [num_nodes, out_channels]
            Optional[Tensor]: Attention weights [num_edges, heads] if return_attention_weights=True
        """
        
        # Project to Q, K, V
        # Shape: [num_nodes, out_channels] -> [num_nodes, heads, head_dim]
        query = self.query_proj(x).view(-1, self.heads, self.head_dim)
        key = self.key_proj(x).view(-1, self.heads, self.head_dim)
        value = self.value_proj(x).view(-1, self.heads, self.head_dim)
        
        # Perform message passing with attention
        out, attention_weights = self.propagate(
            edge_index,
            query=query,
            key=key,
            value=value,
            num_nodes=x.size(0),
            return_attention_weights=return_attention_weights
        )
        
        # Project output
        out = out.view(-1, self.out_channels)
        out = self.out_proj(out)
        
        if return_attention_weights:
            return out, attention_weights
        return out
    
    def message(self, query_i, key_j, value_j, index, return_attention_weights=False):
        """
        Compute messages with attention weights
        
        For each edge (i → j):
        - Compute attention score: (Q_i · K_j) / √(head_dim)
        - Normalize via softmax
        - Weight value features by attention
        """
        
        # Compute attention scores
        # query_i shape: [num_edges, heads, head_dim]
        # key_j shape: [num_edges, heads, head_dim]
        
        # Score: (Q_i · K_j) / √(head_dim)
        scores = (query_i * key_j).sum(dim=-1, keepdim=True)  # [num_edges, heads, 1]
        scores = scores / math.sqrt(self.head_dim)
        
        # Store for attention computation in aggregate
        self.scores = scores
        self.index = index
        
        # Weighted values
        # value_j: [num_edges, heads, head_dim]
        messages = value_j * scores  # Broadcast: [num_edges, heads, head_dim]
        
        return messages
    
    def aggregate(self, inputs, index, dim_size, return_attention_weights=False):
        """
        Aggregate messages with attention softmax normalization
        """
        
        # inputs shape: [num_edges, heads, head_dim]
        # Reshape for softmax over neighbors
        scores = self.scores.squeeze(-1)  # [num_edges, heads]
        
        # Compute softmax per target node per head
        # index tells us which target node each edge belongs to
        scores_exp = torch.exp(scores)
        
        # Sum of exp scores per target node per head
        # scatter_add to aggregate by target node
        out_size = (dim_size, self.heads)
        normalization = torch.zeros(out_size, dtype=scores.dtype, device=scores.device)
        normalization.scatter_add_(0, index.unsqueeze(1).expand_as(scores), scores_exp)
        
        # Avoid division by zero
        normalization = normalization.clamp(min=1e-16)
        
        # Compute attention weights (for visualization/analysis)
        if return_attention_weights:
            attn_weights = scores_exp / (normalization[index] + 1e-16)  # [num_edges, heads]
            self.attention_weights = attn_weights
        
        # Weighted value aggregation
        # inputs shape: [num_edges, heads, head_dim]
        attn_coeff = (scores_exp / (normalization[index] + 1e-16)).unsqueeze(-1)  # [num_edges, heads, 1]
        weighted_inputs = inputs * attn_coeff  # [num_edges, heads, head_dim]
        
        # Sum aggregation per target node
        out = torch.zeros(
            (dim_size, self.heads, self.head_dim),
            dtype=inputs.dtype,
            device=inputs.device
        )
        out.scatter_add_(0, index.unsqueeze(1).unsqueeze(2).expand_as(weighted_inputs), weighted_inputs)
        
        # Apply dropout
        out = self.attn_dropout(out)
        
        return out
    
    def propagate(self, edge_index, query, key, value, num_nodes, return_attention_weights=False):
        """
        Custom propagation to handle multi-head attention
        """
        
        # Get source and target node indices
        src, dst = edge_index[0], edge_index[1]
        
        # Extract features for edges
        query_i = query[dst]  # Target node queries
        key_j = key[src]      # Source node keys
        value_j = value[src]  # Source node values
        
        # Compute attention scores: (Q_i · K_j) / √(head_dim)
        # Shape: [num_edges, heads, head_dim]
        scores = (query_i * key_j).sum(dim=-1, keepdim=True)  # [num_edges, heads, 1]
        scores = scores / math.sqrt(self.head_dim)
        
        # Clip scores to prevent exp overflow in softmax
        scores = torch.clamp(scores, min=-10, max=10)
        
        # Clip scores to prevent exp overflow in softmax
        scores = torch.clamp(scores, min=-10, max=10)
        
        # Compute softmax attention weights per target node
        # Create index mapping for scatter operations
        edge_index_for_scatter = dst.unsqueeze(1).expand(-1, self.heads)  # [num_edges, heads]
        
        # Compute exp(scores)
        scores_exp = torch.exp(scores.squeeze(-1))  # [num_edges, heads]
        
        # Sum normalization factor per target node and head
        normalization = torch.zeros(
            (num_nodes, self.heads),
            dtype=scores_exp.dtype,
            device=scores_exp.device
        )
        normalization.scatter_add_(0, edge_index_for_scatter, scores_exp)
        normalization = normalization.clamp(min=1e-16)
        
        # Attention weights: exp(scores) / sum(exp(scores))
        attn_weights = scores_exp / normalization[dst]  # [num_edges, heads]
        
        # Apply attention dropout
        attn_weights = self.attn_dropout(attn_weights)
        
        # Apply attention to values
        # value_j: [num_edges, heads, head_dim]
        # attn_weights: [num_edges, heads]
        messages = value_j * attn_weights.unsqueeze(-1)  # [num_edges, heads, head_dim]
        
        # Aggregate: sum messages per target node
        out = torch.zeros(
            (num_nodes, self.heads, self.head_dim),
            dtype=messages.dtype,
            device=messages.device
        )
        out.scatter_add_(0, dst.unsqueeze(1).unsqueeze(2).expand_as(messages), messages)
        
        if return_attention_weights:
            return out, attn_weights
        
        return out, attn_weights


class MultiHeadTransformerConv(nn.Module):
    """
    Simplified multi-head transformer convolution layer
    Combines all heads into a single output
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 8,
        dropout: float = 0.0,
        concat: bool = True,
        bias: bool = True,
    ):
        super(MultiHeadTransformerConv, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        
        self.transformer_conv = TransformerConv(
            in_channels=in_channels,
            out_channels=out_channels,
            heads=heads,
            dropout=dropout,
            concat=concat,
            bias=bias,
        )
    
    def forward(self, x, edge_index, return_attention_weights=False):
        """Forward pass through transformer convolution"""
        return self.transformer_conv(
            x,
            edge_index,
            return_attention_weights=return_attention_weights
        )


if __name__ == "__main__":
    # Example usage
    print("TransformerConv Layer")
    print("=" * 50)
    
    # Create synthetic graph data
    num_nodes = 10
    num_edges = 20
    in_channels = 17  # Tox21 atom features
    out_channels = 128
    heads = 8
    
    # Node features
    x = torch.randn(num_nodes, in_channels)
    
    # Edge indices
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    
    # Create layer
    conv = TransformerConv(
        in_channels=in_channels,
        out_channels=out_channels,
        heads=heads,
        dropout=0.1,
        concat=True,
    )
    
    # Forward pass
    output = conv(x, edge_index)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in conv.parameters())}")
    
    # Forward pass with attention weights
    output, attn_weights = conv(x, edge_index, return_attention_weights=True)
    print(f"\nWith attention weights:")
    print(f"Output shape: {output.shape}")
    print(f"Attention weights shape: {attn_weights.shape}")
    print(f"Attention weight range: [{attn_weights.min():.4f}, {attn_weights.max():.4f}]")
