"""
TransformerConv Layer for Graph Neural Networks
Implements multi-head attention-based graph convolution on molecular graphs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import softmax
from typing import Optional, Tuple


class TransformerConv(MessagePassing):
    """
    Transformer-based Graph Convolution Layer
    
    Applies multi-head attention mechanism on graph edges to learn
    feature representations for molecular graphs.
    
    Args:
        in_channels (int): Input feature dimension
        out_channels (int): Output feature dimension
        heads (int): Number of attention heads (default: 8)
        dropout (float): Dropout probability (default: 0.0)
        concat (bool): Whether to concatenate or average attention heads (default: True)
        bias (bool): Whether to use bias (default: True)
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
        super().__init__(aggr='add', flow='source_to_target')
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = dropout
        self.concat = concat
        
        # Ensure output dimension is divisible by number of heads
        if out_channels % heads != 0:
            raise ValueError(
                f"out_channels ({out_channels}) must be divisible by heads ({heads})"
            )
        
        self.head_dim = out_channels // heads
        
        # ==================== LINEAR PROJECTIONS ====================
        # Query, Key, Value projections
        self.lin_q = nn.Linear(in_channels, heads * self.head_dim, bias=bias)
        self.lin_k = nn.Linear(in_channels, heads * self.head_dim, bias=bias)
        self.lin_v = nn.Linear(in_channels, heads * self.head_dim, bias=bias)
        
        # Output projection (after concatenating heads)
        if concat:
            self.lin_out = nn.Linear(heads * self.head_dim, out_channels, bias=bias)
        else:
            self.lin_out = nn.Linear(out_channels, out_channels, bias=bias)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize parameters"""
        self.lin_q.reset_parameters()
        self.lin_k.reset_parameters()
        self.lin_v.reset_parameters()
        self.lin_out.reset_parameters()
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_attention_weights: bool = False
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass of TransformerConv
        
        Args:
            x (torch.Tensor): Node feature matrix [num_nodes, in_channels]
            edge_index (torch.Tensor): Edge indices [2, num_edges]
            return_attention_weights (bool): Whether to return attention weights
        
        Returns:
            out (torch.Tensor): Updated node features [num_nodes, out_channels]
            (Optional) attention weights
        """
        
        # ==================== PROJECT Q, K, V ====================
        query = self.lin_q(x)  # [num_nodes, heads * head_dim]
        key = self.lin_k(x)    # [num_nodes, heads * head_dim]
        value = self.lin_v(x)  # [num_nodes, heads * head_dim]
        
        # Reshape for multi-head attention: [num_nodes, heads, head_dim]
        query = query.view(-1, self.heads, self.head_dim)
        key = key.view(-1, self.heads, self.head_dim)
        value = value.view(-1, self.heads, self.head_dim)
        
        # ==================== MESSAGE PASSING ====================
        # Propagate attention through the graph
        out = self.propagate(
            edge_index,
            query=query,
            key=key,
            value=value,
            return_attention_weights=return_attention_weights
        )
        
        # Handle output based on concatenation
        if self.concat:
            # Concatenate all heads: [num_nodes, heads * head_dim]
            out = out.view(-1, self.heads * self.head_dim)
        else:
            # Average across heads: [num_nodes, head_dim]
            out = out.mean(dim=1)
        
        # Final linear projection
        out = self.lin_out(out)
        
        if return_attention_weights:
            return out, self._attention_weights
        
        return out
    
    def message(
        self,
        query_i: torch.Tensor,
        key_j: torch.Tensor,
        value_j: torch.Tensor,
        index: torch.Tensor,
        ptr: Optional[torch.Tensor],
        size_i: Optional[int],
    ) -> torch.Tensor:
        """
        Compute attention-weighted messages for each edge
        
        Args:
            query_i: Query features of target nodes [num_edges, heads, head_dim]
            key_j: Key features of source nodes [num_edges, heads, head_dim]
            value_j: Value features of source nodes [num_edges, heads, head_dim]
            index: Edge target indices
            ptr: Pointer tensor for graph structure
            size_i: Number of target nodes
        
        Returns:
            Aggregated messages [num_edges, heads, head_dim]
        """
        
        # ==================== COMPUTE ATTENTION ====================
        # Attention scores: (Q @ K^T) / sqrt(d_k)
        # [num_edges, heads, head_dim] @ [num_edges, heads, head_dim]^T
        # → [num_edges, heads]
        
        alpha = (query_i * key_j).sum(dim=-1) / (self.head_dim ** 0.5)
        
        # Softmax over edges (for each target node, softmax over incoming edges)
        alpha = softmax(alpha, index, ptr, size_i)
        
        # Dropout on attention weights
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        
        # Store attention weights for optional return
        if not hasattr(self, '_attention_weights'):
            self._attention_weights = None
        
        # ==================== APPLY ATTENTION TO VALUES ====================
        # Weight values by attention: [num_edges, heads, head_dim]
        # alpha: [num_edges, heads, 1] (expanded for broadcasting)
        out = value_j * alpha.unsqueeze(-1)
        
        return out
    
    def aggregate(
        self,
        inputs: torch.Tensor,
        index: torch.Tensor,
        ptr: Optional[torch.Tensor] = None,
        dim_size: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Aggregate messages from neighbors for each node
        
        Args:
            inputs: Messages [num_edges, heads, head_dim]
            index: Target node indices
            ptr: Pointer tensor
            dim_size: Number of nodes
        
        Returns:
            Aggregated messages [num_nodes, heads, head_dim]
        """
        return scatter(inputs, index, dim=0, dim_size=dim_size, reduce='sum')
    
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"in_channels={self.in_channels}, "
            f"out_channels={self.out_channels}, "
            f"heads={self.heads})"
        )


# ============================================================
# UTILITY: Scatter function (fallback if PyG version differs)
# ============================================================
def scatter(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = 0,
    dim_size: Optional[int] = None,
    reduce: str = 'sum'
) -> torch.Tensor:
    """
    Scatter values into output tensor with aggregation
    
    Args:
        src: Source tensor
        index: Index tensor specifying where to scatter
        dim: Dimension to scatter along
        dim_size: Size of output dimension
        reduce: Aggregation operation ('sum', 'mean', 'max')
    
    Returns:
        Scattered and aggregated tensor
    """
    from torch_scatter import scatter as torch_scatter
    return torch_scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)
