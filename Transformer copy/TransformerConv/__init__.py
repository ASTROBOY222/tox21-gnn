"""
TransformerConv: Attention-Based Graph Convolution for Tox21
"""

from .TransformerConv import (
    TransformerConv,
    MultiHeadTransformerConv,
)

from .transformer_gnn import (
    MultiTaskTransformerGNN,
    TransformerGNNWithAuxTasks,
)

__version__ = "1.0.0"
__all__ = [
    "TransformerConv",
    "MultiHeadTransformerConv",
    "MultiTaskTransformerGNN",
    "TransformerGNNWithAuxTasks",
]



