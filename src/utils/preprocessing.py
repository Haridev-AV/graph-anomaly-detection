"""Preprocessing utilities for graph anomaly detection."""

import torch
import torch.nn.functional as F


def compute_degree_filter(edge_index: torch.Tensor, num_nodes: int, min_degree: int = 2) -> torch.Tensor:
    """Compute a mask of nodes with minimum degree.
    
    Args:
        edge_index: Edge indices of shape [2, num_edges]
        num_nodes: Total number of nodes in the graph
        min_degree: Minimum degree threshold (default: 2)
        
    Returns:
        torch.BoolTensor: Mask indicating which nodes have degree >= min_degree
    """
    from torch_geometric.utils import degree
    deg = degree(edge_index[0], num_nodes=num_nodes)
    return deg >= min_degree


def compute_anomaly_scores(
    x_hat: torch.Tensor,
    struct_hat: torch.Tensor,
    x_true: torch.Tensor,
    edge_index: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0
) -> torch.Tensor:
    """Compute anomaly scores as weighted combination of attribute and structure errors.
    
    Args:
        x_hat: Reconstructed node features [num_nodes, num_features]
        struct_hat: Structure decoder output [num_nodes, hidden_channels]
        x_true: True node features [num_nodes, num_features]
        edge_index: Edge indices [2, num_edges]
        alpha: Weight for attribute reconstruction error (default: 1.0)
        beta: Weight for structure reconstruction error (default: 1.0)
        
    Returns:
        torch.Tensor: Anomaly score for each node
    """
    # Attribute reconstruction error (per-node MSE)
    attr_error = F.mse_loss(x_hat, x_true, reduction='none').sum(dim=1)

    # Structure reconstruction error
    adj_rec = struct_hat @ struct_hat.T
    adj_true = torch.zeros_like(adj_rec)
    adj_true[edge_index[0], edge_index[1]] = 1
    struct_error = F.mse_loss(adj_rec, adj_true, reduction='none').sum(dim=1)

    # Combined anomaly score
    anomaly_score = alpha * attr_error + beta * struct_error

    return anomaly_score
