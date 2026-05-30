"""Dataset loaders for BlogCatalog and ACM datasets."""

import torch
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch_geometric.datasets import HGBDataset
from torch_geometric.data import Data
from torch_geometric.utils import degree


def load_blogcatalog(nodes_path: str, edges_path: str, group_edges_path: str) -> Data:
    """Load BlogCatalog dataset from CSV files.
    
    The BlogCatalog dataset contains a social network of bloggers with group memberships
    as node labels. This function loads the nodes, edges, and group memberships to construct
    a graph with node features based on group memberships.
    
    Args:
        nodes_path: Path to nodes CSV file (one node ID per line)
        edges_path: Path to edges CSV file (format: src,dst per line)
        group_edges_path: Path to group-edges CSV file (format: node_id,group_id per line)
        
    Returns:
        torch_geometric.data.Data: Graph data object with x (features) and edge_index
        
    Example:
        >>> data = load_blogcatalog('data/nodes.csv', 'data/edges.csv', 'data/group-edges.csv')
        >>> print(f"Nodes: {data.num_nodes}, Edges: {data.num_edges}")
    """
    # Load nodes
    nodes = pd.read_csv(nodes_path, header=None)
    node_ids = nodes[0].tolist()
    node_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}

    # Load edges
    edges = []
    with open(edges_path) as f:
        for line in f:
            src, dst = map(int, line.strip().split(","))
            if src in node_to_idx and dst in node_to_idx:
                edges.append([node_to_idx[src], node_to_idx[dst]])

    edge_index = torch.tensor(edges).t().contiguous()

    # Load group features
    num_nodes = len(node_to_idx)
    num_groups = 39  # BlogCatalog has 39 groups
    features = torch.zeros((num_nodes, num_groups))

    with open(group_edges_path) as f:
        for line in f:
            uid, gid = map(int, line.strip().split(","))
            if uid in node_to_idx:
                features[node_to_idx[uid], gid - 1] = 1

    # Normalize features
    scaler = StandardScaler()
    features = torch.tensor(
        scaler.fit_transform(features.numpy()), 
        dtype=torch.float
    )

    return Data(x=features, edge_index=edge_index)


def load_acm(root: str = "data/HGB", min_degree: int = 2) -> Data:
    """Load ACM heterogeneous dataset and convert to homogeneous graph.
    
    The ACM dataset is a heterogeneous graph with multiple node and edge types.
    This function extracts the paper nodes and citation edges, filtering out
    low-degree nodes to create a cleaner homogeneous graph.
    
    Args:
        root: Path to dataset root directory
        min_degree: Minimum degree for nodes to keep (default: 2)
        
    Returns:
        torch_geometric.data.Data: Filtered homogeneous graph data object
        
    Example:
        >>> data = load_acm(root='data/HGB', min_degree=2)
        >>> print(f"Nodes: {data.num_nodes}, Edges: {data.num_edges}")
    """
    # Load the ACM heterogeneous dataset
    dataset = HGBDataset(root=root, name='ACM')
    hetero_data = dataset[0]

    # Step 1: Extract paper node features
    paper_x = hetero_data['paper'].x  # shape: [num_papers, num_features]

    # Step 2: Extract unidirectional citation edges: 'cite' and 'ref'
    cite_edge = hetero_data['paper', 'cite', 'paper'].edge_index
    ref_edge = hetero_data['paper', 'ref', 'paper'].edge_index

    # Step 3: Merge citation directions
    edge_index = torch.cat([cite_edge, ref_edge], dim=1)  # [2, num_edges]

    # Step 4: Compute degree and build node keep mask
    num_nodes = paper_x.size(0)
    deg = degree(edge_index[0], num_nodes=num_nodes)

    keep_mask = deg >= min_degree
    kept_nodes = torch.where(keep_mask)[0]

    # Step 5: Remap node indices
    # Create a mapping from old index → new index
    new_index_map = -torch.ones(num_nodes, dtype=torch.long)
    new_index_map[kept_nodes] = torch.arange(kept_nodes.size(0))

    # Filter edges to those between kept nodes
    src, dst = edge_index
    mask = keep_mask[src] & keep_mask[dst]
    filtered_edge_index = edge_index[:, mask]

    # Remap edge indices to new node IDs
    filtered_edge_index = new_index_map[filtered_edge_index]

    # Step 6: Filter node features
    filtered_x = paper_x[kept_nodes]

    # Final Data object
    return Data(x=filtered_x, edge_index=filtered_edge_index)
