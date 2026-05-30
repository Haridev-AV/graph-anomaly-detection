# Graph Anomaly Detection using DOMINANT

A PyTorch Geometric implementation of **DOMINANT** (Deep Outlier Awareness Network), a deep learning model for detecting anomalous nodes in graph-structured data.

## Overview

DOMINANT is an autoencoder-based approach that leverages both node attribute information and graph structure to identify anomalies. The model uses:
- **3-layer GCN Encoder** with batch normalization for learning node representations
- **Dual Decoders**: one for reconstructing node attributes, one for reconstructing graph structure
- **Anomaly Scoring**: combined reconstruction error from both decoders

## Features

Graph anomaly detection on attributed networks  
Explainability analysis (feature and neighbor importance)  
Contrastive explanations for better interpretability  
Support for multiple datasets (BlogCatalog, ACM)  
Visualization tools for anomalies and explanations  
Fidelity metrics for explanation quality evaluation  

## Installation

### Requirements
- Python 3.8+
- PyTorch >= 2.0.0
- PyTorch Geometric >= 2.0.0

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/graph-anomaly-detection.git
cd graph-anomaly-detection

# Install dependencies
pip install -r requirements.txt
```

For GPU support, follow [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Quick Start

### Basic Usage

```python
import torch
from src.models import DOMINANT
from src.datasets import load_acm

# Load dataset
data = load_acm(root='data/HGB', min_degree=2)

# Initialize model
model = DOMINANT(
    in_channels=data.x.shape[1],
    hidden_channels=64,
    dropout=0.5
)

# Get model outputs
model.eval()
z, x_hat, struct_hat = model(data.x, data.edge_index)

# Compute anomaly scores
import torch.nn.functional as F
attr_error = F.mse_loss(x_hat, data.x, reduction='none').sum(dim=1)
# ... (structure error computation)
anomaly_score = attr_error + struct_error
```

### Training

```python
from src.models import DOMINANT

def train(model, data, epochs=200, lr=0.001):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        model.train()
        z, x_hat, struct_hat = model(data.x, data.edge_index)
        
        # Compute losses
        loss_attr = F.mse_loss(x_hat, data.x)
        # ... (structure loss)
        loss = loss_attr + loss_struct
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

model = DOMINANT(in_channels=data.x.shape[1], hidden_channels=64)
train(model, data, epochs=200)
```

## Supported Datasets

### BlogCatalog
- Social network of bloggers with group memberships
- 10,312 nodes, 333,983 edges, 39 groups
- Use: `load_blogcatalog(nodes_path, edges_path, group_edges_path)`

### ACM
- Citation network of academic papers
- ~11,925 nodes, ~54,540 edges after filtering
- Use: `load_acm(root='data/HGB', min_degree=2)`

## Project Structure

```
graph-anomaly-detection/
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── dominant.py              # DOMINANT model implementation
│   ├── datasets/
│   │   ├── __init__.py
│   │   └── loaders.py               # Dataset loaders
│   └── utils/
│       ├── __init__.py
│       └── preprocessing.py         # Preprocessing utilities
├── notebooks/
│   └── 01_graph_anomaly_detection.ipynb  # Demo notebook
├── tests/
│   ├── __init__.py
│   └── test_models.py               # Unit tests
├── data/                            # Dataset directory (in .gitignore)
├── models/                          # Saved models (in .gitignore)
├── requirements.txt
├── setup.py
├── README.md
└── LICENSE
```

## Model Architecture

### DOMINANT Architecture

```
Input (Node Features & Adjacency)
    ↓
[GCN Layer 1] → [BatchNorm] → [ReLU] → [Dropout]
    ↓
[GCN Layer 2] → [BatchNorm] → [ReLU] → [Dropout]
    ↓
[GCN Layer 3] → [BatchNorm] → [ReLU]
    ↓ (Embedding z)
    ├─→ [Attr Decoder] → Reconstructed Features
    └─→ [Struct Decoder] → Reconstructed Structure
    ↓
Compute Reconstruction Errors → Anomaly Scores
```

## Explainability

The toolkit includes multiple explanation methods:

1. **Feature Perturbation**: Identifies important features by measuring score change when features are perturbed
2. **Neighbor Perturbation**: Identifies important neighbors by removing edges
3. **Contrastive Explanations**: Compares anomalies to similar normal nodes
4. **Visualization**: Network visualizations highlighting anomalies and important connections

## Evaluation Metrics

- **Fidelity+**: Measures how much anomaly is retained when keeping only important features
- **Fidelity-**: Measures how much anomaly is removed by perturbing important features
- **Combined Explanation Table**: Summarizes all explanations for top-K anomalies

## Usage Example

See [01_graph_anomaly_detection.ipynb](notebooks/01_graph_anomaly_detection.ipynb) for a comprehensive example including:
- Dataset loading and preprocessing
- Model training
- Anomaly detection
- Explainability analysis
- Visualization

## References

- Ding, K., Li, J., Bhanushali, R., & Liu, H. (2019). Anomaly Detection with Robust Deep Autoencoders. *KDD 2019*.
- https://github.com/kaize0409/DOMINANT

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{ding2019anomaly,
  title={Anomaly Detection with Robust Deep Autoencoders},
  author={Ding, Kaize and Li, Jing and Bhanushali, Rahul and Liu, Huan},
  booktitle={KDD},
  year={2019}
}
```
