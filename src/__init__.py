"""Graph Anomaly Detection using DOMINANT Model."""

from .models.dominant import DOMINANT
from .datasets.loaders import load_blogcatalog, load_acm
from .utils.preprocessing import compute_degree_filter

__version__ = "0.1.0"
__all__ = ["DOMINANT", "load_blogcatalog", "load_acm", "compute_degree_filter"]
