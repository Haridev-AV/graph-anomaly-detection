"""Unit tests for DOMINANT model."""

import unittest
import torch
from src.models import DOMINANT
from torch_geometric.data import Data


class TestDOMINANT(unittest.TestCase):
    """Test cases for DOMINANT model."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a simple synthetic graph
        num_nodes = 10
        num_features = 5
        num_edges = 15
        
        self.x = torch.randn(num_nodes, num_features)
        edge_idx = torch.randperm(num_nodes)
        self.edge_index = torch.stack([
            torch.randint(0, num_nodes, (num_edges,)),
            torch.randint(0, num_nodes, (num_edges,))
        ])
        
        self.data = Data(x=self.x, edge_index=self.edge_index)
        self.model = DOMINANT(in_channels=num_features, hidden_channels=8, dropout=0.5)
    
    def test_model_initialization(self):
        """Test that model initializes correctly."""
        self.assertIsNotNone(self.model)
        self.assertEqual(self.model.dropout, 0.5)
    
    def test_forward_pass(self):
        """Test forward pass through the model."""
        z, x_hat, struct_hat = self.model(self.data.x, self.data.edge_index)
        
        # Check output shapes
        self.assertEqual(z.shape[0], self.data.x.shape[0])
        self.assertEqual(x_hat.shape, self.data.x.shape)
        self.assertEqual(struct_hat.shape[0], self.data.x.shape[0])
    
    def test_training_mode(self):
        """Test that model can switch between train and eval modes."""
        self.model.train()
        self.assertTrue(self.model.training)
        
        self.model.eval()
        self.assertFalse(self.model.training)
    
    def test_gradient_computation(self):
        """Test that gradients are computed correctly."""
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        
        self.model.train()
        z, x_hat, struct_hat = self.model(self.data.x, self.data.edge_index)
        
        # Simple reconstruction loss
        loss = torch.nn.functional.mse_loss(x_hat, self.data.x)
        loss.backward()
        
        # Check that gradients are computed
        for param in self.model.parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad)


if __name__ == '__main__':
    unittest.main()
