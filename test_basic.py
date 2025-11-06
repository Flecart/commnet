"""
Basic test script to verify CommNet implementation.
"""

import torch
from commnet import CommNet

def test_commnet_basic():
    """Test basic forward pass."""
    print("Testing CommNet basic functionality...")
    
    # Create model
    model = CommNet(
        input_dim=100,
        hidden_dim=50,
        num_actions=6,
        num_agents=5,
        num_hops=2,
        module_type='mlp',
        nonlin='tanh',
    )
    
    # Create dummy input
    batch_size = 4
    num_agents = 5
    input_dim = 100
    
    input_states = torch.randn(batch_size * num_agents, input_dim)
    active_mask = torch.ones(batch_size, num_agents)
    
    # Forward pass
    action_logits, baseline, hidden, cell, comm = model(
        input_states,
        active_mask=active_mask
    )
    
    print(f"✓ Input shape: {input_states.shape}")
    print(f"✓ Action logits shape: {action_logits.shape}")
    print(f"✓ Baseline shape: {baseline.shape}")
    print(f"✓ Hidden state shape: {hidden.shape}")
    print(f"✓ Communication state shape: {comm.shape}")
    
    assert action_logits.shape == (batch_size * num_agents, 6), "Wrong action logits shape"
    assert baseline.shape == (batch_size * num_agents, 1), "Wrong baseline shape"
    assert hidden.shape == (batch_size * num_agents, 50), "Wrong hidden shape"
    assert comm.shape == (batch_size * num_agents, num_agents, 50), "Wrong comm shape"
    
    print("✓ All basic tests passed!")


def test_commnet_lstm():
    """Test LSTM module."""
    print("\nTesting CommNet with LSTM...")
    
    model = CommNet(
        input_dim=100,
        hidden_dim=50,
        num_actions=6,
        num_agents=5,
        num_hops=1,
        module_type='lstm',
    )
    
    batch_size = 4
    input_states = torch.randn(batch_size * 5, 100)
    active_mask = torch.ones(batch_size, 5)
    
    action_logits, baseline, hidden, cell, comm = model(
        input_states,
        active_mask=active_mask
    )
    
    assert cell is not None, "Cell state should not be None for LSTM"
    assert cell.shape == (batch_size * 5, 50), "Wrong cell state shape"
    
    print("✓ LSTM tests passed!")


def test_commnet_multiple_hops():
    """Test multiple communication hops."""
    print("\nTesting multiple communication hops...")
    
    model = CommNet(
        input_dim=100,
        hidden_dim=50,
        num_actions=6,
        num_agents=5,
        num_hops=3,  # 3 communication steps
        module_type='mlp',
    )
    
    batch_size = 2
    input_states = torch.randn(batch_size * 5, 100)
    active_mask = torch.ones(batch_size, 5)
    
    action_logits, baseline, hidden, cell, comm = model(
        input_states,
        active_mask=active_mask
    )
    
    assert action_logits.shape == (batch_size * 5, 6), "Wrong shape after multiple hops"
    print("✓ Multiple hops test passed!")


if __name__ == '__main__':
    test_commnet_basic()
    test_commnet_lstm()
    test_commnet_multiple_hops()
    print("\n✅ All tests passed!")

