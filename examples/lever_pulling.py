"""
Lever Pulling Task Example

This is a simple task that requires agents to communicate to coordinate.
- m levers and N agents
- At each round, m agents are randomly selected
- Each agent must choose a different lever
- Reward is proportional to number of distinct levers pulled
- Each agent only sees its own identity
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Tuple
import random

from commnet import CommNet, CommNetTrainer


class LeverPullingGame:
    """Simple lever pulling game environment."""
    
    def __init__(self, num_levers: int = 5, pool_size: int = 500):
        self.num_levers = num_levers
        self.pool_size = pool_size
        self.reset()
    
    def reset(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reset and select m agents from pool."""
        # Randomly select m agents
        selected_agents = torch.tensor(
            random.sample(range(self.pool_size), self.num_levers),
            dtype=torch.long
        )
        # State is just agent ID (one-hot encoded)
        states = torch.zeros(self.num_levers, self.pool_size)
        for i, agent_id in enumerate(selected_agents):
            states[i, agent_id] = 1.0
        
        active_mask = torch.ones(self.num_levers, dtype=torch.float)
        
        return states, active_mask, selected_agents
    
    def step(self, actions: torch.Tensor) -> Tuple[float, bool]:
        """
        Execute actions and return reward.
        
        Args:
            actions: [num_agents] tensor of lever indices
        
        Returns:
            reward: Number of distinct levers pulled / num_levers
            done: Always True (single step game)
        """
        actions = actions.cpu().numpy()
        distinct_levers = len(np.unique(actions))
        reward = distinct_levers / self.num_levers
        return reward, True


def create_model(num_levers: int, pool_size: int, hidden_dim: int = 128):
    """Create CommNet model for lever pulling task."""
    # Input is one-hot agent ID
    input_dim = pool_size
    
    model = CommNet(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_actions=num_levers,
        num_agents=num_levers,
        num_hops=2,  # 2 communication steps as in paper
        module_type='mlp',
        nonlin='relu',
        comm_encoder=False,
        comm_decoder=1,
        skip_connection=True,  # Use skip connections as in paper
        comm_mode='avg',
    )
    
    return model


def train_supervised(
    model: nn.Module,
    trainer: CommNetTrainer,
    num_levers: int,
    pool_size: int,
    num_epochs: int = 100,
    batch_size: int = 64,
):
    """
    Train with supervision (using sorted agent IDs as target).
    
    This is the supervised learning approach from the paper.
    """
    game = LeverPullingGame(num_levers, pool_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    model.train()
    
    for epoch in range(num_epochs):
        total_loss = 0.0
        total_correct = 0
        total_distinct = 0.0
        
        for batch in range(batch_size):
            states, active_mask, selected_agents = game.reset()
            
            # Target: each agent pulls lever based on sorted order
            sorted_indices = torch.argsort(selected_agents)
            targets = sorted_indices.long()
            
            # Forward pass
            states = states.to(trainer.device)
            action_logits, _, _, _, _ = model(states)
            
            # Compute loss
            loss = criterion(action_logits, targets.to(trainer.device))
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Compute accuracy
            preds = torch.argmax(action_logits, dim=-1).cpu()
            total_correct += (preds == targets).sum().item()
            total_distinct += len(torch.unique(preds))
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}: "
                  f"Loss={total_loss/batch_size:.4f}, "
                  f"Acc={total_correct/(batch_size*num_levers):.4f}, "
                  f"AvgDistinct={total_distinct/batch_size:.4f}")


def train_reinforcement(
    model: nn.Module,
    trainer: CommNetTrainer,
    num_levers: int,
    pool_size: int,
    num_epochs: int = 100,
    batch_size: int = 64,
):
    """
    Train with reinforcement learning (policy gradient).
    
    This is the RL approach from the paper.
    """
    game = LeverPullingGame(num_levers, pool_size)
    
    for epoch in range(num_epochs):
        total_reward = 0.0
        total_distinct = 0.0
        
        for batch in range(batch_size):
            states, active_mask, selected_agents = game.reset()
            
            # Forward pass to get actions
            model.eval()
            with torch.no_grad():
                states_tensor = states.to(trainer.device)
                action_logits, _, _, _, _ = model(states_tensor)
                probs = torch.softmax(action_logits, dim=-1)
                actions = torch.multinomial(probs, 1)
            
            # Execute actions
            actions_flat = actions.squeeze(-1).cpu()
            reward, done = game.step(actions_flat)
            
            # Compute reward per agent
            rewards = torch.full((num_levers,), reward, dtype=torch.float)
            
            # Training step
            states_list = [states]
            actions_list = [actions.cpu()]
            rewards_list = [rewards]
            active_masks_list = [active_mask.unsqueeze(0)]
            
            stats = trainer.train_step(
                states_list,
                actions_list,
                rewards_list,
                active_masks_list,
            )
            
            total_reward += reward
            total_distinct += len(torch.unique(actions_flat))
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}: "
                  f"AvgReward={total_reward/batch_size:.4f}, "
                  f"AvgDistinct={total_distinct/batch_size:.4f}, "
                  f"Loss={stats['total_loss']:.4f}")


def main():
    """Main training function."""
    # Hyperparameters
    num_levers = 5
    pool_size = 500
    hidden_dim = 128
    num_epochs = 100
    batch_size = 64
    use_supervised = False  # Set to True for supervised learning
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    model = create_model(num_levers, pool_size, hidden_dim).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create trainer
    optimizer = optim.Adam(model.parameters(), lr=0.003)
    trainer = CommNetTrainer(
        model=model,
        optimizer=optimizer,
        device=device,
        alpha=0.03,
        reward_mult=1.0,
    )
    
    # Train
    if use_supervised:
        print("Training with supervision...")
        train_supervised(model, trainer, num_levers, pool_size, num_epochs, batch_size)
    else:
        print("Training with reinforcement learning...")
        train_reinforcement(model, trainer, num_levers, pool_size, num_epochs, batch_size)
    
    # Evaluate
    print("\nEvaluating...")
    game = LeverPullingGame(num_levers, pool_size)
    model.eval()
    
    num_trials = 500
    total_distinct = 0.0
    
    with torch.no_grad():
        for _ in range(num_trials):
            states, active_mask, _ = game.reset()
            states = states.to(device)
            
            action_logits, _, _, _, _ = model(states)
            probs = torch.softmax(action_logits, dim=-1)
            actions = torch.multinomial(probs, 1)
            
            actions_flat = actions.squeeze(-1).cpu().numpy()
            distinct = len(np.unique(actions_flat))
            total_distinct += distinct
    
    score = total_distinct / (num_trials * num_levers)
    print(f"Final score (distinct levers / total levers): {score:.4f}")
    print(f"Expected score for random: {1 - (1 - 1/num_levers)**num_levers:.4f}")


if __name__ == '__main__':
    main()

