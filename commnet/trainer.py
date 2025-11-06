"""
Training utilities for CommNet using policy gradient with baseline.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Optional, Tuple
import numpy as np
from collections import defaultdict


class CommNetTrainer:
    """
    Trainer for CommNet using policy gradient with baseline.
    
    Implements the training procedure from the paper:
    - Policy gradient for action selection
    - Baseline value function for variance reduction
    - Communication learned via backpropagation
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        device: torch.device,
        alpha: float = 0.03,
        reward_mult: float = 1.0,
        max_grad_norm: float = 0.0,
        clip_grad: float = 0.0,
        cooperative: bool = True,
    ):
        """
        Args:
            model: CommNet model
            optimizer: Optimizer (e.g., Adam, RMSprop)
            device: Device to run on
            alpha: Coefficient for baseline loss
            reward_mult: Multiplier for rewards
            max_grad_norm: Maximum gradient norm for clipping
            clip_grad: Gradient clipping value (per parameter)
            cooperative: Whether agents are cooperative (share rewards)
        """
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.alpha = alpha
        self.reward_mult = reward_mult
        self.max_grad_norm = max_grad_norm
        self.clip_grad = clip_grad
        self.cooperative = cooperative
        
        # Baseline loss (MSE)
        self.baseline_loss = nn.MSELoss(reduction='sum')
        
        # Statistics
        self.stats = defaultdict(float)
    
    def train_step(
        self,
        states: List[torch.Tensor],
        actions: List[torch.Tensor],
        rewards: List[torch.Tensor],
        active_masks: List[torch.Tensor],
        agent_positions: Optional[List[torch.Tensor]] = None,
        recurrent: bool = False,
    ) -> Dict[str, float]:
        """
        Perform one training step using policy gradient.
        
        Args:
            states: List of state tensors [batch * nagents, input_dim] for each timestep
            actions: List of action tensors [batch * nagents, 1] for each timestep
            rewards: List of reward tensors [batch * nagents] for each timestep
            active_masks: List of active masks [batch, nagents] for each timestep
            agent_positions: Optional list of position tensors [batch, nagents, 2]
            recurrent: Whether to maintain recurrent state across timesteps
        
        Returns:
            Dictionary of training statistics
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        batch_size = active_masks[0].shape[0]
        num_agents = self.model.num_agents
        num_steps = len(states)
        
        # Initialize hidden states
        hidden_state = None
        cell_state = None
        comm_state = None
        
        # Forward pass: collect outputs
        action_logits_list = []
        baselines_list = []
        hidden_states_list = []
        
        for t in range(num_steps):
            state_t = states[t].to(self.device)
            active_mask_t = active_masks[t].to(self.device)
            positions_t = agent_positions[t].to(self.device) if agent_positions else None
            
            # Forward pass
            action_logits, baseline, hidden_state, cell_state, comm_state = self.model(
                state_t,
                prev_hidden=hidden_state,
                prev_cell=cell_state,
                comm_state=comm_state,
                active_mask=active_mask_t,
                agent_positions=positions_t,
            )
            
            action_logits_list.append(action_logits)
            baselines_list.append(baseline)
            hidden_states_list.append(hidden_state)
            
            # Reset states if not recurrent
            if not recurrent:
                hidden_state = None
                cell_state = None
                comm_state = None
        
        # Compute cumulative rewards (backward through time)
        cumulative_rewards = torch.zeros(
            batch_size * num_agents,
            device=self.device
        )
        
        # Compute losses
        total_policy_loss = 0.0
        total_baseline_loss = 0.0
        
        for t in range(num_steps - 1, -1, -1):
            action_t = actions[t].to(self.device)
            reward_t = rewards[t].to(self.device)
            active_mask_t = active_masks[t].to(self.device)
            
            # Add reward to cumulative
            cumulative_rewards = cumulative_rewards + reward_t
            
            # Compute advantage
            R = cumulative_rewards.clone()
            
            # Average rewards across agents if cooperative
            if self.cooperative:
                R = R.view(batch_size, num_agents)
                R = R.mean(dim=1, keepdim=True).expand_as(R)
                R = R.view(-1)
            
            # Apply active mask and reward multiplier
            active_flat = active_mask_t.view(-1)
            R = R * active_flat * self.reward_mult
            
            # Get baseline
            baseline = baselines_list[t]
            baseline = baseline.squeeze(-1) * active_flat
            
            # Baseline loss
            baseline_loss = self.baseline_loss(baseline, R)
            baseline_loss = baseline_loss * self.alpha / batch_size
            
            # Policy gradient loss
            action_logits = action_logits_list[t]
            log_probs = F.log_softmax(action_logits, dim=-1)
            
            # Select log prob for taken action
            action_indices = action_t.squeeze(-1)
            selected_log_probs = log_probs.gather(1, action_indices.unsqueeze(-1)).squeeze(-1)
            
            # Advantage
            advantage = (baseline - R).detach()
            
            # Policy loss (negative because we maximize)
            policy_loss = -(selected_log_probs * advantage * active_flat).sum() / batch_size
            
            # Backward pass
            total_loss = policy_loss + baseline_loss
            total_loss.backward(retain_graph=True)
            
            total_policy_loss += policy_loss.item()
            total_baseline_loss += baseline_loss.item()
        
        # Gradient clipping
        if self.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        
        if self.clip_grad > 0:
            for param in self.model.parameters():
                if param.grad is not None:
                    param.grad.data.clamp_(-self.clip_grad, self.clip_grad)
        
        # Update parameters
        self.optimizer.step()
        
        # Update statistics
        self.stats['policy_loss'] = total_policy_loss / num_steps
        self.stats['baseline_loss'] = total_baseline_loss / num_steps
        self.stats['total_loss'] = (total_policy_loss + total_baseline_loss) / num_steps
        self.stats['avg_reward'] = cumulative_rewards.mean().item()
        
        return dict(self.stats)
    
    def evaluate(
        self,
        states: List[torch.Tensor],
        active_masks: List[torch.Tensor],
        agent_positions: Optional[List[torch.Tensor]] = None,
        recurrent: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Evaluate model (no gradient computation).
        
        Returns:
            actions: Selected actions
            stats: Evaluation statistics
        """
        self.model.eval()
        
        batch_size = active_masks[0].shape[0]
        num_agents = self.model.num_agents
        num_steps = len(states)
        
        hidden_state = None
        cell_state = None
        comm_state = None
        
        all_actions = []
        total_reward = 0.0
        
        with torch.no_grad():
            for t in range(num_steps):
                state_t = states[t].to(self.device)
                active_mask_t = active_masks[t].to(self.device)
                positions_t = agent_positions[t].to(self.device) if agent_positions else None
                
                action_logits, baseline, hidden_state, cell_state, comm_state = self.model(
                    state_t,
                    prev_hidden=hidden_state,
                    prev_cell=cell_state,
                    comm_state=comm_state,
                    active_mask=active_mask_t,
                    agent_positions=positions_t,
                )
                
                # Sample actions
                probs = F.softmax(action_logits, dim=-1)
                actions = torch.multinomial(probs, 1)
                all_actions.append(actions)
                
                if not recurrent:
                    hidden_state = None
                    cell_state = None
                    comm_state = None
        
        return torch.cat(all_actions, dim=0), {'avg_reward': total_reward / num_steps}
    
    def reset_stats(self):
        """Reset training statistics."""
        self.stats = defaultdict(float)

