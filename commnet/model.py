"""
CommNet Model Implementation

Implements the Communication Neural Network architecture from:
"Learning Multiagent Communication with Backpropagation"
Sukhbaatar et al., NIPS 2016
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class Encoder(nn.Module):
    """Encoder module that converts agent state-view to hidden representation."""
    
    def __init__(self, input_dim: int, hidden_dim: int, use_lut: bool = False, lut_size: int = 50):
        super().__init__()
        self.use_lut = use_lut
        if use_lut:
            self.lut = nn.Embedding(lut_size, hidden_dim)
            self.bias = nn.Parameter(torch.zeros(hidden_dim))
        else:
            self.linear = nn.Linear(input_dim, hidden_dim)
    
    def forward(self, x):
        if self.use_lut:
            # x is indices, sum embeddings
            x = self.lut(x).sum(dim=-2) + self.bias
        else:
            x = self.linear(x)
        return x


class CommunicationModule(nn.Module):
    """Base module for agent processing with communication."""
    
    def __init__(self, hidden_dim: int, module_type: str = 'mlp', 
                 nonlin: str = 'tanh', comm_encoder: bool = False,
                 comm_decoder: int = 1, skip_connection: bool = False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.module_type = module_type
        self.skip_connection = skip_connection
        
        # Non-linearity
        if nonlin == 'tanh':
            self.nonlin = nn.Tanh()
        elif nonlin == 'relu':
            self.nonlin = nn.ReLU()
        else:
            self.nonlin = nn.Identity()
        
        # Communication encoder (for incoming messages)
        self.comm_encoder = None
        if comm_encoder:
            if module_type == 'lstm':
                self.comm_encoder = nn.Linear(hidden_dim, hidden_dim * 4)
            else:
                self.comm_encoder = nn.Linear(hidden_dim, hidden_dim)
        
        # Communication decoder (for outgoing messages)
        self.comm_decoder = None
        if comm_decoder >= 1:
            self.comm_decoder = nn.Linear(hidden_dim, hidden_dim)
            if comm_decoder == 2:
                self.comm_decoder_nonlin = self.nonlin
            else:
                self.comm_decoder_nonlin = nn.Identity()
        else:
            self.comm_decoder_nonlin = nn.Identity()
    
    def encode_comm(self, comm_in):
        """Encode incoming communication."""
        if self.comm_encoder is not None:
            return self.comm_encoder(comm_in)
        return comm_in
    
    def decode_comm(self, hidden):
        """Decode outgoing communication."""
        if self.comm_decoder is not None:
            return self.comm_decoder_nonlin(self.comm_decoder(hidden))
        return hidden


class MLPModule(CommunicationModule):
    """MLP module for processing agent state and communication."""
    
    def __init__(self, input_dim: int, hidden_dim: int, **kwargs):
        super().__init__(hidden_dim, module_type='mlp', **kwargs)
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.hid_proj = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(self, input_state, prev_hidden, comm_in=None, h0=None):
        """
        Args:
            input_state: Current input state [batch * nagents, input_dim]
            prev_hidden: Previous hidden state [batch * nagents, hidden_dim]
            comm_in: Incoming communication [batch * nagents, hidden_dim]
            h0: Initial hidden state for skip connection [batch * nagents, hidden_dim]
        """
        # Encode input
        h_enc = self.encoder(input_state)
        
        # Project previous hidden
        h_prev = self.hid_proj(prev_hidden)
        
        # Combine
        components = [h_enc, h_prev]
        if comm_in is not None:
            comm_encoded = self.encode_comm(comm_in)
            components.append(comm_encoded)
        if self.skip_connection and h0 is not None:
            components.append(h0)
        
        h = sum(components)
        h = self.nonlin(h)
        
        return h


class RNNModule(CommunicationModule):
    """RNN module (same as MLP but with recurrent state)."""
    
    def __init__(self, input_dim: int, hidden_dim: int, **kwargs):
        super().__init__(hidden_dim, module_type='rnn', **kwargs)
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.hid_proj = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(self, input_state, prev_hidden, comm_in=None, h0=None):
        h_enc = self.encoder(input_state)
        h_prev = self.hid_proj(prev_hidden)
        
        components = [h_enc, h_prev]
        if comm_in is not None:
            comm_encoded = self.encode_comm(comm_in)
            components.append(comm_encoded)
        if self.skip_connection and h0 is not None:
            components.append(h0)
        
        h = sum(components)
        h = self.nonlin(h)
        
        return h


class LSTMModule(CommunicationModule):
    """LSTM module for processing agent state and communication."""
    
    def __init__(self, input_dim: int, hidden_dim: int, skip_connection: bool = False, **kwargs):
        super().__init__(hidden_dim, module_type='lstm', skip_connection=skip_connection, **kwargs)
        self.encoder = nn.Linear(input_dim, hidden_dim * 4)
        self.hid_proj = nn.Linear(hidden_dim, hidden_dim * 4)
        if skip_connection:
            self.h0_proj = nn.Linear(hidden_dim, hidden_dim * 4)
        else:
            self.h0_proj = None
        
    def forward(self, input_state, prev_hidden, prev_cell, comm_in=None, h0=None):
        """
        Args:
            input_state: Current input state
            prev_hidden: Previous hidden state
            prev_cell: Previous cell state
            comm_in: Incoming communication
            h0: Initial hidden state for skip connection
        """
        h_enc = self.encoder(input_state)
        h_prev = self.hid_proj(prev_hidden)
        
        components = [h_enc, h_prev]
        if comm_in is not None:
            comm_encoded = self.encode_comm(comm_in)
            components.append(comm_encoded)
        if self.skip_connection and h0 is not None and self.h0_proj is not None:
            h0_proj = self.h0_proj(h0)
            components.append(h0_proj)
        
        A = sum(components)
        # Split into 4 gates
        gates = A.view(-1, 4, self.hidden_dim)
        
        gate_forget = torch.sigmoid(gates[:, 0])
        gate_write = torch.sigmoid(gates[:, 1])
        gate_read = torch.sigmoid(gates[:, 2])
        in2c = self.nonlin(gates[:, 3])
        
        cell_state = prev_cell * gate_forget + in2c * gate_write
        hidden_state = self.nonlin(cell_state) * gate_read
        
        return hidden_state, cell_state


class CommNet(nn.Module):
    """
    Communication Neural Network (CommNet) model.
    
    Implements the architecture from the paper where agents communicate via
    continuous vectors through a broadcast channel.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 50,
        num_actions: int = 6,
        num_agents: int = 1,
        num_hops: int = 1,
        module_type: str = 'mlp',
        nonlin: str = 'tanh',
        comm_encoder: bool = False,
        comm_decoder: int = 1,
        skip_connection: bool = False,
        fully_connected: bool = False,
        comm_mode: str = 'avg',
        comm_range: int = 0,
        init_std: float = 0.2,
        comm_zero_init: bool = False,
    ):
        """
        Args:
            input_dim: Dimension of agent state-view
            hidden_dim: Size of hidden state vector
            num_actions: Number of possible actions per agent
            num_agents: Number of agents (can vary at runtime)
            num_hops: Number of communication steps per action
            module_type: Type of module ('mlp', 'rnn', 'lstm')
            nonlin: Non-linearity type ('tanh', 'relu', 'none')
            comm_encoder: Whether to encode incoming communication
            comm_decoder: Decoder type (0=identity, 1=linear, 2=linear+nonlin)
            skip_connection: Whether to use skip connections from h0
            fully_connected: Use fully-connected model (no weight sharing)
            comm_mode: Communication aggregation mode ('avg', 'sum')
            comm_range: Communication range (0 = unlimited)
            init_std: Standard deviation for weight initialization
            comm_zero_init: Initialize communication weights to zero
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions
        self.num_agents = num_agents
        self.num_hops = num_hops
        self.module_type = module_type
        self.fully_connected = fully_connected
        self.comm_mode = comm_mode
        self.comm_range = comm_range
        
        # Encoder
        self.encoder = Encoder(input_dim, hidden_dim)
        
        # Communication modules (one per hop)
        self.modules_list = nn.ModuleList()
        for i in range(num_hops):
            if module_type == 'mlp':
                module = MLPModule(
                    hidden_dim, hidden_dim,
                    nonlin=nonlin,
                    comm_encoder=comm_encoder if i == 0 else False,
                    comm_decoder=comm_decoder,
                    skip_connection=skip_connection
                )
            elif module_type == 'rnn':
                module = RNNModule(
                    hidden_dim, hidden_dim,
                    nonlin=nonlin,
                    comm_encoder=comm_encoder if i == 0 else False,
                    comm_decoder=comm_decoder,
                    skip_connection=skip_connection
                )
            elif module_type == 'lstm':
                module = LSTMModule(
                    hidden_dim, hidden_dim,
                    nonlin=nonlin,
                    comm_encoder=True,  # LSTM always uses comm_encoder
                    comm_decoder=0,     # LSTM doesn't use comm_decoder
                    skip_connection=skip_connection
                )
            else:
                raise ValueError(f"Unknown module type: {module_type}")
            
            self.modules_list.append(module)
        
        # Decoder (action and baseline heads)
        self.action_head = nn.Linear(hidden_dim, num_actions)
        self.baseline_head = nn.Linear(hidden_dim, 1)
        
        # Initialize weights
        self._initialize_weights(init_std, comm_zero_init)
    
    def _initialize_weights(self, init_std: float, comm_zero_init: bool):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, init_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        if comm_zero_init:
            for module in self.modules_list:
                if module.comm_encoder is not None:
                    nn.init.zeros_(module.comm_encoder.weight)
                    nn.init.zeros_(module.comm_encoder.bias)
                if module.comm_decoder is not None:
                    nn.init.zeros_(module.comm_decoder.weight)
                    nn.init.zeros_(module.comm_decoder.bias)
    
    def forward(
        self,
        input_states: torch.Tensor,
        prev_hidden: Optional[torch.Tensor] = None,
        prev_cell: Optional[torch.Tensor] = None,
        comm_state: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        agent_positions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through CommNet.
        
        Args:
            input_states: [batch * nagents, input_dim] or [batch, nagents, input_dim]
            prev_hidden: [batch * nagents, hidden_dim] previous hidden state
            prev_cell: [batch * nagents, hidden_dim] previous cell state (for LSTM)
            comm_state: [batch * nagents, nagents, hidden_dim] communication state
            active_mask: [batch, nagents] mask for active agents
            agent_positions: [batch, nagents, 2] agent positions for range-based comm
        
        Returns:
            action_logits: [batch * nagents, num_actions]
            baseline: [batch * nagents, 1]
            hidden_state: [batch * nagents, hidden_dim]
            cell_state: [batch * nagents, hidden_dim] (only for LSTM, None otherwise)
            comm_out: [batch * nagents, nagents, hidden_dim] communication output
        """
        batch_size = input_states.shape[0] // self.num_agents if input_states.dim() == 2 else input_states.shape[0]
        
        # Reshape if needed
        if input_states.dim() == 3:
            input_states = input_states.view(-1, self.input_dim)
        
        # Encode input
        h0 = self.encoder(input_states)
        
        # Initialize hidden state if needed
        if prev_hidden is None:
            prev_hidden = torch.zeros_like(h0)
        if self.module_type == 'lstm' and prev_cell is None:
            prev_cell = torch.zeros_like(h0)
        
        # Initialize communication if needed
        if comm_state is None:
            comm_state = torch.zeros(
                batch_size * self.num_agents,
                self.num_agents,
                self.hidden_dim,
                device=input_states.device
            )
        
        # Process through communication hops
        # Start with h0 (encoded input) as the initial hidden state
        h = h0 if prev_hidden is None else prev_hidden
        c = prev_cell if self.module_type == 'lstm' else None
        
        for hop_idx, module in enumerate(self.modules_list):
            # Aggregate incoming communication
            comm_in = self._aggregate_communication(
                comm_state, batch_size, active_mask, agent_positions
            )
            
            # Process through module
            # Each module takes: (input_state, prev_hidden, comm_in, h0_for_skip)
            # For all hops, we use h0 as the "input_state" (it gets encoded again in the module)
            # and h as the previous hidden state
            if self.module_type == 'lstm':
                h, c = module(h0, h, c, comm_in, h0)
            else:
                h = module(
                    h0,  # Input state (will be encoded in module)
                    h,   # Previous hidden state
                    comm_in,
                    h0 if self.skip_connection else None
                )
            
            # Generate communication output
            comm_out = module.decode_comm(h)
            
            # Update communication state for next hop
            comm_state = self._update_comm_state(
                comm_out, batch_size, active_mask, agent_positions
            )
        
        # Decode to actions and baseline
        action_logits = self.action_head(h)
        baseline = self.baseline_head(h)
        
        # Prepare cell state output
        cell_state_out = c if self.module_type == 'lstm' else None
        
        return action_logits, baseline, h, cell_state_out, comm_state
    
    def _aggregate_communication(
        self,
        comm_state: torch.Tensor,
        batch_size: int,
        active_mask: Optional[torch.Tensor],
        agent_positions: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Aggregate incoming communication from other agents.
        
        Implements equation (2) from the paper:
        c^{i+1}_j = 1/(J-1) * sum_{j' != j} h^{i+1}_{j'}
        """
        # comm_state: [batch * nagents, nagents, hidden_dim]
        # Reshape to [batch, nagents, nagents, hidden_dim]
        comm_state = comm_state.view(batch_size, self.num_agents, self.num_agents, self.hidden_dim)
        
        # Create mask to exclude self-communication
        mask = torch.ones(
            batch_size, self.num_agents, self.num_agents,
            device=comm_state.device
        )
        mask = mask - torch.eye(self.num_agents, device=comm_state.device).unsqueeze(0)
        
        # Apply active mask
        if active_mask is not None:
            active_expanded = active_mask.unsqueeze(2).expand_as(mask)
            mask = mask * active_expanded * active_expanded.transpose(1, 2)
        
        # Apply communication range mask
        if self.comm_range > 0 and agent_positions is not None:
            for b in range(batch_size):
                for s in range(self.num_agents):
                    for d in range(self.num_agents):
                        if s != d:
                            pos_s = agent_positions[b, s]
                            pos_d = agent_positions[b, d]
                            dist = torch.max(torch.abs(pos_s - pos_d))
                            if dist > self.comm_range:
                                mask[b, s, d] = 0
        
        # Aggregate (sum or average)
        if self.comm_mode == 'avg':
            # Normalize by number of communicating agents
            num_comm = mask.sum(dim=2, keepdim=True).clamp(min=1)
            mask = mask / num_comm
        
        mask = mask.unsqueeze(-1)
        comm_aggregated = (comm_state * mask).sum(dim=2)  # [batch, nagents, hidden_dim]
        
        # Reshape back to [batch * nagents, hidden_dim]
        comm_aggregated = comm_aggregated.view(batch_size * self.num_agents, self.hidden_dim)
        
        return comm_aggregated
    
    def _update_comm_state(
        self,
        comm_out: torch.Tensor,
        batch_size: int,
        active_mask: Optional[torch.Tensor],
        agent_positions: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Update communication state for broadcasting to other agents.
        
        Args:
            comm_out: [batch * nagents, hidden_dim] communication output from each agent
        Returns:
            comm_state: [batch * nagents, nagents, hidden_dim] communication state
        """
        # Reshape to [batch, nagents, hidden_dim]
        comm_out = comm_out.view(batch_size, self.num_agents, self.hidden_dim)
        
        # Expand to [batch, nagents, nagents, hidden_dim] for broadcasting
        comm_state = comm_out.unsqueeze(1).expand(
            batch_size, self.num_agents, self.num_agents, self.hidden_dim
        )
        
        # Create mask (same as in aggregate)
        mask = torch.ones(
            batch_size, self.num_agents, self.num_agents,
            device=comm_out.device
        )
        mask = mask - torch.eye(self.num_agents, device=comm_out.device).unsqueeze(0)
        
        if active_mask is not None:
            active_expanded = active_mask.unsqueeze(2).expand_as(mask)
            mask = mask * active_expanded * active_expanded.transpose(1, 2)
        
        if self.comm_range > 0 and agent_positions is not None:
            for b in range(batch_size):
                for s in range(self.num_agents):
                    for d in range(self.num_agents):
                        if s != d:
                            pos_s = agent_positions[b, s]
                            pos_d = agent_positions[b, d]
                            dist = torch.max(torch.abs(pos_s - pos_d))
                            if dist > self.comm_range:
                                mask[b, s, d] = 0
        
        mask = mask.unsqueeze(-1)
        comm_state = comm_state * mask
        
        # Reshape to [batch * nagents, nagents, hidden_dim]
        comm_state = comm_state.view(batch_size * self.num_agents, self.num_agents, self.hidden_dim)
        
        return comm_state

