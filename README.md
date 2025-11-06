# CommNet: Learning Multiagent Communication with Backpropagation

A modern VibeCoded PyTorch implementation of the CommNet paper by Sukhbaatar et al. (NIPS 2016).

## Overview

CommNet enables multiple agents to learn to communicate with each other through continuous vector messages to solve cooperative tasks. The communication protocol is learned end-to-end via backpropagation, making it suitable for both supervised learning and reinforcement learning settings.

**Paper**: [Learning Multiagent Communication with Backpropagation](https://arxiv.org/abs/1605.07736)

## Key Features

- ✅ Modern PyTorch implementation
- ✅ Support for MLP, RNN, and LSTM modules
- ✅ Policy gradient training with baseline
- ✅ Flexible communication mechanisms (broadcast, local, etc.)
- ✅ Easy to extend for new tasks
- ✅ Clean, well-documented code

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Lever Pulling Task

The simplest example is the lever pulling task where agents must coordinate to pull different levers:

```bash
python examples/lever_pulling.py
```

This will train a CommNet model using reinforcement learning. The model learns to communicate agent identities so that each agent selects a different lever.

## Architecture

The CommNet architecture consists of:

1. **Encoder**: Converts agent state-view to hidden representation `h^0_j = r(s_j)`
2. **Communication Steps**: Iteratively update hidden states and aggregate communication:
   - `h^{i+1}_j = f_i(h^i_j, c^i_j)` (1)
   - `c^{i+1}_j = 1/(J-1) * sum_{j' != j} h^{i+1}_{j'}` (2)
3. **Decoder**: Outputs action distribution and baseline value

### Key Equations

- **Hidden state update**: Each agent processes its hidden state and incoming communication
- **Communication aggregation**: Each agent receives the average of other agents' hidden states
- **Action selection**: Final hidden state is decoded to action probabilities

## Usage

### Basic Model Creation

```python
from commnet import CommNet

model = CommNet(
    input_dim=100,          # Dimension of agent state-view
    hidden_dim=50,          # Hidden state size
    num_actions=6,         # Number of actions per agent
    num_agents=5,           # Number of agents
    num_hops=2,             # Number of communication steps
    module_type='mlp',      # 'mlp', 'rnn', or 'lstm'
    nonlin='tanh',          # 'tanh', 'relu', or 'none'
    comm_encoder=False,     # Encode incoming communication
    comm_decoder=1,         # Decode outgoing communication (0=id, 1=linear, 2=linear+nonlin)
    skip_connection=True,   # Use skip connections from h0
    comm_mode='avg',        # Communication aggregation: 'avg' or 'sum'
)
```

### Training with Policy Gradient

```python
from commnet import CommNetTrainer
import torch.optim as optim

optimizer = optim.Adam(model.parameters(), lr=0.003)
trainer = CommNetTrainer(
    model=model,
    optimizer=optimizer,
    device=torch.device('cuda'),
    alpha=0.03,             # Baseline loss coefficient
    reward_mult=1.0,        # Reward multiplier
)

# Training loop
for epoch in range(num_epochs):
    # Collect episode data
    states = [...]  # List of state tensors
    actions = [...]  # List of action tensors
    rewards = [...]  # List of reward tensors
    active_masks = [...]  # List of active agent masks
    
    # Train step
    stats = trainer.train_step(states, actions, rewards, active_masks)
    print(f"Loss: {stats['total_loss']:.4f}, Reward: {stats['avg_reward']:.4f}")
```

## Model Parameters

### Core Parameters

- `input_dim`: Dimension of agent state-view
- `hidden_dim`: Size of hidden state vector (default: 50)
- `num_actions`: Number of possible actions per agent
- `num_agents`: Number of agents (can vary at runtime)
- `num_hops`: Number of communication steps per action (default: 1)

### Module Types

- `module_type`: Type of processing module
  - `'mlp'`: Multi-layer perceptron (feedforward)
  - `'rnn'`: Recurrent neural network
  - `'lstm'`: Long short-term memory

### Communication Options

- `comm_encoder`: Whether to encode incoming communication (default: False)
- `comm_decoder`: Decoder type for outgoing communication
  - `0`: Identity (direct broadcast)
  - `1`: Linear transformation
  - `2`: Linear + non-linearity
- `comm_mode`: Aggregation mode (`'avg'` or `'sum'`)
- `comm_range`: Communication range (0 = unlimited, default: 0)
- `skip_connection`: Use skip connections from initial encoding (default: False)

### Training Parameters

- `alpha`: Baseline loss coefficient (default: 0.03)
- `reward_mult`: Reward multiplier (default: 1.0)
- `max_grad_norm`: Maximum gradient norm for clipping (default: 0.0)
- `clip_grad`: Per-parameter gradient clipping (default: 0.0)
- `cooperative`: Whether agents share rewards (default: True)

## Tasks

### Lever Pulling

Simple coordination task where agents must select different levers. Demonstrates basic communication learning.

**Expected Results** (from paper):
- Independent controller: ~0.59
- CommNet (supervised): ~0.99
- CommNet (RL): ~0.94

### Traffic Junction

Cars must navigate through a junction without colliding. Requires spatial coordination.

### Combat

Multi-agent combat where agents must coordinate attacks against enemy bots.

## Implementation Details

### Communication Mechanism

The model implements broadcast communication where:
1. Each agent generates a communication vector from its hidden state
2. Communication vectors are aggregated (averaged) across agents
3. Each agent receives the aggregated communication from others
4. Communication is excluded from self (no self-talk)

### Training

The training uses policy gradient with a learned baseline:
- **Policy gradient**: Maximizes expected reward
- **Baseline**: Reduces variance by learning value function
- **Loss**: `L = -log π(a|s) * (R - b(s)) + α * (R - b(s))²`

Where:
- `π(a|s)` is the action probability
- `R` is the cumulative reward
- `b(s)` is the baseline value
- `α` is the baseline loss coefficient

## Differences from Original Implementation

This PyTorch implementation maintains the core architecture while modernizing:

1. **Cleaner API**: More intuitive model and trainer interfaces
2. **Better Documentation**: Comprehensive docstrings and examples
3. **Modern PyTorch**: Uses latest PyTorch features and best practices
4. **Easier Extension**: Modular design makes it easy to add new tasks
5. **Type Hints**: Full type annotations for better IDE support

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@inproceedings{sukhbaatar2016learning,
  title={Learning Multiagent Communication with Backpropagation},
  author={Sukhbaatar, Sainbayar and Szlam, Arthur and Fergus, Rob},
  booktitle={Advances in Neural Information Processing Systems},
  year={2016}
}
```

## License

This implementation is provided for research purposes. Please refer to the original repository for license information.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Acknowledgments

This is a PyTorch reimplementation of the original Lua/Torch code. Thanks to the original authors for the excellent paper and codebase.

