# SafeRL-MATLAB

A MATLAB implementation of Safe Reinforcement Learning for Constrained Markov Decision Processes (CMDPs), similar to OpenAI's Safety Gym. This repository provides tools and extensions for training RL agents with safety constraints using MATLAB's Reinforcement Learning Toolbox.

## Overview

This repository implements constrained reinforcement learning algorithms that ensure agent safety during training and deployment. The main approach uses Lagrangian methods to balance reward maximization with constraint satisfaction, making it suitable for safety-critical applications.

### Key Features

- **Constrained RL Training**: Implementation of constrained policy optimization using Lagrange multipliers
- **Cost-Aware Environment**: Extended Simulink environment supporting both reward and cost signals
- **Dual Critic Architecture**: Separate critics for reward and cost estimation
- **Custom Replay Memory**: Enhanced replay buffer with cost information
- **Real-time Monitoring**: Training curve plotter with constraint violation tracking
- **Multi-Version Support**: Compatible with MATLAB R2023a and R2024b

## Repository Structure

```
SafeRL-MATLAB/
├── R2023a/                          # MATLAB R2023a compatible files
│   ├── AbstractInternalReplayMemoryCost.m
│   ├── batchExperienceCostArray.m
│   ├── InMemoryReplayCost.m
│   ├── policyProcessExperienceCost_init.m
│   ├── PolicyProcessExperienceCost.m
│   ├── rlReplayMemoryCost.m
│   └── rlSimulinkEnvCost.m
├── R2024b/                          # MATLAB R2024b compatible files
│   └── [same files as R2023a with version-specific updates]
├── scripts/
│   ├── tank_rl_constrained.m       # Main training script
│   └── RLTrainingCurvePlotter.m    # Training visualization
├── Simulink/
│   ├── rllib_extension.slx         # Simulink environment model
│   └── rllib_extension_24b.slx     # R2024b version
└── README.md
```

## Algorithm Details

### Constrained MDP Formulation

The implementation solves Constrained MDPs where the agent must:
1. Maximize expected cumulative reward: `E[∑ᵗ γᵗ rₜ]`
2. Satisfy safety constraints: `E[∑ᵗ γᵗ cₜ] ≤ d`

Where:
- `rₜ` is the reward at time `t`
- `cₜ` is the cost at time `t` 
- `γ` is the discount factor
- `d` is the cost threshold

### Lagrangian Approach

The algorithm uses the Lagrangian method to convert the constrained optimization into an unconstrained one:

```
L(θ, λ) = E[∑ᵗ γᵗ rₜ] - λ(E[∑ᵗ γᵗ cₜ] - d)
```

The Lagrange multiplier `λ` is updated using:
```
λₖ₊₁ = max(0, λₖ + α(E[∑ᵗ γᵗ cₜ] - d))
```

### Network Architecture (example)

**Actor Network**: Deterministic policy with:
- Input: State observations
- Hidden layers: 128 -> 256 units with ReLU activation
- Output: Continuous actions with tanh activation and scaling

**Dual Critic Networks**:
- **Reward Critic**: Estimates Q-values for reward maximization
- **Cost Critic**: Estimates Q-values for constraint evaluation
- Both use state-action concatenation with 256 -> 128 units

## Getting Started

### Prerequisites

- MATLAB R2023a or R2024b
- Reinforcement Learning Toolbox
- Deep Learning Toolbox
- Simulink (for environment simulation)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/nicolapiccinelli/SafeRL-MATLAB.git
cd SafeRL-MATLAB
```

2. Add the appropriate version folder to your MATLAB path:
```matlab
% For R2023a
addpath('R2023a')

% For R2024b  
addpath('R2024b')

% Add scripts folder
addpath('scripts')
```

### Basic Usage

1. **Configure Environment Parameters**:
```matlab
% Set up basic parameters
numObservations = 4;        % State space dimension
ForceRange = 10;           % Action space range
Ts = 0.1;                  % Sample time
maxEpisodes = 1000;        % Training episodes
maxSteps = 500;            % Steps per episode
use_constrained = true;    % Enable safety constraints
Tmin = -5;                 % Cost threshold (d = -Tmin)
load_existing = false;     % Create new networks
```

2. **Set up observation and action specifications**:
```matlab
obsInfo = rlNumericSpec([numObservations 1]);
actInfo = rlNumericSpec([1 1], 'LowerLimit', -ForceRange, 'UpperLimit', ForceRange);
```

3. **Run the training script**:
```matlab
run('tank_rl_constrained.m')
```

### Key Configuration Options

- **`use_constrained`**: Enable/disable safety constraints
- **`Tmin`**: Cost threshold (negative value, constraint is `E[cost] ≤ -Tmin`)
- **`processExpData.K`**: Lagrange multiplier learning rate (default: 1e-3)
- **Learning rates**: Actor and critic learning rates (default: 5e-4)
- **`MiniBatchSize`**: Replay buffer batch size (default: 256)

## Core Components

### 1. rlSimulinkEnvCost
Extended Simulink environment that supports cost signals alongside rewards:
```matlab
env = rlSimulinkEnvCost(mdl, [mdl,'/RL Agent with Cost']);
```

### 2. rlReplayMemoryCost  
Enhanced replay memory buffer that stores experiences with cost information:
```matlab
replayMemory = rlReplayMemoryCost(obsInfo, actInfo, 1e5);
```

### 3. PolicyProcessExperienceCost
Custom experience processor for handling cost-augmented experiences in Simulink blocks.

### 4. RLTrainingCurvePlotter
Real-time visualization tool showing:
- Average reward per step
- Cumulative reward  
- Q-value estimates (Q₀)
- Cost estimates (C₀)
- Constraint violation indicators

## Training Process

The training loop implements the following steps:

1. **Experience Collection**: Agent interacts with environment collecting (s, a, r, c, s') tuples
2. **Replay Buffer**: Experiences stored in cost-aware replay memory  
3. **Network Updates**:
   - Update reward critic using TD learning
   - Update cost critic using TD learning  
   - Update Lagrange multiplier based on constraint violations
   - Update actor using modified policy gradient with Lagrangian objective
4. **Target Network Updates**: Soft updates for stability

### Lagrange Multiplier Update

The constraint satisfaction is monitored through:
```matlab
processExpData.CurrLambda = max(0, ...
    processExpData.CurrLambda + processExpData.K * (mean(targetqCost) - processExpData.d));
```

When `λ > 0`, constraints are being violated and the agent prioritizes safety over reward.

## Monitoring Training

The training plotter displays:
- **Blue line**: Reward metrics (average reward per step, cumulative reward)
- **Orange line**: Q₀ estimates (initial state value)  
- **Red line**: C₀ estimates (initial state cost)

Safe training is indicated by:
- Increasing reward trends
- Cost estimates staying below threshold
- Minimal "Lambda not null" warnings

## Customization

### Custom Environments

1. Modify the Simulink model in `Simulink/` folder
2. Ensure your environment outputs both reward and cost signals
3. Update observation/action specifications in the main script

### Network Architecture

Modify the network definitions in `tank_rl_constrained.m`:
```matlab
% Customize actor network
actorNetwork = [
    featureInputLayer(numObservations, 'Normalization', 'none', 'Name', 'observation')
    fullyConnectedLayer(256, 'Name', 'ActorFC1')  % Larger hidden layer
    reluLayer('Name', 'ActorRelu1')
    % ... add more layers
];
```

### Constraint Parameters

Adjust safety parameters:
```matlab
processExpData.K = 5e-3;        % Faster constraint adaptation
processExpData.d = -2;          % Stricter cost threshold  
```

## Troubleshooting

### Common Issues

1. **"Lambda not null" warnings**: Indicates constraint violations
   - Solution: Adjust cost threshold or reduce learning rates

2. **Training instability**: 
   - Solution: Reduce learning rates or increase target network smoothing

3. **Memory issues with large replay buffers**:
   - Solution: Reduce replay buffer size or adjust `maxListSizeGB`

### Performance Tips

- Use GPU acceleration: Set `"UseDevice","gpu"` in network definitions
- Adjust update frequency: Modify `N` parameter in `processExperienceFcn`
- Tune exploration noise: Adjust `StandardDeviation` and `VarianceDecayRate`

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality  
4. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{saferl_matlab,
  title={SafeRL-MATLAB: Safe Reinforcement Learning for Constrained MDPs},
  author={Nicola Piccinelli},
  year={2024},
  url={https://github.com/nicolapiccinelli/SafeRL-MATLAB}
}
```
