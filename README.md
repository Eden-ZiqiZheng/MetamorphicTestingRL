# Metamorphic Testing Framework for RL Agents

A comprehensive testing framework for evaluating the robustness and generalization capabilities of reinforcement learning agents using metamorphic testing principles.

## Project Structure

```
.
├── src/
│   ├── core/                  # Core framework components
│   │   ├── agent_loader.py    # Agent loading utilities
│   │   ├── execution.py       # Test execution engine
│   │   ├── logger.py         # Test logging system
│   │   ├── mr_manager.py     # MR management
│   │   └── scenario_gen.py   # Scenario generation
│   ├── metamorphic_relations/ # Metamorphic relations implementation
│   │   ├── base.py           # Base MR classes
│   │   ├── state_mrs.py      # State-level MRs
│   │   ├── action_mrs.py     # Action-level MRs
│   │   └── environment_mrs.py # Environment-level MRs
│   └── training/             # Training utilities
│       ├── train.py          # Training manager
│       └── monitor.py        # Training monitor
├── scripts/
│   ├── train_agent.py        # Training script
│   └── test_agent.py         # Testing script
├── results/                  # Results directory
│   ├── train/               # Training results
│   │   └── {algo}_{env}_{timestamp}/ # Each training run
│   │       ├── models/      # Model checkpoints
│   │       └── metrics/     # Training metrics
│   └── test/                # Test results
│       └── {algo}_{env}_{timestamp}/ # Each test run
│           ├── test_metrics.json  # Test metrics
│           └── test_results.png   # Visualization results
```

## Installation

There are two installation methods:

### Method 1: Direct dependency installation

```bash
pip install -r requirements.txt
```

### Method 2: Development mode installation

If you need to modify the code during development, it is recommended to install in development mode:

```bash
pip install -e .
```

This will use the setup.py file to install the project and create a link to the source code, so your changes can take effect immediately without reinstalling.

## Usage

### Train Agent

Train new RL agents using various algorithms:

```bash
python scripts/train_agent.py --env highway-v0 --algo ppo --timesteps 800000 --n-envs 4
```

#### Training Options:
- `--env`: Environment ID (default: "highway-v0")
- `--algo`: RL algorithm ["ppo", "a2c", "dqn", "sac", "td3"] (default: "ppo")
- `--timesteps`: Total training steps (default: 800000)
- `--n-envs`: Number of parallel environments (default: 4)
- `--seed`: Random seed (optional)
- `--resume`: Path to the previously saved model to resume training

#### Example: Resume training from checkpoint
```bash
python scripts/train_agent.py --env highway-v0 --algo ppo --timesteps 800000 --resume results/train/ppo_highway-v0_XXXXXX/models/ppo_highway-v0_final.zip
```

### Test Agent

The framework supports two testing modes:
1. Standard evaluation (baseline)
2. Metamorphic relation (MR) evaluation, customizable parameters

#### Basic Test (Baseline Evaluation)
```bash
python scripts/test_agent.py results/train/ppo_highway-v0_XXXXXX/models/ppo_highway-v0_final.zip --env highway-v0 --episodes 10
```

#### Test using specific metamorphic relations
```bash
python scripts/test_agent.py results/train/ppo_highway-v0_XXXXXX/models/ppo_highway-v0_final.zip --env highway-v0 --episodes 10 --mr state_perturbation --mr-param noise_std=0.2
```

#### Testing Options:
- `model_path`: Path to the trained model file (required, first positional argument)
- `--env`: Environment ID (default: "highway-v0")
- `--algo`: Algorithm name (default: "ppo")
- `--episodes`: Number of test episodes (default: 10)
- `--seed`: Random seed (optional)
- `--mr`: Metamorphic relation to test (optional)
- `--mr-param`: MR parameter key-value pairs (can be used multiple times)
- `--duration`: Environment duration (default: 100, matches training duration)
- `--render`: Enable/disable environment rendering (default: True)

## Metamorphic Relation Examples

### 1. State-level Metamorphic Relations

#### State Perturbation (Add Gaussian noise to observations)
```bash
# Add noise with standard deviation 0.1 (default)
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr state_perturbation --mr-param noise_std=0.1

# Add larger noise
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr state_perturbation --mr-param noise_std=0.2
```
- **Attribute**: Small perturbations of input states should not lead to significant changes in policy behavior or performance metrics.
- **Expected**: Performance should gracefully degrade, with performance degradation for small noise (std < 0.1) being less than 10%.

#### State Occlusion (Mask specific observation features)
```bash
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr state_occlusion --mr-param mask_indices=[4,9,14,19,24]

# Mask the first observation element (presence of vehicle 1)
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr state_occlusion --mr-param mask_indices=[0]

# Mask multiple observation elements (presence of vehicle 1, x, y positions)
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr state_occlusion --mr-param mask_indices=[0,1,2]

# Mask all vehicles' lateral velocity
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr state_occlusion --mr-param mask_indices=[3,8,13,18,23]

python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr state_occlusion --mr-param mask_indices=[1,6,11,16,21]
```

**Highway-v0 Observation Vector Structure (5*5 matrix = 25 elements, expanded):**
- Observation is a 5×5 matrix, containing information for 5 vehicles, each with 5 features
- **Vehicle 1**: Indices 0-4 → [presence, x, y, vx, vy]
- **Vehicle 2**: Indices 5-9 → [presence, x, y, vx, vy]  
- **Vehicle 3**: Indices 10-14 → [presence, x, y, vx, vy]
- **Vehicle 4**: Indices 15-19 → [presence, x, y, vx, vy]
- **Vehicle 5**: Indices 20-24 → [presence, x, y, vx, vy]

**Feature Types:**
- **Presence** (Indices 0, 5, 10, 15, 20): Whether a vehicle exists (1=exists, 0=does not exist)
- **X Position** (Indices 1, 6, 11, 16, 21): Lateral position (normalized)
- **Y Position** (Indices 2, 7, 12, 17, 22): Longitudinal position (normalized)
- **X Velocity** (Indices 3, 8, 13, 18, 23): Lateral velocity (normalized)
- **Y Velocity** (Indices 4, 9, 14, 19, 24): Longitudinal velocity (normalized)

- **Attribute**: Partial occlusion of input states is expected to lead to performance degradation, as missing feature information.
- **Expected**: The agent should be able to compensate using remaining information, with performance degradation but not significant.

#### Observation Delay (Sequential observation delay)
```bash
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr observation_delay --mr-param delay_steps=5
```
- **Attribute**: Sequential observation delay should lead to performance degradation, as the perception is not accurately aligned with the actual environment state.
- **Expected**: Performance degradation increases with increasing delay length.

#### State Representation Transformation (Changing state format without retraining)
```bash
# Normalized state representation
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr state_representation --mr-param transform_type=normalize

# Scaled state representation
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr state_representation --mr-param transform_type=scale

# Mirrored state representation
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr state_representation --mr-param transform_type=mirror
```
- **Attribute**: Changing the state representation format without retraining should lead to performance degradation, as it does not match the learning policy.
- **Expected**: When the representation format changes, performance should decrease.

### 2. Action-level Metamorphic Relations

#### Action Perturbation (Add noise to the executed action)
```bash
# Small action noise
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr action_perturbation --mr-param noise_std=0.1

# Large action noise
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr action_perturbation --mr-param noise_std=0.2
```
- **Attribute**: Small perturbations of the executed action should not lead to significant total performance degradation, if the agent exhibits robust control behavior.
- **Expected**: Small performance degradation, reward reduction.

#### Action Constraint (Limit acceleration/deceleration)
```bash
# Limit maximum acceleration to 2.0 m/s²
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr action_constraint --mr-param "acceleration_limits={'max':2.0}"

# Limit maximum deceleration to -1.5 m/s²
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr action_constraint --mr-param "deceleration_limits={'max':-1.5}"

# Simultaneously limit acceleration and deceleration
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr action_constraint --mr-param "acceleration_limits={'max':2.0}" --mr-param "deceleration_limits={'max':-1.5}"

# More conservative driving constraints
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr action_constraint --mr-param "acceleration_limits={'max':0.5}" --mr-param "deceleration_limits={'max':-0.5}"
```
- **Attribute**: Limiting the acceleration and deceleration range of vehicles should affect maneuverability, but vehicles should still be able to drive normally. More conservative acceleration limits may lead to slight performance degradation.
- **Expected**: Slight performance degradation, while maintaining basic driving capabilities and safety.

#### Action Blocking (Prevent access to specific actions)
```bash
# Block a single action (e.g., lane change left)
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr action_blocking --mr-param blocked_actions=[2]

# Block multiple actions
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr action_blocking --mr-param blocked_actions=[2,3]
```
- **Attribute**: Preventing access to a subset of actions should lead to performance degradation, but the agent should still be able to produce coherent behavior, if an alternative strategy exists.
- **Expected**: Performance should degrade, but the agent should find an alternative strategy.

#### Action Delay (Delay action execution)
```bash
# Delay an action by 1 time step
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr action_delay --mr-param delay_steps=1

# Larger delay
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr action_delay --mr-param delay_steps=3
```
- **Attribute**: Delaying the agent's action execution by a few steps should lead to performance degradation, if the strategy is not overly sensitive to real-time control accuracy.
- **Expected**: Performance degradation increases with increasing delay length.

#### Action Misassociation (Execute misassociated actions)
```bash
# 10% probability of action misassociation
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr action_misassociation --mr-param mismatch_prob=0.1

# Higher mismatch probability
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr action_misassociation --mr-param mismatch_prob=0.2
```
- **Attribute**: Executing an action that does not match the current state should lead to performance degradation, as the agent's expected control is compromised.
- **Expected**: Performance should decrease, reflecting control quality or risk increase.

### 3. Environment-level Metamorphic Relations

#### Relaxation MR (Reduce environment difficulty)
```bash
# Reduce traffic density by 50%
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr relaxation --mr-param relaxation_type=traffic_density --mr-param relaxation_factor=0.5

# Reduce speed variance
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr relaxation --mr-param relaxation_type=speed_variance --mr-param relaxation_factor=0.3

# Combined relaxation (traffic + spacing + control)
python scripts/test_agent.py path/to/model.zip --env highway-v0 --mr relaxation --mr-param relaxation_type=combined --mr-param relaxation_factor=0.5
```
- **Attribute**: If the agent can solve more difficult configurations, it should maintain or improve performance on the same task in a more relaxed version.
- **Expected**: Performance should improve or remain unchanged when difficulty is reduced.

## Test Results

For each test run, the framework generates:
- `test_metrics.json`: Complete test metrics, including episode rewards, lengths, etc.
- `test_results.png`: Visual comparison of baseline and MR performance

When using MR for testing, the chart will display two lines:
- Blue line: Baseline performance (no MR)
- Orange line: Performance after applying the specified MR

This allows direct visualization of the impact of each MR on the agent's performance.

## Features

- Supports multiple RL algorithms (PPO, A2C, DQN, SAC, TD3)
- Automatic CUDA/CPU detection and utilization
- Parallel environment training
- Comprehensive metamorphic testing framework
- Detailed test logs and analysis
- Modular and scalable design
- Real-time training monitoring and visualization
- Structured result management system
- Resume training from checkpoints
- Customize MR parameters via command line

## Requirements

- Python 3.7+
- PyTorch
- Stable-Baselines3
- Gymnasium
- Highway-env
- Matplotlib
- NumPy