import os
import argparse
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from src.core import TestFramework, ScenarioConfig
from src.metamorphic_relations import (
    StatePerturbationMR,
    StateOcclusionMR,
    ObservationDelayMR,
    StateRepresentationMR,
    ActionPerturbationMR,
    ActionConstraintMR,
    ActionBlockingMR,
    ActionDelayMR,
    ActionMisassociationMR,
    RelaxationMR
)
from src.training.train import TrainingManager

# Mapping CLI MR names to MR classes
MR_CLASS_MAPPING = {
    # State-level MRs
    "state_perturbation": StatePerturbationMR,
    "state_occlusion": StateOcclusionMR,
    "observation_delay": ObservationDelayMR,
    "state_representation": StateRepresentationMR,
    
    # Action-level MRs
    "action_perturbation": ActionPerturbationMR,
    "action_constraint": ActionConstraintMR,
    "action_blocking": ActionBlockingMR,
    "action_delay": ActionDelayMR,
    "action_misassociation": ActionMisassociationMR,
    
    # Environment-level MRs
    "relaxation": RelaxationMR
}

# Helper utilities for MR selection/instantiation
# -------------------------------------------------------------

def _smart_cast(value: str):
    import json

    try:
        return json.loads(value.replace("'", '"'))
    except Exception:
        pass

    if value.isdigit():
        return int(value)
    try:
        return float(value)
    except ValueError:
        pass

    return value


def build_mr_instance(mr_name: str, param_pairs: List[str]):
    """Create an MR instance from CLI name and key=value pairs."""
    mr_key = mr_name.lower()
    if mr_key not in MR_CLASS_MAPPING:
        raise ValueError(f"Unknown MR '{mr_name}'. Available: {list(MR_CLASS_MAPPING.keys())}")

    mr_cls = MR_CLASS_MAPPING[mr_key]

    kwargs = {}
    for pair in param_pairs:
        if "=" not in pair:
            raise ValueError(f"Invalid --mr-param '{pair}'. Expected key=value format.")
        k, v = pair.split("=", 1)
        kwargs[k] = _smart_cast(v)

    try:
        return mr_cls(**kwargs)
    except TypeError as e:
        raise ValueError(f"Failed to instantiate {mr_cls.__name__} with params {kwargs}: {e}")


def setup_metamorphic_relations(framework: TestFramework):
    """
    Setup all metamorphic relations for testing
    
    Args:
        framework: Test framework instance
    """
    # State-level relations
    framework.add_mr(StatePerturbationMR(noise_std=0.1))
    framework.add_mr(StateOcclusionMR(mask_indices=[0]))
    framework.add_mr(ObservationDelayMR(delay_steps=2))
    framework.add_mr(StateRepresentationMR(transform_type="normalize"))
    
    # Action-level relations
    framework.add_mr(ActionPerturbationMR(noise_std=0.1))
    framework.add_mr(ActionConstraintMR(acceleration_limits={'max': 2.0}, deceleration_limits={'max': -1.5}))
    framework.add_mr(ActionBlockingMR(blocked_actions=[2]))  # Block lane change left
    framework.add_mr(ActionDelayMR(delay_steps=1))
    framework.add_mr(ActionMisassociationMR(mismatch_prob=0.1))
    
    # Environment-level relations
    framework.add_mr(RelaxationMR(relaxation_type="combined", relaxation_factor=0.5))


def test_rl_agent(
    model_path: str,
    env_id: str = "highway-v0",
    n_episodes: int = 5,
    vehicles_count: int = 50,
    lanes_count: int = 4,
    duration: int = 100
) -> Dict[str, Tuple[bool, str]]:
    """
    Test a trained RL agent using metamorphic testing
    
    Args:
        model_path: Path to trained model file
        env_id: Environment ID
        n_episodes: Number of episodes per test
        vehicles_count: Number of vehicles in the environment
        lanes_count: Number of lanes
        duration: Maximum episode duration
        
    Returns:
        Dictionary mapping MR names to (success, explanation) tuples
    """
    # Initialize test framework
    framework = TestFramework()
    
    # Load agent
    framework.load_agent(model_path)
    
    # Setup metamorphic relations
    setup_metamorphic_relations(framework)
    
    # Configure test scenario
    config = ScenarioConfig(
        env_id=env_id,
        vehicles_count=vehicles_count,
        lanes_count=lanes_count,
        duration=duration
    )
    
    # Run tests
    print("\nRunning metamorphic tests...")
    results = framework.run_tests(config, n_episodes=n_episodes)
    
    return results


def setup_test_directories(base_dir: str, env_id: str, algo: str) -> str:
    """Setup directory structure for test results"""
    # Create timestamp for unique test run identification
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create test directory
    test_dir = os.path.join(base_dir, "test", f"{algo}_{env_id}_{timestamp}")
    os.makedirs(test_dir, exist_ok=True)
    
    return test_dir


def evaluate_agent(
    model_path: str,
    env_id: str,
    n_episodes: int = 10,
    seed: int = None,
    mr_instance=None,
    duration: int = 100,
    render: bool = True
) -> dict:
    """
    Evaluate a trained agent
    
    Args:
        model_path: Path to the trained model
        env_id: Environment ID
        n_episodes: Number of episodes to evaluate
        seed: Random seed
        mr_instance: MR instance to apply to the environment
        duration: Environment duration (simulation steps)
        render: Whether to render the environment
    
    Returns:
        Dictionary containing evaluation metrics
    """
    # Load the trained model
    model = PPO.load(model_path)
    
    # Create environment with rendering based on parameter
    render_mode = "human" if render else None
    env = gym.make(env_id, render_mode=render_mode)
    if seed is not None:
        env.seed(seed)
    
    # Configure environment exactly as in training for consistent testing
    config = {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 5,  # Fixed: use consistent vehicles_count
            "features": ["presence", "x", "y", "vx", "vy"],
            "absolute": True
        },
        "action": {
            "type": "DiscreteMetaAction",
        },
        "lanes_count": 4,
        "vehicles_count": 50,
        "duration": duration,
        "initial_spacing": 2,
        # Explicit reward configuration matching training
        "collision_reward": -1,
        "reward_speed_range": [20, 30],
        "high_speed_reward": 1.5,
        "right_lane_reward": 0.1,
        "lane_change_reward": 0,
        "normalize_reward": True,
        "simulation_frequency": 15,
        "policy_frequency": 15,
        "other_vehicles_type": "highway_env.vehicle.behavior.IDMVehicle",
        "screen_width": 600,  # [px]
        "screen_height": 150,  # [px]
        "centering_position": [0.3, 0.5],
        "scaling": 5.5,
        "show_trajectories": False,
        "render_agent": True,
        "offscreen_rendering": not render  # Enable offscreen rendering only when not rendering to screen
    }
    
    unwrapped = env.unwrapped
    unwrapped.configure(config)
    
    # Print environment configuration for debugging (after configuration)
    if hasattr(unwrapped, "config"):
        print(f"Environment config: duration={unwrapped.config.get('duration')}, "
              f"simulation_frequency={unwrapped.config.get('simulation_frequency')}, "
              f"policy_frequency={unwrapped.config.get('policy_frequency')}, "
              f"vehicles_count={unwrapped.config.get('vehicles_count')}, "
              f"normalize_reward={unwrapped.config.get('normalize_reward')}")
    
    # Apply MR wrapper if provided
    if mr_instance is not None:
        env = mr_instance.apply_to_env(env)
    
    # Run evaluation episodes
    rewards = []
    lengths = []
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        
        # Render initial state if enabled
        if render:
            env.render()
            
        done = False
        truncated = False
        episode_reward = 0
        episode_length = 0
        
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            
            # Render if enabled
            if render:
                env.render()
            
            episode_reward += reward
            episode_length += 1

            # Custom early-stop criterion: agent becomes nearly stationary
            current_speed = None
            if "speed" in info:
                current_speed = info["speed"]
            elif hasattr(env, "vehicle") and env.vehicle is not None:
                current_speed = getattr(env.vehicle, "speed", None)
            elif hasattr(env.unwrapped, "vehicle") and env.unwrapped.vehicle is not None:
                current_speed = getattr(env.unwrapped.vehicle, "speed", None)

            # Enhanced collision detection
            collision_occurred = False
            
            # Method 1: Check collision flags in info dictionary
            if isinstance(info, dict):
                if "collision" in info and info["collision"]:
                    collision_occurred = True
                # highway-env may use different keys for collision
                elif "crashed" in info and info["crashed"]:
                    collision_occurred = True
            
            # Method 2: Check collision via environment attributes
            if not collision_occurred:
                try:
                    # Access original environment to bypass wrappers
                    unwrapped = env.unwrapped
                    
                    # Check vehicle attributes
                    if hasattr(unwrapped, "vehicle") and unwrapped.vehicle:
                        # Check if vehicle has crashed
                        if hasattr(unwrapped.vehicle, "crashed") and unwrapped.vehicle.crashed:
                            collision_occurred = True
                        
                        # Some highway-env versions may use different attribute names
                        elif hasattr(unwrapped.vehicle, "crashed") and unwrapped.vehicle.crashed:
                            collision_occurred = True
                    

                except (AttributeError, Exception) as e:
                    print(f"Warning when checking collision: {e}")
            
            # End episode immediately if collision detected
            if collision_occurred:
                print_prefix = f"[MR] " if mr_instance is not None else ""
                print(f"{print_prefix}Collision detected at step {episode_length}! Speed: {current_speed:.2f} m/s")
                done = True

            # We no longer stop based on low speed (removed min-speed check)
        
        rewards.append(episode_reward)
        lengths.append(episode_length)
        print_prefix = f"[MR] " if mr_instance is not None else ""
        print(f"{print_prefix}Episode {episode + 1}: reward={episode_reward:.2f}, length={episode_length}")
    
    # Calculate statistics
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    mean_length = np.mean(lengths)
    std_length = np.std(lengths)
    
    # Explicitly close the environment to clean up rendering
    try:
        env.close()
    except:
        pass
    
    return {
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "mean_length": mean_length,
        "std_length": std_length,
        "all_rewards": rewards,
        "all_lengths": lengths
    }


def save_results(baseline_results: dict, save_dir: str, mr_name: Optional[str] = None, mr_results: Optional[dict] = None):
    """Save evaluation results.
    If mr_results provided, save two separate plots: line plot and bar chart.
    If only baseline, save only line plot.
    """
    import json
    import matplotlib.pyplot as plt
    
    # Combine results and save to JSON
    metrics = {"baseline": baseline_results}
    if mr_name and mr_results is not None:
        metrics[mr_name] = mr_results
    metrics_path = os.path.join(save_dir, "test_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    if mr_name and mr_results is not None:
        # When MR testing: Create two separate plots
        
        # Plot 1: Episode rewards over time
        plt.figure(figsize=(10, 6))
        plt.plot(baseline_results["all_rewards"], 'b-', linewidth=2, label="Baseline")
        plt.axhline(y=baseline_results["mean_reward"], color='b', linestyle='--', alpha=0.4)
        plt.plot(mr_results["all_rewards"], 'orange', linewidth=2, label=f"{mr_name} MR")
        plt.axhline(y=mr_results["mean_reward"], color='orange', linestyle='--', alpha=0.4)
        
        plt.title("Test Episode Rewards", fontsize=14)
        plt.xlabel("Episode", fontsize=12)
        plt.ylabel("Reward", fontsize=12)
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "episode_rewards.png"))
        plt.close()
        
        # Plot 2: Bar chart comparison
        plt.figure(figsize=(8, 6))
        labels = ['Baseline', f'{mr_name} MR']
        means = [baseline_results["mean_reward"], mr_results["mean_reward"]]
        stds = [baseline_results["std_reward"], mr_results["std_reward"]]
        
        x = np.arange(len(labels))
        bars = plt.bar(x, means, yerr=stds, capsize=10, 
                      color=['blue', 'orange'], alpha=0.7)
        
        plt.ylabel('Average Reward', fontsize=12)
        plt.title('Performance Comparison', fontsize=14)
        plt.xticks(x, labels)
        plt.grid(True, axis='y', alpha=0.3)
        
        # Add value labels on bars
        for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + std + 0.5,
                    f'{mean:.1f}±{std:.1f}',
                    ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "performance_comparison.png"))
        plt.close()
        
    else:
        # When only baseline: Create only line plot
        plt.figure(figsize=(10, 6))
        plt.plot(baseline_results["all_rewards"], 'b-', linewidth=2, label="Baseline")
        plt.axhline(y=baseline_results["mean_reward"], color='b', linestyle='--', alpha=0.4)
        
        plt.title("Test Episode Rewards", fontsize=14)
        plt.xlabel("Episode", fontsize=12)
        plt.ylabel("Reward", fontsize=12)
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "test_results.png"))
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="Test RL agent")
    parser.add_argument("model_path", type=str,
                      help="Path to trained model file")
    parser.add_argument("--env", type=str, default="highway-v0",
                      help="Environment ID")
    parser.add_argument("--algo", type=str, default="ppo", help="Algorithm name")
    parser.add_argument("--episodes", type=int, default=10,
                      help="Number of test episodes")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--duration", type=int, default=100,
                      help="Environment duration (number of simulation steps), same as training")
    parser.add_argument("--render", type=lambda x: x.lower() == 'true', default=True,
                      help="Enable/disable environment rendering (True or False)")
    
    # New arguments for MR testing
    parser.add_argument("--mr", type=str, default=None,
                      help="Metamorphic relation to test (e.g., state_perturbation, reward_scaling, ...)")
    parser.add_argument("--mr-param", action="append", default=[],
                      help="MR parameter key=value pair; can be used multiple times, e.g., --mr-param noise_std=0.2")
    
    args = parser.parse_args()
    
    # Setup test directory
    test_dir = setup_test_directories("results", args.env, args.algo)
    print(f"Test results will be saved to: {test_dir}")
    
    # Baseline evaluation
    baseline_results = evaluate_agent(
        model_path=args.model_path,
        env_id=args.env,
        n_episodes=args.episodes,
        seed=args.seed,
        duration=args.duration,
        render=args.render
    )

    mr_results = None
    mr_cli_name = None
    if args.mr is not None:
        try:
            mr_instance = build_mr_instance(args.mr, args.mr_param)
            mr_cli_name = args.mr
            print(f"\nRunning evaluation with MR: {args.mr} (params: {args.mr_param})")
            mr_results = evaluate_agent(
                model_path=args.model_path,
                env_id=args.env,
                n_episodes=args.episodes,
                seed=args.seed,
                mr_instance=mr_instance,
                duration=args.duration,
                render=args.render
            )
        except Exception as e:
            print(f"Error instantiating or evaluating MR '{args.mr}': {e}")
            raise

    # Save results
    save_results(baseline_results, test_dir, mr_name=mr_cli_name, mr_results=mr_results)

    # Print summary
    print("\nTest Results:")
    print("-" * 20)
    print(f"Baseline average reward: {baseline_results['mean_reward']:.2f} ± {baseline_results['std_reward']:.2f}")
    if mr_results is not None:
        print(f"{mr_cli_name} average reward: {mr_results['mean_reward']:.2f} ± {mr_results['std_reward']:.2f}")
    print(f"\nResults saved to: {test_dir}")


if __name__ == "__main__":
    main() 