import argparse
import os
from typing import Optional
from datetime import datetime

import torch
from src.training.train import TrainingManager

# Performance optimizations
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True  # Enable cuDNN autotuner


# Train a reinforcement learning agent
def train_rl_agent(
    env_id: str,
    algorithm: str = "ppo",
    total_timesteps: int = 3000000,
    n_envs: int = 4,
    save_dir: str = "results",
    seed: Optional[int] = None,
    resume: Optional[str] = None
) -> str:
    """
    Train a reinforcement learning agent
    
    Args:
        env_id: Environment ID (e.g., "highway-v0")
        algorithm: RL algorithm to use ("ppo")
        total_timesteps: Total timesteps to train for
        n_envs: Number of parallel environments
        save_dir: Directory to save models
        seed: Random seed for reproducibility
        resume: Path to previously saved model to resume training
        
    Returns:
        Path to the trained model file
    """
    print(f"Training {algorithm.upper()} agent on {env_id}")
    device_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device_str}")
    print(f"Parallel environments: {n_envs}")
    
    # Create training manager
    trainer = TrainingManager(
        env_id=env_id,
        algorithm=algorithm,
        device="auto",
        n_envs=n_envs,
        seed=seed,
        verbose=1  # Use default verbosity level
    )
    
    # Train model - now tracking metrics per iteration automatically
    model = trainer.train(
        total_timesteps=total_timesteps,
        save_dir=save_dir,  # Use the default save_dir parameter
        save_freq=None,  # only save final model
        model_path=resume
    )
    
    # Return path to final model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(save_dir, "train", f"{algorithm}_{env_id}_{timestamp}", "models", f"{algorithm}_{env_id}_final.zip")


def main():
    parser = argparse.ArgumentParser(description="Train RL agent")
    parser.add_argument("--env", type=str, default="highway-v0",
                      help="Environment ID")
    parser.add_argument("--algo", type=str, default="ppo",
                      help="RL algorithm (only ppo is supported)")
    parser.add_argument("--timesteps", type=int, default=None,
                      help="Total timesteps to train for (default: 3M for PPO)")
    parser.add_argument("--n-envs", type=int, default=4,
                      help="Number of parallel environments")
    parser.add_argument("--seed", type=int, default=None,
                      help="Random seed")
    parser.add_argument("--resume", type=str, default=None,
                      help="Path to previously saved model to resume training")
    
    args = parser.parse_args()
    
    # Default timesteps for PPO
    if args.timesteps is None:
        args.timesteps = 3000000  # Default for PPO
    
    print(f"\n=== Training {args.algo.upper()} Agent ===")
    print(f"Environment: {args.env}")
    print(f"Algorithm: {args.algo.upper()}")
    print(f"Timesteps: {args.timesteps:,}")
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Seed: {args.seed}")
    print("=" * 40)

    model_path = train_rl_agent(
        env_id=args.env,
        algorithm=args.algo,
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        seed=args.seed,
        resume=args.resume
    )
    
    print(f"\nTraining completed. Model saved to: {model_path}")


if __name__ == "__main__":
    main() 