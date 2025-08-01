import os
from datetime import datetime
from typing import Optional, Union, Type

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, ProgressBarCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
from stable_baselines3.common.utils import set_random_seed
import csv
import matplotlib.pyplot as plt

# Manages the training process of RL agents
class TrainingManager:
    """Manages the training process of RL agents"""
    
    # Mapping of supported algorithms
    SUPPORTED_ALGORITHMS = {
        "ppo": PPO
    }
    
    def __init__(self, 
                 env_id: str,
                 algorithm: str = "ppo",  # Only PPO is supported now
                 device: str = "auto",
                 n_envs: int = 4,
                 seed: Optional[int] = None,
                 verbose: int = 1):
        """
        Initialize the training manager
        
        Args:
            env_id: Environment ID
            algorithm: Algorithm name ("ppo")
            device: Device to use ("auto", "cuda", "cpu")
            n_envs: Number of parallel environments
            seed: Random seed
            verbose: Verbosity level (0: no output, 1: info, 2: debug)
        """
        self.env_id = env_id
        self.algorithm = algorithm.lower()
        self.n_envs = n_envs
        self.seed = seed
        self.verbose = verbose
        
        if self.seed is not None:
            set_random_seed(self.seed)
        
        # Check if algorithm is supported
        if self.algorithm not in self.SUPPORTED_ALGORITHMS:
            raise ValueError(f"Unsupported algorithm: {algorithm}. Only PPO is supported.")
        
        # Set device
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
            
        # Create environment
        self.env = self._make_env()
        
        # Create model
        self.model = self._create_model()
        
    # Create parallel environments
    def _make_env(self) -> gym.Env:
        """Create parallel environments"""
        def make_single_env(rank: int):
            def _init():
                env = gym.make(self.env_id, render_mode=None)
                if 'highway' in self.env_id.lower():
                    # PPO configuration - optimized highway environment configuration
                    config = {
                        "observation": {
                            "type": "Kinematics",
                            "vehicles_count": 5,
                            "features": ["presence", "x", "y", "vx", "vy"],
                            "absolute": True
                        },
                        "action": {
                            "type": "DiscreteMetaAction",
                        },
                        "lanes_count": 4,
                        "vehicles_count": 50,
                        "duration": 100,
                        "initial_spacing": 2,
                        "simulation_frequency": 15,
                        "policy_frequency": 15,
                        "other_vehicles_type": "highway_env.vehicle.behavior.IDMVehicle",
                        "render_agent": False,
                        "offscreen_rendering": False,
                        # PPO reward configuration
                        "collision_reward": -1,
                        "reward_speed_range": [20, 30],
                        "high_speed_reward": 1.5,
                        "right_lane_reward": 0.1,
                        "lane_change_reward": 0,
                        "normalize_reward": True
                    }
                    
                    env.configure(config)
                    
                # Set seed after configuration to ensure consistent initialization
                if self.seed is not None:
                    env.reset(seed=self.seed + rank)
                return env
            return _init

        # Use SubprocVecEnv for true parallelism when n_envs > 1 to speed up rollouts
        VecEnvClass = SubprocVecEnv if self.n_envs > 1 else DummyVecEnv
        env = VecEnvClass([make_single_env(i) for i in range(self.n_envs)])

        return VecMonitor(env)
    
    # Create RL model
    def _create_model(self) -> BaseAlgorithm:
        """Create RL model"""
        algo_class = self.SUPPORTED_ALGORITHMS[self.algorithm]
        
        # Base parameters
        kwargs = {
            "policy": "MlpPolicy",
            "env": self.env,
            "device": self.device,
            "verbose": 1  # Restore full training output
        }
        
        # PPO parameters
        # Define a learning rate function for decay
        def lr_schedule(progress_remaining):
            # Linear learning rate decay
            return 5e-3 * progress_remaining
            
        kwargs.update({
            "n_steps": 1024,
            "batch_size": 512,
            "n_epochs": 5,
            "learning_rate": lr_schedule,
            "clip_range": 0.2,
            "ent_coef": 0.01,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "gamma": 0.95
        })
        
        return algo_class(**kwargs)
    
    # Setup directory structure for saving results
    def _setup_directories(self, base_dir: str = "results") -> tuple:
        """
        Setup directory structure for saving results
        
        Args:
            base_dir: Base directory for all results
            
        Returns:
            Tuple of (train_dir, model_dir)
        """
        # Create timestamp for unique run identification
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create directory structure
        train_dir = os.path.join(base_dir, "train", f"{self.algorithm}_{self.env_id}_{timestamp}")
        model_dir = os.path.join(train_dir, "models")
        
        if getattr(self, "verbose", 0) > 0:
            print(f"\nSetting up directories:")
            print(f"Base directory: {os.path.abspath(base_dir)}")
            print(f"Training directory: {os.path.abspath(train_dir)}")
            print(f"Model directory: {os.path.abspath(model_dir)}")
        
        # Create base directory first
        if not os.path.exists(base_dir):
            if getattr(self, "verbose", 0) > 0:
                print(f"Creating base directory: {base_dir}")
            os.makedirs(base_dir)
            
        # Create train directory
        train_base = os.path.join(base_dir, "train")
        if not os.path.exists(train_base):
            if getattr(self, "verbose", 0) > 0:
                print(f"Creating train directory: {train_base}")
            os.makedirs(train_base)
        
        # Create run-specific directories
        if getattr(self, "verbose", 0) > 0:
            print(f"Creating run-specific directories...")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)
        
        return train_dir, model_dir
    
    # Train the model
    def train(self, 
              total_timesteps: int,
              save_dir: str = "results",
              save_freq: Optional[int] = None,
              model_path: Optional[str] = None) -> BaseAlgorithm:
        """
        Train the model
        
        Args:
            total_timesteps: Total timesteps to train for
            save_dir: Base directory for saving results
            save_freq: Frequency of saving checkpoints
            model_path: Path to a previously saved model to resume training from
            
        Returns:
            Trained model
        """
        # Setup directories
        train_dir, model_dir = self._setup_directories(save_dir)
        
        # === Callbacks list ===
        callbacks_list = []

        # Use SB3 built-in logger (CSV + TensorBoard) for universal monitoring
        new_logger = configure(train_dir, ["csv", "tensorboard"])
        self.model.set_logger(new_logger)

        # Create evaluation environment (single env, monitored)
        eval_env = VecMonitor(DummyVecEnv([lambda: gym.make(self.env_id, render_mode=None)]))

        # Standard callbacks widely adopted in the community
        checkpoint_callback = CheckpointCallback(save_freq=50_000,
                                                 save_path=model_dir,
                                                 name_prefix=f"{self.algorithm}")
        eval_callback = EvalCallback(eval_env,
                                     best_model_save_path=model_dir,
                                     log_path=train_dir,
                                     eval_freq=10_000,
                                     deterministic=True,
                                     render=False,
                                     warn=False)  # Removed reward_threshold as it's not supported
        progress_callback = ProgressBarCallback()

        callbacks_list.extend([checkpoint_callback, eval_callback, progress_callback])
        
        # If resuming from an existing model, load it and prior metrics
        if model_path is not None and os.path.isfile(model_path):
            if getattr(self, "verbose", 0) > 0:
                print(f"\nResuming training from model: {model_path}")
            # Attempt to infer algorithm type and load
            try:
                self.model = TrainingManager.load_model(model_path, env=self.env, device=self.device)
            except Exception as e:
                if getattr(self, "verbose", 0) > 0:
                    print(f"Failed to load model from {model_path}: {e}")
                raise

            # Attempt to load previous metrics and extend monitor history
            # Expecting metrics at <run_dir>/metrics/training_metrics.json
            prev_run_dir = os.path.abspath(os.path.join(os.path.dirname(model_path), os.pardir))
            prev_metrics_path = os.path.join(prev_run_dir, "metrics", "training_metrics.json")
            if os.path.isfile(prev_metrics_path):
                if getattr(self, "verbose", 0) > 0:
                    print(f"Loading previous training metrics from: {prev_metrics_path}")
                try:
                    import json
                    with open(prev_metrics_path, "r") as f:
                        saved_history = json.load(f)

                    # If history is available, load it
                    if "training_history" in saved_history:
                        history = saved_history["training_history"]
                        # Load history into monitor
                        # monitor.iterations.extend(history.get("iterations", [])) # This line is no longer needed
                        # monitor.timesteps.extend(history.get("timesteps", [])) # This line is no longer needed
                        # monitor.episode_lengths.extend(history.get("episode_lengths", [])) # This line is no longer needed

                        if self.verbose > 0:
                            print(f"Loaded training history from previous run:")
                            print(f"  Iterations: {len(self.model.logger.log_history['iterations'])}") # Access logger directly
                            print(f"  Timesteps: {len(self.model.logger.log_history['timesteps'])}") # Access logger directly
                except Exception as e:
                    if getattr(self, "verbose", 0) > 0:
                        print(f"Warning: Could not load previous metrics: {e}")

        # Log information about iterations and timesteps
            if getattr(self, "verbose", 0) > 0:
                print(f"\nTraining information:")
                print(f"  Algorithm: {self.algorithm.upper()}")
            
            # PPO specific information
            if hasattr(self.model, "n_steps"):
                n_steps = getattr(self.model, "n_steps")
                print(f"  Steps per iteration: {n_steps}")
                print(f"  Parallel environments: {self.n_envs}")
                print(f"  Total timesteps per iteration: {n_steps * self.n_envs}")
                print(f"  Total iterations to run: ~{total_timesteps // (n_steps * self.n_envs)}")
        
        if getattr(self, "verbose", 0) > 0:
            print("\nStarting training...")
            print(f"Training directory: {os.path.abspath(train_dir)}")
            print(f"Model directory: {os.path.abspath(model_dir)}")
        
        try:
            # Train model with all callbacks
            self.model.learn(
                total_timesteps=total_timesteps,
                callback=callbacks_list
            )
            
            # Brief completion message – detailed metrics are in TensorBoard/CSV logs
            if getattr(self, "verbose", 0) > 0:
                print("\nTraining finished. Inspect TensorBoard for detailed metrics:")
                print(f"  tensorboard --logdir {train_dir}")
            
            # Save only final model
            final_model_path = os.path.join(model_dir, f"{self.algorithm}_{self.env_id}_final.zip")
            self.model.save(final_model_path)
            if getattr(self, "verbose", 0) > 0:
                print(f"Final model saved to: {final_model_path}")

            # === Generate training progress plot ===
            try:
                self._generate_training_plot(train_dir)
            except Exception as plot_e:
                if getattr(self, "verbose", 0) > 0:
                    print(f"Warning: Failed to generate training plot: {plot_e}")

            return self.model
            
        except Exception as e:
            if getattr(self, "verbose", 0) > 0:
                print(f"\nError during training: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    # Load a trained model
    @staticmethod
    def load_model(model_path: str, 
                  env: Optional[gym.Env] = None,
                  device: str = "auto") -> BaseAlgorithm:
        """
        Load a trained model
        
        Args:
            model_path: Path to model file
            env: Optional environment
            device: Device to use
            
        Returns:
            Loaded model
        """
        # Infer algorithm type from filename
        algorithm = None
        for algo_name in TrainingManager.SUPPORTED_ALGORITHMS:
            if algo_name in model_path.lower():
                algorithm = TrainingManager.SUPPORTED_ALGORITHMS[algo_name]
                break
                
        if algorithm is None:
            raise ValueError(f"Could not infer algorithm type from filename: {model_path}")
            
        # Set device
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
            
        return algorithm.load(model_path, env=env, device=device) 

    # Read progress.csv and plot Mean Episode Length vs Iterations
    @staticmethod
    def _generate_training_plot(log_dir: str):
        """Read progress.csv and plot Mean Episode Length vs Iterations"""
        csv_path = os.path.join(log_dir, "progress.csv")
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"progress.csv not found in {log_dir}")

        iterations = []
        ep_lengths = []

        with open(csv_path, newline="") as csvfile:
            reader = csv.DictReader(csvfile)
            for idx, row in enumerate(reader, start=1):
                val = row.get("rollout/ep_len_mean")
                if val and val.strip():
                    try:
                        ep_len = float(val)
                        iterations.append(idx)
                        ep_lengths.append(ep_len)
                    except ValueError:
                        # Skip if cannot parse
                        continue

        if not iterations:
            raise ValueError("No valid episode length data found in progress.csv")

        # Plot
        plt.figure(figsize=(10, 6))
        plt.plot(iterations, ep_lengths, label="Mean Episode Length", color="blue")
        plt.xlabel("Iterations")
        plt.ylabel("Mean Episode Length")
        plt.title("Training Progress")
        plt.grid(True)
        plt.legend()

        plot_path = os.path.join(log_dir, "mean_ep_length_vs_iterations.png")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300)
        plt.close()

        print(f"Training plot saved to: {plot_path}") 