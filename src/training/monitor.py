import os
import json
from datetime import datetime
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
import time


class TrainingMonitor(BaseCallback):
    """Enhanced monitor with algorithm-specific tracking"""
    
    def __init__(self, 
                 log_dir: str,
                 model_save_callback=None,
                 verbose: int = 1):
        """
        Initialize the monitor
        
        Args:
            log_dir: Directory to save logs and plots
            model_save_callback: Callback function to save best model
            verbose: Verbosity level
        """
        super().__init__(verbose)
        self.log_dir = log_dir
        self.metrics_dir = os.path.join(log_dir, "metrics")
        self.model_save_callback = model_save_callback
        os.makedirs(self.metrics_dir, exist_ok=True)
        # Only log directory creation message when verbose > 0
        if self.verbose > 0:
            print(f"Metrics directory created at: {self.metrics_dir}")
        
        # Training history storage
        self.iterations: List[int] = []  # Iteration numbers
        self.timesteps: List[int] = []   # Timesteps when recording occurred
        self.episode_lengths: List[float] = []  # Mean episode lengths from rollouts
        
        # Best model tracking
        self.best_mean_episode_length = -float('inf')
        self.best_iteration = 0
        self.iterations_since_last_save = 0  # Track iterations since last save
        self.save_interval = 20  # Only save best model every 20 iterations (reduced frequency)
        
        # Internal tracking
        self.current_iteration = 0
        
        # Algorithm-specific monitoring variables
        self.algorithm = None  # Will be detected at runtime
        self.q_values = []
        self.losses = []
        self.exploration_rates = []
        self.buffer_sizes = []
        
        # General monitoring variables  
        self.fps_history = []
        self.last_log_time = time.time()
        self.last_log_steps = 0
    
    def should_record(self, timestep: int) -> bool:
        """Determine whether to record monitoring information"""
        if self.algorithm == "dqn":
            # DQN: Record every 5000 steps for higher frequency monitoring
            return timestep % 5000 == 0
        else:
            # PPO: Record every 10000 steps  
            return timestep % 10000 == 0
    
    def _on_step(self) -> bool:
        """Called at each step of training"""
        # Detect algorithm type
        if self.algorithm is None:
            model_class_name = self.model.__class__.__name__
            if "DQN" in model_class_name:
                self.algorithm = "dqn"
            elif "PPO" in model_class_name:
                self.algorithm = "ppo"
            else:
                self.algorithm = "unknown"
        
        return True
    
    def _dqn_step_monitoring(self):
        """DQN-specific step monitoring - removed for cleaner output"""
        pass
    
    def _on_rollout_end(self) -> bool:
        """Called when a rollout ends (happens after each PPO iteration of data collection)."""
        # For PPO/A2C: Each rollout represents a complete iteration
        # For DQN: We need different logic since it doesn't have traditional rollouts
        
        # Check if this is a DQN algorithm
        algorithm_name = type(self.model).__name__.lower()
        
        if algorithm_name == "dqn":
            # For DQN, use timestep-based recording instead of rollout-based
            return self._handle_dqn_monitoring()
        else:
            # For PPO/A2C, use traditional rollout-based recording
            return self._handle_ppo_monitoring()
    
    def _handle_dqn_monitoring(self) -> bool:
        """Handle monitoring for DQN algorithm using timestep-based intervals."""
        # 抄袭houssamBahhou项目：每5000步记录一次（400 episodes对应约20万步，每5000步记录40次）
        timestep_interval = 5000
        
        if self.model.num_timesteps % timestep_interval == 0 or self.model.num_timesteps < timestep_interval:
            # Calculate iteration number based on timesteps
            iteration_num = self.model.num_timesteps // timestep_interval
            
            if hasattr(self.model, "ep_info_buffer") and len(self.model.ep_info_buffer) > 0:
                ep_lengths = [ep_info["l"] for ep_info in self.model.ep_info_buffer]
                mean_ep_len = float(np.mean(ep_lengths))
                
                # Store data
                self.iterations.append(iteration_num)
                self.timesteps.append(self.model.num_timesteps)
                self.episode_lengths.append(mean_ep_len)
                
                if self.verbose > 0:
                    print(f"\n[TrainingMonitor - DQN] Iteration #{iteration_num} | Timesteps: {self.model.num_timesteps}")
                    print(f"  Mean episode length: {mean_ep_len:.2f}")
                    print(f"  Total gradient updates: {getattr(self.model, '_n_updates', 'N/A')}")
                    print(f"  Exploration rate: {getattr(self.model, 'exploration_rate', 'N/A'):.3f}")
                
                # Track best model
                if mean_ep_len > self.best_mean_episode_length:
                    self.best_mean_episode_length = mean_ep_len
                    self.best_iteration = iteration_num
        
        return True
    
    def _handle_ppo_monitoring(self) -> bool:
        """Handle monitoring for PPO/A2C algorithms using rollout-based intervals."""
        self.current_iteration += 1
        
        # Get recent episode statistics from the model
        if hasattr(self.model, "ep_info_buffer") and len(self.model.ep_info_buffer) > 0:
            # Calculate average episode statistics from recent episodes
            ep_lengths = [ep_info["l"] for ep_info in self.model.ep_info_buffer]
            
            mean_ep_len = float(np.mean(ep_lengths))
            
            # Store data
            self.iterations.append(self.current_iteration)
            self.timesteps.append(self.model.num_timesteps)
            self.episode_lengths.append(mean_ep_len)
            
            if self.verbose > 0:
                print(f"\n[TrainingMonitor - PPO] Iteration #{self.current_iteration} | Timesteps: {self.model.num_timesteps}")
                print(f"  Mean episode length: {mean_ep_len:.2f}")
            
            # Check if this is the best model so far (silent tracking)
            if mean_ep_len > self.best_mean_episode_length:
                self.best_mean_episode_length = mean_ep_len
                self.best_iteration = self.current_iteration
            
            # Increment counter (keeping for potential future use)
            self.iterations_since_last_save += 1
        
        return True
        
    def _on_training_end(self) -> None:
        """Called when training ends. Generate and save final visualization and metrics."""
        if self.verbose > 0:
            print("\nTraining ended. Saving final results...")
        self._save_training_summary()
    
    def _save_training_summary(self):
        """Generate and save final training visualization and metrics."""
        if self.verbose > 0:
            print(f"Log directory: {os.path.abspath(self.log_dir)}")
            print(f"Metrics directory: {os.path.abspath(self.metrics_dir)}")
        
        if not self.iterations:  # Skip if no data
            print("Warning: No training data available for plotting.")
            return
        
        if self.verbose > 0:
            print(f"Collected data points:")
            print(f"- Number of iterations: {len(self.iterations)}")
            print(f"- Number of timesteps: {len(self.timesteps)}")
        
        # Save final results once
        self._save_training_metrics(self.metrics_dir)
        self._save_training_plots(self.metrics_dir)
    
    def _save_training_plots(self, metrics_dir: str):
        """Generate and save training visualization with iteration-based x-axis."""
        try:
            # Ensure metrics directory exists
            os.makedirs(metrics_dir, exist_ok=True)
            
            # Close any existing plots
            plt.close('all')
            
            # Create episode length plot with iterations on x-axis
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Plot mean episode lengths vs iterations
            ax.plot(self.iterations, self.episode_lengths, 'g-', linewidth=2)
            
            ax.set_xlabel('Iterations', fontsize=12)
            ax.set_ylabel('Mean Episode Length', fontsize=12)
            ax.set_title('Training Progress: Episode Length per Iteration', fontsize=14)
            ax.grid(True)

            plt.tight_layout()
            
            # Save the plot
            plot_path = os.path.join(metrics_dir, "training_progress.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            
            if self.verbose > 0:
                print(f"Training plots saved to: {plot_path}")
                
        except Exception as e:
            print(f"Error saving training plots: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def _save_training_metrics(self, metrics_dir: str):
        """Save training metrics to JSON file."""
        try:
            # Ensure metrics directory exists
            os.makedirs(metrics_dir, exist_ok=True)
            
            # Calculate final statistics based on the latest iteration only (not cumulative)
            metrics = {
                "total_iterations": len(self.iterations),
                "total_timesteps": self.timesteps[-1] if self.timesteps else 0,
                "latest_episode_length": self.episode_lengths[-1] if self.episode_lengths else 0.0,
                "training_history": {
                    "iterations": self.iterations,
                    "timesteps": self.timesteps,
                    "episode_lengths": self.episode_lengths
                }
            }
            
            metrics_path = os.path.join(metrics_dir, "training_metrics.json")
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)
                
            if self.verbose > 0:
                print(f"Training metrics saved to: {metrics_path}")
                
        except Exception as e:
            print(f"Error saving training metrics: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def get_training_summary(self) -> Dict:
        """
        Get summary of training metrics based on latest iteration
        
        Returns:
            Dictionary containing training summary for the latest iteration
        """
        return {
            "total_iterations": len(self.iterations),
            "total_timesteps": self.timesteps[-1] if self.timesteps else 0,
            "latest_episode_length": self.episode_lengths[-1] if self.episode_lengths else 0.0
        }

    def log_progress(self, model, timestep: int, fps: float = None):
        """Enhanced progress logging with algorithm-specific information"""
        current_time = time.time()
        time_since_last = current_time - self.last_log_time
        steps_since_last = timestep - self.last_log_steps
        
        if fps is None and time_since_last > 0:
            fps = steps_since_last / time_since_last
            
        self.fps_history.append(fps if fps else 0)
        
        print(f"\n=== Training Progress (Step: {timestep}) ===")
        
        if self.episode_rewards:
            recent_rewards = self.episode_rewards[-10:]
            avg_reward = np.mean(recent_rewards)
            max_reward = np.max(recent_rewards)
            min_reward = np.min(recent_rewards)
            
            print(f"  Total episodes: {self.episode_count}")
            print(f"  Recent 10 episodes avg reward: {avg_reward:.2f}")
            print(f"  Recent 10 episodes reward range: {min_reward:.2f} - {max_reward:.2f}")
        
        if self.episode_lengths:
            recent_lengths = self.episode_lengths[-10:]
            avg_length = np.mean(recent_lengths)
            print(f"  Recent 10 episodes avg length: {avg_length:.1f}")
        
        if fps:
            print(f"  Training speed: {fps:.1f} FPS")
        
        self.last_log_time = current_time
        self.last_log_steps = timestep
        print("=" * 50)