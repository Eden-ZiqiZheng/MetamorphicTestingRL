from typing import Dict, List, Optional, Tuple, Union

import gymnasium as gym
import numpy as np
from stable_baselines3.common.base_class import BaseAlgorithm

from .agent_loader import AgentLoader
from .mr_manager import MRManager
from .scenario_gen import ScenarioConfig, ScenarioGenerator


class ExecutionEngine:
    """Executes test scenarios and collects metrics."""
    
    def __init__(self,
                 agent_loader: AgentLoader,
                 mr_manager: MRManager,
                 scenario_generator: ScenarioGenerator):
        """
        Args:
            agent_loader: Agent loading utility
            mr_manager: Metamorphic relation manager
            scenario_generator: Test scenario generator
        """
        self.agent_loader = agent_loader
        self.mr_manager = mr_manager
        self.scenario_generator = scenario_generator
        
        self.episode_metrics: Dict[str, List[float]] = {}
        self.current_episode = 0
    
    def run_episode(self,
                   env: gym.Env,
                   max_steps: int = 1000,
                   deterministic: bool = True) -> Dict[str, float]:
        """Run a single episode and collect metrics.
        
        Args:
            env: Environment to run on
            max_steps: Maximum steps per episode
            deterministic: Whether to use deterministic actions
            
        Returns:
            Dict of episode metrics
        """
        obs, info = env.reset()
        done = False
        truncated = False
        total_reward = 0
        step_count = 0
        collision_count = 0
        speeds = []
        
        while not (done or truncated) and step_count < max_steps:
            action, _ = self.agent_loader.predict(obs, deterministic=deterministic)
            obs, reward, done, truncated, info = env.step(action)
            
            total_reward += reward
            step_count += 1
            
            # Collect additional metrics
            if "collision" in info and info["collision"]:
                collision_count += 1
            if "speed" in info:
                speeds.append(info["speed"])
        
        # Compute episode metrics
        metrics = {
            "return": total_reward,
            "length": step_count,
            "collision_rate": collision_count / step_count if step_count > 0 else 0
        }
        
        if speeds:
            metrics["average_speed"] = np.mean(speeds)
            metrics["speed_std"] = np.std(speeds)
        
        # Store metrics for this episode
        for key, value in metrics.items():
            if key not in self.episode_metrics:
                self.episode_metrics[key] = []
            self.episode_metrics[key].append(value)
        
        self.current_episode += 1
        return metrics
    
    def run_baseline(self,
                    config: ScenarioConfig,
                    n_episodes: int = 10) -> Dict[str, float]:
        """Run baseline episodes without any metamorphic relations.
        
        Args:
            config: Scenario configuration
            n_episodes: Number of episodes to run
            
        Returns:
            Dict of averaged metrics
        """
        env = self.scenario_generator.create_env(config)
        
        # Reset episode metrics
        self.episode_metrics = {}
        self.current_episode = 0
        
        # Run episodes
        for _ in range(n_episodes):
            self.run_episode(env)
        
        # Compute average metrics
        avg_metrics = {}
        for key, values in self.episode_metrics.items():
            avg_metrics[key] = np.mean(values)
            avg_metrics[f"{key}_std"] = np.std(values)
        
        return avg_metrics
    
    def run_mr_test(self,
                    mr_name: str,
                    config: ScenarioConfig,
                    n_episodes: int = 10) -> Dict[str, float]:
        """Run episodes with a specific metamorphic relation.
        
        Args:
            mr_name: Name of the MR to test
            config: Base scenario configuration
            n_episodes: Number of episodes to run
            
        Returns:
            Dict of averaged metrics
        """
        # Create environment and apply MR
        env = self.scenario_generator.create_env(config)
        mr_env = self.mr_manager.apply_mr_to_env(env, mr_name)
        
        # Reset episode metrics
        self.episode_metrics = {}
        self.current_episode = 0
        
        # Run episodes
        for _ in range(n_episodes):
            self.run_episode(mr_env)
        
        # Compute average metrics
        avg_metrics = {}
        for key, values in self.episode_metrics.items():
            avg_metrics[key] = np.mean(values)
            avg_metrics[f"{key}_std"] = np.std(values)
        
        return avg_metrics
    
    def run_all_mrs(self,
                    config: ScenarioConfig,
                    n_episodes: int = 10) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
        """Run tests for all active metamorphic relations.
        
        Args:
            config: Base scenario configuration
            n_episodes: Number of episodes per test
            
        Returns:
            Tuple of (baseline_metrics, mr_metrics_dict)
        """
        # First run baseline
        baseline_metrics = self.run_baseline(config, n_episodes)
        
        # Then run each active MR
        mr_metrics = {}
        for mr in self.mr_manager.get_active_mrs():
            mr_metrics[mr.name] = self.run_mr_test(mr.name, config, n_episodes)
        
        return baseline_metrics, mr_metrics
    
    def verify_all_relations(self,
                           config: ScenarioConfig,
                           n_episodes: int = 10) -> Dict[str, Tuple[bool, str]]:
        """Run all tests and verify if metamorphic relations hold.
        
        Args:
            config: Base scenario configuration
            n_episodes: Number of episodes per test
            
        Returns:
            Dict mapping MR names to (holds, explanation) tuples
        """
        baseline_metrics, mr_metrics = self.run_all_mrs(config, n_episodes)
        return self.mr_manager.verify_relations(baseline_metrics, mr_metrics)
    
    def get_episode_metrics(self) -> Dict[str, List[float]]:
        """Get raw metrics from all episodes in current test.
        
        Returns:
            Dict mapping metric names to lists of values
        """
        return self.episode_metrics.copy() 