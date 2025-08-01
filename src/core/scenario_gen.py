from typing import Dict, List, Optional, Union

import gymnasium as gym
import highway_env
import numpy as np


class ScenarioConfig:
    """Configuration for a test scenario."""
    
    def __init__(self,
                 env_id: str = "highway-v0",
                 vehicles_count: int = 50,
                 initial_spacing: float = 2.0,
                 lanes_count: int = 4,
                 duration: int = 100,
                 other_vehicles_type: str = "highway_env.vehicle.behavior.IDMVehicle",
                 seed: Optional[int] = None,
                 **kwargs):
        """
        Args:
            env_id: Gymnasium environment ID
            vehicles_count: Number of vehicles in the scene
            initial_spacing: Initial spacing between vehicles
            lanes_count: Number of lanes
            duration: Maximum episode steps
            other_vehicles_type: Vehicle behavior class for other vehicles
            seed: Random seed for reproducibility
            **kwargs: Additional environment configuration
        """
        self.env_id = env_id
        self.vehicles_count = vehicles_count
        self.initial_spacing = initial_spacing
        self.lanes_count = lanes_count
        self.duration = duration
        self.other_vehicles_type = other_vehicles_type
        self.seed = seed
        self.additional_config = kwargs


class ScenarioGenerator:
    """Generates test scenarios for highway-env environments."""
    
    def __init__(self):
        self.current_config: Optional[ScenarioConfig] = None
        self.current_env: Optional[gym.Env] = None
    
    def create_env(self, config: ScenarioConfig) -> gym.Env:
        """Create an environment with the given configuration.
        
        Args:
            config: Scenario configuration
            
        Returns:
            Configured environment
        """
        # Create environment
        env = gym.make(config.env_id)
        
        # Set configuration
        env_config = {
            "vehicles_count": config.vehicles_count,
            "initial_spacing": config.initial_spacing,
            "lanes_count": config.lanes_count,
            "duration": config.duration,
            "other_vehicles_type": config.other_vehicles_type,
            **config.additional_config
        }
        
        env.configure(env_config)
        
        # Set seed if provided
        if config.seed is not None:
            env.seed(config.seed)
        
        self.current_config = config
        self.current_env = env
        return env
    
    def create_similar_env(self, base_config: ScenarioConfig,
                          modifications: Dict[str, any]) -> gym.Env:
        """Create a new environment similar to a base config but with modifications.
        
        Args:
            base_config: Base scenario configuration
            modifications: Dict of parameters to modify
            
        Returns:
            Modified environment
        """
        # Create new config with base values
        new_config = ScenarioConfig(
            env_id=base_config.env_id,
            vehicles_count=base_config.vehicles_count,
            initial_spacing=base_config.initial_spacing,
            lanes_count=base_config.lanes_count,
            duration=base_config.duration,
            other_vehicles_type=base_config.other_vehicles_type,
            seed=base_config.seed,
            **base_config.additional_config
        )
        
        # Apply modifications
        for key, value in modifications.items():
            if hasattr(new_config, key):
                setattr(new_config, key, value)
            else:
                new_config.additional_config[key] = value
        
        return self.create_env(new_config)
    
    def create_traffic_scenarios(self, base_config: ScenarioConfig,
                               vehicle_counts: List[int]) -> List[gym.Env]:
        """Create multiple scenarios with different traffic densities.
        
        Args:
            base_config: Base scenario configuration
            vehicle_counts: List of vehicle counts to test
            
        Returns:
            List of environments with different traffic densities
        """
        return [
            self.create_similar_env(base_config, {"vehicles_count": count})
            for count in vehicle_counts
        ]
    
    def create_random_scenarios(self, base_config: ScenarioConfig,
                              n_scenarios: int,
                              seed_start: int = 0) -> List[gym.Env]:
        """Create multiple scenarios with different random seeds.
        
        Args:
            base_config: Base scenario configuration
            n_scenarios: Number of scenarios to generate
            seed_start: Starting seed value
            
        Returns:
            List of environments with different seeds
        """
        return [
            self.create_similar_env(base_config, {"seed": seed_start + i})
            for i in range(n_scenarios)
        ]
    
    def reset_scenario(self) -> Union[np.ndarray, dict]:
        """Reset the current environment to initial state.
        
        Returns:
            Initial observation
            
        Raises:
            ValueError: If no environment is currently active
        """
        if self.current_env is None:
            raise ValueError("No active environment")
        return self.current_env.reset()
    
    def get_current_config(self) -> Optional[ScenarioConfig]:
        """Get the current scenario configuration.
        
        Returns:
            Current configuration or None if no scenario is active
        """
        return self.current_config 