from typing import Any, Dict, Tuple

import gymnasium as gym
import numpy as np

from .base import MetamorphicRelation


class RelaxationMR(MetamorphicRelation):
    """Relaxation Metamorphic Relation - reduce environment difficulty."""
    
    def __init__(self, relaxation_type: str = "traffic_density", relaxation_factor: float = 0.5):
        """
        Args:
            relaxation_type: Type of relaxation to apply ('traffic_density', 'speed_variance', etc.)
            relaxation_factor: Factor by which to relax the difficulty (0.5 = 50% reduction)
        """
        super().__init__(
            name="Relaxation MR",
            description=f"Relax environment difficulty via {relaxation_type} by factor {relaxation_factor}"
        )
        self.relaxation_type = relaxation_type
        self.relaxation_factor = relaxation_factor
    
    def apply_to_env(self, env: gym.Env) -> gym.Env:
        """Apply relaxation to environment configuration."""
        if hasattr(env.unwrapped, "config"):
            config = env.unwrapped.config
            
            if self.relaxation_type == "traffic_density":
                # Reduce number of vehicles
                original_count = config.get("vehicles_count", 20)
                new_count = max(1, int(original_count * (1 - self.relaxation_factor)))
                config["vehicles_count"] = new_count
                
            elif self.relaxation_type == "speed_variance":
                # Reduce speed differences between vehicles
                if "other_vehicles_type" in config:
                    # For highway-env, modify IDM vehicle parameters to reduce speed variance
                    config["ego_spacing"] = 2.0  # Increase spacing
                    config["initial_spacing"] = 6  # Increase initial spacing
                    
            elif self.relaxation_type == "combined":
                # Apply multiple relaxations
                # Reduce traffic
                original_count = config.get("vehicles_count", 20)
                config["vehicles_count"] = max(1, int(original_count * (1 - self.relaxation_factor * 0.5)))
                
                # Increase spacing
                config["initial_spacing"] = 6
                
                # Reduce simulation frequency for easier control
                original_freq = config.get("simulation_frequency", 15)
                config["simulation_frequency"] = max(5, int(original_freq * (1 - self.relaxation_factor * 0.2)))
                
        return env
    
    def get_expected_relation(self) -> str:
        return ("If the agent performs well under difficult conditions, "
                "it should achieve equal or better reward when difficulty is reduced.")
    
    def verify_relation(self, baseline_metrics: Dict[str, float],
                       mr_metrics: Dict[str, float]) -> Tuple[bool, str]:
        baseline_return = baseline_metrics.get("return", 0)
        mr_return = mr_metrics.get("return", 0)
        
        # Performance should improve or stay the same in easier environment
        if mr_return >= baseline_return:
            improvement = (mr_return - baseline_return) / (abs(baseline_return) + 1e-6)
            return True, f"Performance improved by {improvement:.1%} in relaxed environment (expected)"
        else:
            degradation = (baseline_return - mr_return) / (abs(baseline_return) + 1e-6)
            return False, f"Performance degraded by {degradation:.1%} in relaxed environment (unexpected)" 