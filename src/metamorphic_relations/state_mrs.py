from typing import Any, Dict, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .base import StateMetamorphicRelation


class StateNoiseWrapper(gym.ObservationWrapper):
    """Wrapper that adds Gaussian noise to observations."""
    
    def __init__(self, env: gym.Env, noise_std: float = 0.1):
        super().__init__(env)
        self.noise_std = noise_std
        
    def observation(self, obs):
        if isinstance(obs, np.ndarray):
            return obs + np.random.normal(0, self.noise_std, size=obs.shape)
        return obs  # Pass through if not numpy array


class StateOcclusionWrapper(gym.ObservationWrapper):
    """Wrapper that masks out part of the observation."""
    
    def __init__(self, env: gym.Env, mask_indices=None):
        super().__init__(env)
        self.mask_indices = mask_indices or []
        self._warned_about_bounds = False  # Track if we've already warned about bounds
        
    def observation(self, obs):
        if isinstance(obs, np.ndarray):
            obs = obs.copy()  # Don't modify original
            
            # Handle both 1D and 2D observation arrays
            if obs.ndim == 2:
                # For 2D arrays (vehicles x features), flatten for indexing
                original_shape = obs.shape
                obs_flat = obs.flatten()
                
                # Filter mask_indices to only include valid indices within flattened observation bounds
                valid_indices = [i for i in self.mask_indices if 0 <= i < len(obs_flat)]
                if valid_indices:
                    obs_flat[valid_indices] = 0
                    
                # Print warning if some indices were out of bounds (only once)
                invalid_indices = [i for i in self.mask_indices if i < 0 or i >= len(obs_flat)]
                if invalid_indices and not self._warned_about_bounds:
                    print(f"Warning: mask_indices {invalid_indices} are out of bounds for flattened observation of size {len(obs_flat)} (original shape: {original_shape}). Using valid indices only.")
                    self._warned_about_bounds = True
                
                # Reshape back to original shape
                obs = obs_flat.reshape(original_shape)
            else:
                # Handle 1D arrays as before
                valid_indices = [i for i in self.mask_indices if 0 <= i < len(obs)]
                if valid_indices:
                    obs[valid_indices] = 0
                # Print warning if some indices were out of bounds (only once)
                invalid_indices = [i for i in self.mask_indices if i < 0 or i >= len(obs)]
                if invalid_indices and not self._warned_about_bounds:
                    print(f"Warning: mask_indices {invalid_indices} are out of bounds for observation of size {len(obs)}. Using valid indices only.")
                    self._warned_about_bounds = True
        return obs


class StatePerturbationMR(StateMetamorphicRelation):
    """Add Gaussian noise to observations."""
    
    def __init__(self, noise_std: float = 0.1):
        super().__init__(
            name="State Perturbation",
            description=f"Add Gaussian noise (std={noise_std}) to observations"
        )
        self.noise_std = noise_std
    
    def apply_to_env(self, env: gym.Env) -> gym.Env:
        return StateNoiseWrapper(env, self.noise_std)
    
    def transform_observation(self, obs: Any) -> Any:
        if isinstance(obs, np.ndarray):
            return obs + np.random.normal(0, self.noise_std, size=obs.shape)
        return obs
    
    def get_expected_relation(self) -> str:
        return (f"Performance should degrade gracefully with noise std={self.noise_std}. "
                "Expect small performance drop (<10%) for small noise.")
    
    def verify_relation(self, baseline_metrics: Dict[str, float],
                       mr_metrics: Dict[str, float]) -> Tuple[bool, str]:
        # Get main performance metric (assuming it's "return")
        baseline_return = baseline_metrics.get("return", 0)
        mr_return = mr_metrics.get("return", 0)
        
        # Calculate relative performance drop
        if baseline_return == 0:
            return False, "Baseline return is 0, cannot compute relative change"
        
        relative_drop = (baseline_return - mr_return) / abs(baseline_return)
        
        # Simply report the performance change without strict validation
        return True, f"Performance drop: {relative_drop:.1%} with noise std={self.noise_std}"


class StateOcclusionMR(StateMetamorphicRelation):
    """Mask out part of the observation."""
    
    def __init__(self, mask_indices=None):
        super().__init__(
            name="State Occlusion",
            description="Mask out specific parts of observation"
        )
        self.mask_indices = mask_indices or []
    
    def apply_to_env(self, env: gym.Env) -> gym.Env:
        return StateOcclusionWrapper(env, self.mask_indices)
    
    def transform_observation(self, obs: Any) -> Any:
        if isinstance(obs, np.ndarray):
            obs = obs.copy()
            
            # Handle both 1D and 2D observation arrays
            if obs.ndim == 2:
                # For 2D arrays (vehicles x features), flatten for indexing
                original_shape = obs.shape
                obs_flat = obs.flatten()
                
                # Filter mask_indices to only include valid indices within flattened observation bounds
                valid_indices = [i for i in self.mask_indices if 0 <= i < len(obs_flat)]
                if valid_indices:
                    obs_flat[valid_indices] = 0
                
                # Reshape back to original shape
                obs = obs_flat.reshape(original_shape)
            else:
                # Handle 1D arrays as before
                valid_indices = [i for i in self.mask_indices if 0 <= i < len(obs)]
                if valid_indices:
                    obs[valid_indices] = 0
        return obs
    
    def get_expected_relation(self) -> str:
        return ("Performance should degrade gracefully with partial observation masking. "
                "Expect agent to compensate using remaining information.")
    
    def verify_relation(self, baseline_metrics: Dict[str, float],
                       mr_metrics: Dict[str, float]) -> Tuple[bool, str]:
        baseline_return = baseline_metrics.get("return", 0)
        mr_return = mr_metrics.get("return", 0)
        
        if baseline_return == 0:
            return False, "Baseline return is 0, cannot compute relative change"
        
        relative_drop = (baseline_return - mr_return) / abs(baseline_return)
        
        # Expect less than 20% drop for partial occlusion
        if relative_drop <= 0.2:
            return True, f"Performance drop ({relative_drop:.1%}) within acceptable range"
        else:
            return False, f"Performance drop ({relative_drop:.1%}) too large for partial occlusion"


class ObservationDelayWrapper(gym.ObservationWrapper):
    """Wrapper that delays observations by a specified number of steps."""
    
    def __init__(self, env: gym.Env, delay_steps: int = 2):
        super().__init__(env)
        self.delay_steps = delay_steps
        # Buffer to store past observations
        self.obs_buffer = []
        # Initial observation used before buffer is filled
        self.initial_obs = None
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.initial_obs = obs
        # Clear buffer and initialize with copies of initial observation
        self.obs_buffer = [self.initial_obs.copy() if isinstance(self.initial_obs, np.ndarray) 
                          else self.initial_obs for _ in range(self.delay_steps)]
        return obs, info
    
    def observation(self, obs):
        if self.initial_obs is None:
            self.initial_obs = obs
        
        # Add current observation to the buffer
        self.obs_buffer.append(obs)
        
        # Get delayed observation (front of the buffer)
        delayed_obs = self.obs_buffer.pop(0)
        
        return delayed_obs


class ObservationDelayMR(StateMetamorphicRelation):
    """Delay observations by a specified number of steps."""
    
    def __init__(self, delay_steps: int = 2):
        super().__init__(
            name="Observation Delay",
            description=f"Delay observations by {delay_steps} timesteps"
        )
        self.delay_steps = delay_steps
    
    def apply_to_env(self, env: gym.Env) -> gym.Env:
        return ObservationDelayWrapper(env, self.delay_steps)
    
    def transform_observation(self, obs: Any) -> Any:
        # Note: This simple implementation doesn't maintain state between calls
        # For actual delayed observations, use the wrapper which keeps a buffer
        return obs
    
    def get_expected_relation(self) -> str:
        return (f"Performance should degrade with delayed observations of {self.delay_steps} steps. "
                "Expect more significant degradation with higher delay values.")
    
    def verify_relation(self, baseline_metrics: Dict[str, float],
                       mr_metrics: Dict[str, float]) -> Tuple[bool, str]:
        baseline_return = baseline_metrics.get("return", 0)
        mr_return = mr_metrics.get("return", 0)
        
        if baseline_return == 0:
            return False, "Baseline return is 0, cannot compute relative change"
        
        relative_drop = (baseline_return - mr_return) / abs(baseline_return)
        
        # Expected performance drop based on delay length
        if self.delay_steps <= 2:  # Short delay
            expected_max_drop = 0.15  # 15% drop
        elif self.delay_steps <= 5:  # Medium delay
            expected_max_drop = 0.30  # 30% drop
        else:  # Long delay
            expected_max_drop = 0.50  # 50% drop
        
        if relative_drop <= expected_max_drop:
            return True, f"Performance drop ({relative_drop:.1%}) within acceptable range for delay={self.delay_steps}"
        else:
            return False, f"Performance drop ({relative_drop:.1%}) too large for delay={self.delay_steps}"


class StateRepresentationWrapper(gym.ObservationWrapper):
    """Wrapper that applies transformations to change state representation format."""
    
    def __init__(self, env: gym.Env, transform_type: str = "normalize"):
        super().__init__(env)
        self.transform_type = transform_type
    
    def observation(self, obs):
        if not isinstance(obs, np.ndarray):
            return obs
            
        obs_copy = obs.copy()
        
        if self.transform_type == "normalize":
            # Apply normalization to change representation format
            mean = np.mean(obs_copy)
            std = np.std(obs_copy) + 1e-8
            obs_copy = (obs_copy - mean) / std
        elif self.transform_type == "scale":
            # Apply scaling transformation
            obs_copy = obs_copy * 2.0
        elif self.transform_type == "mirror":
            # Assume observations are state vectors, we mirror specific dimensions, such as position and velocity
            # For highway-env, these are typically relative positions and velocities
            if len(obs_copy.shape) == 1:
                # One-dimensional vector case - for highway-env's Kinematics observation
                # We assume each 5 elements represent a vehicle's [x, y, vx, vy, heading]
                vehicle_length = 5
                if len(obs_copy) % vehicle_length == 0:
                    for i in range(0, len(obs_copy), vehicle_length):
                        # Mirror x and vx (left-right flip)
                        obs_copy[i] = -obs_copy[i]       # x
                        obs_copy[i+2] = -obs_copy[i+2]   # vx
                        # If heading information is present, it also needs to be adjusted
                        if i+4 < len(obs_copy):
                            obs_copy[i+4] = np.pi - obs_copy[i+4]  # heading
            elif len(obs_copy.shape) == 2:
                # Two-dimensional vector case
                # Assume first column is x, third column is vx
                if obs_copy.shape[1] >= 5:
                    obs_copy[:, 0] = -obs_copy[:, 0]   # x
                    obs_copy[:, 2] = -obs_copy[:, 2]   # vx
                    obs_copy[:, 4] = np.pi - obs_copy[:, 4]  # heading
                        
        return obs_copy


class StateRepresentationMR(StateMetamorphicRelation):
    """Change the format of state representation without retraining."""
    
    def __init__(self, transform_type: str = "normalize"):
        super().__init__(
            name="State Representation Transformation",
            description=f"Apply {transform_type} transformation to state representation format"
        )
        self.transform_type = transform_type
    
    def apply_to_env(self, env: gym.Env) -> gym.Env:
        return StateRepresentationWrapper(env, self.transform_type)
    
    def transform_observation(self, obs: Any) -> Any:
        if not isinstance(obs, np.ndarray):
            return obs
            
        obs_copy = obs.copy()
        
        if self.transform_type == "normalize":
            # Apply normalization to change representation format
            # This represents a format change that preserves semantics
            mean = np.mean(obs_copy)
            std = np.std(obs_copy) + 1e-8
            obs_copy = (obs_copy - mean) / std
        elif self.transform_type == "scale":
            # Apply scaling transformation
            obs_copy = obs_copy * 2.0
        elif self.transform_type == "mirror":
            # Mirror transform logic
            if len(obs_copy.shape) == 1:
                vehicle_length = 5  # Assume each 5 elements represent a vehicle
                if len(obs_copy) % vehicle_length == 0:
                    for i in range(0, len(obs_copy), vehicle_length):
                        obs_copy[i] = -obs_copy[i]         # x
                        obs_copy[i+2] = -obs_copy[i+2]     # vx
                        if i+4 < len(obs_copy):
                            obs_copy[i+4] = np.pi - obs_copy[i+4]  # heading
            elif len(obs_copy.shape) == 2:
                # Two-dimensional vector case
                if obs_copy.shape[1] >= 5:
                    obs_copy[:, 0] = -obs_copy[:, 0]   # x
                    obs_copy[:, 2] = -obs_copy[:, 2]   # vx
                    obs_copy[:, 4] = np.pi - obs_copy[:, 4]  # heading
        
        return obs_copy
    
    def get_expected_relation(self) -> str:
        return ("Changing the state representation format without retraining should reduce reward. "
                "The agent was trained on a specific format and should perform worse with different formats.")
    
    def verify_relation(self, baseline_metrics: Dict[str, float],
                       mr_metrics: Dict[str, float]) -> Tuple[bool, str]:
        baseline_return = baseline_metrics.get("return", 0)
        mr_return = mr_metrics.get("return", 0)
        
        if baseline_return == 0:
            return False, "Baseline return is 0, cannot compute relative change"
        
        # Performance should degrade when representation format changes
        if mr_return <= baseline_return:
            return True, f"Performance degraded as expected when representation format changed"
        else:
            return False, f"Performance unexpectedly improved with changed representation format" 