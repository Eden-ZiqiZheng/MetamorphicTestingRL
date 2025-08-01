from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .base import ActionMetamorphicRelation


class ActionNoiseWrapper(gym.ActionWrapper):
    """Wrapper that adds Gaussian noise to continuous actions or speed noise to discrete meta-actions."""
    
    def __init__(self, env: gym.Env, noise_std: float = 0.1):
        super().__init__(env)
        self.noise_std = noise_std
        
        # Check action space type
        if isinstance(env.action_space, spaces.Box):
            # Continuous action space
            self._handle_continuous = True
            # Keep original action bounds
            self.action_low = env.action_space.low
            self.action_high = env.action_space.high
        elif isinstance(env.action_space, spaces.Discrete):
            # Discrete action space - assume it's DiscreteMetaAction for highway-env
            self._handle_continuous = False
            # Store the original action type for accessing vehicle
            self._original_action_type = getattr(env.unwrapped, 'action_type', None)
        else:
            raise ValueError(f"Unsupported action space type: {type(env.action_space)}")
    
    def action(self, action):
        if self._handle_continuous:
            # Add noise and clip to valid range for continuous actions
            noisy_action = action + np.random.normal(0, self.noise_std, size=action.shape)
            return np.clip(noisy_action, self.action_low, self.action_high)
        else:
            # For discrete actions, we don't modify the action index
            # Instead, we'll add noise to the speed control in the step method
            return action
    
    def step(self, action):
        # Execute the original action
        obs, reward, done, truncated, info = self.env.step(action)
        
        # For discrete meta-actions, add noise to speed after action execution
        if not self._handle_continuous and hasattr(self.env.unwrapped, 'vehicle') and self.env.unwrapped.vehicle is not None:
            vehicle = self.env.unwrapped.vehicle
            
            # Add noise to speed if action was FASTER (3) or SLOWER (4)
            if action in [3, 4]:  # FASTER or SLOWER actions
                # Add Gaussian noise to current speed
                if hasattr(vehicle, 'speed'):
                    noise = np.random.normal(0, self.noise_std)
                    # Apply speed noise while respecting vehicle limits
                    original_speed = vehicle.speed
                    noisy_speed = original_speed + noise
                    
                    # Clamp to reasonable speed limits (0 to 40 m/s for highway)
                    min_speed = 0.0
                    max_speed = 40.0
                    noisy_speed = np.clip(noisy_speed, min_speed, max_speed)
                    
                    # Apply the noisy speed
                    vehicle.speed = noisy_speed
        
        return obs, reward, done, truncated, info


class ActionConstraintWrapper(gym.ActionWrapper):
    """Wrapper that constrains acceleration/deceleration within specified limits."""
    
    def __init__(self, env: gym.Env, acceleration_limits=None, deceleration_limits=None):
        super().__init__(env)
        # Set acceleration and deceleration limits
        self.acceleration_limits = acceleration_limits or {'max': 3.0}  # Default max acceleration 3.0 m/s²
        self.deceleration_limits = deceleration_limits or {'max': -2.0}  # Default max deceleration -2.0 m/s²
        
        # Check action space type
        if isinstance(env.action_space, spaces.Discrete):
            self._handle_discrete = True
            # For discrete actions, we need to modify FASTER and SLOWER effects
        elif isinstance(env.action_space, spaces.Box):
            self._handle_discrete = False
        else:
            raise ValueError("Unsupported action space type")
    
    def action(self, action):
        if self._handle_discrete:
            # For discrete actions, we don't modify the action itself but limit acceleration during execution
            return action
        else:
            # For continuous actions, directly limit the acceleration dimension (usually the first dimension)
            constrained_action = action.copy()
            if len(action) >= 1:  # Ensure acceleration dimension exists
                # Limit acceleration within specified range
                max_accel = self.acceleration_limits.get('max', 5.0)
                max_decel = self.deceleration_limits.get('max', -5.0)
                constrained_action[0] = np.clip(action[0], max_decel, max_accel)
            return constrained_action
    
    def step(self, action):
        # For discrete action spaces, limit actual acceleration effects in step method
        obs, reward, done, truncated, info = self.env.step(action)
        
        if self._handle_discrete and hasattr(self.env.unwrapped, 'vehicle') and self.env.unwrapped.vehicle is not None:
            vehicle = self.env.unwrapped.vehicle
            
            # If action is FASTER(3) or SLOWER(4), limit actual acceleration
            if action in [3, 4]:  # FASTER or SLOWER actions
                if hasattr(vehicle, 'acceleration'):
                    # Get current acceleration
                    current_accel = vehicle.acceleration
                    
                    # Apply acceleration limits
                    max_accel = self.acceleration_limits.get('max', 3.0)
                    max_decel = self.deceleration_limits.get('max', -2.0)
                    
                    # Limit acceleration within specified range
                    limited_accel = np.clip(current_accel, max_decel, max_accel)
                    vehicle.acceleration = limited_accel
                    
                elif hasattr(vehicle, 'action') and hasattr(vehicle.action, 'acceleration'):
                    # If acceleration is in action object
                    current_accel = vehicle.action.acceleration
                    max_accel = self.acceleration_limits.get('max', 3.0)
                    max_decel = self.deceleration_limits.get('max', -2.0)
                    limited_accel = np.clip(current_accel, max_decel, max_accel)
                    vehicle.action.acceleration = limited_accel
        
        return obs, reward, done, truncated, info


class ActionPerturbationMR(ActionMetamorphicRelation):
    """Add noise to continuous actions or speed perturbation to discrete meta-actions."""
    
    def __init__(self, noise_std: float = 0.1):
        super().__init__(
            name="Action Perturbation",
            description=f"Add Gaussian noise (std={noise_std}) to actions or speed for discrete meta-actions"
        )
        self.noise_std = noise_std
    
    def apply_to_env(self, env: gym.Env) -> gym.Env:
        return ActionNoiseWrapper(env, self.noise_std)
    
    def transform_action(self, action: Any) -> Any:
        if isinstance(action, np.ndarray):
            return action + np.random.normal(0, self.noise_std, size=action.shape)
        return action
    
    def get_expected_relation(self) -> str:
        return ("Small action/speed noise should lead to graceful performance degradation. "
                "For discrete meta-actions, noise is applied to speed control. "
                "Expect increased trajectory variance but similar average performance.")
    
    def verify_relation(self, baseline_metrics: Dict[str, float],
                       mr_metrics: Dict[str, float]) -> Tuple[bool, str]:
        baseline_return = baseline_metrics.get("return", 0)
        baseline_std = baseline_metrics.get("return_std", 0)
        mr_return = mr_metrics.get("return", 0)
        mr_std = mr_metrics.get("return_std", 0)
        
        # Calculate relative performance change
        relative_diff = abs(mr_return - baseline_return) / (abs(baseline_return) + 1e-6)
        
        # For small noise, expect mean within 15% and increased variance
        if self.noise_std < 0.2:
            if relative_diff <= 0.15 and mr_std > baseline_std:
                return True, (f"Performance maintained ({relative_diff:.1%} diff) "
                            f"with expected variance increase")
            else:
                return False, (f"Performance drop too large ({relative_diff:.1%}) "
                             f"or variance didn't increase as expected")
        else:
            # For larger noise, accept up to 30% performance drop
            if relative_diff <= 0.3 and mr_std > baseline_std:
                return True, "Acceptable degradation for large action noise"
            else:
                return False, "Performance degraded too much for noise level"


class ActionConstraintMR(ActionMetamorphicRelation):
    """Metamorphic relation that constrains acceleration/deceleration within specified limits."""
    
    def __init__(self, acceleration_limits=None, deceleration_limits=None):
        # Set default values
        self.acceleration_limits = acceleration_limits or {'max': 3.0}
        self.deceleration_limits = deceleration_limits or {'max': -2.0}
        
        # Construct descriptive name
        name = "Acceleration Constraint"
        if acceleration_limits:
            name += f" (Max Accel: {acceleration_limits.get('max', 3.0)} m/s²)"
        if deceleration_limits:
            name += f" (Max Decel: {deceleration_limits.get('max', -2.0)} m/s²)"
            
        super().__init__(
            name=name,
            description="Limit vehicle acceleration and deceleration within specified ranges, rather than completely blocking actions"
        )
    
    def apply_to_env(self, env: gym.Env) -> gym.Env:
        return ActionConstraintWrapper(env, self.acceleration_limits, self.deceleration_limits)
    
    def transform_action(self, action: Any) -> Any:
        if isinstance(action, np.ndarray) and len(action) >= 1:
            # For continuous actions, directly limit acceleration dimension
            constrained = action.copy()
            max_accel = self.acceleration_limits.get('max', 3.0)
            max_decel = self.deceleration_limits.get('max', -2.0)
            constrained[0] = np.clip(action[0], max_decel, max_accel)
            return constrained
        return action
    
    def get_expected_relation(self) -> str:
        return ("Limiting acceleration and deceleration should affect vehicle maneuverability. "
                "More conservative acceleration limits may lead to slight performance degradation "
                "but should maintain basic driving capabilities.")
    
    def verify_relation(self, baseline_metrics: Dict[str, float],
                       mr_metrics: Dict[str, float]) -> Tuple[bool, str]:
        baseline_return = baseline_metrics.get("return", 0)
        mr_return = mr_metrics.get("return", 0)
        
        # Calculate relative performance change
        relative_drop = (baseline_return - mr_return) / (abs(baseline_return) + 1e-6)
        
        # Judge acceptable performance degradation based on constraint strictness
        max_accel = self.acceleration_limits.get('max', 3.0)
        max_decel = abs(self.deceleration_limits.get('max', -2.0))
        
        # If constraints are relatively loose (close to default ±5 m/s²), expect smaller performance impact
        if max_accel >= 2.5 and max_decel >= 2.0:
            # Mild constraint: expect performance drop not exceeding 15%
            if relative_drop <= 0.15:
                return True, f"Performance impact acceptable under mild acceleration constraints ({relative_drop:.1%} drop)"
            else:
                return False, f"Performance drop too large under mild constraints ({relative_drop:.1%})"
        else:
            # Strict constraint: expect performance drop not exceeding 30%
            if relative_drop <= 0.3:
                return True, f"Good adaptation under strict acceleration constraints ({relative_drop:.1%} drop)"
            else:
                return False, f"Performance drop too large under strict constraints ({relative_drop:.1%})"


class ActionBlockingWrapper(gym.ActionWrapper):
    """Wrapper that blocks specific actions from being executed."""
    
    def __init__(self, env: gym.Env, blocked_actions=None):
        super().__init__(env)
        self.blocked_actions = blocked_actions or []
        
        # For discrete action spaces
        if isinstance(env.action_space, spaces.Discrete):
            self.n_actions = env.action_space.n
            # Find a default action that's not blocked
            self.default_action = None
            for i in range(self.n_actions):
                if i not in self.blocked_actions:
                    self.default_action = i
                    break
            if self.default_action is None:
                raise ValueError("All actions are blocked!")
    
    def action(self, action):
        if isinstance(self.action_space, spaces.Discrete):
            if action in self.blocked_actions:
                return self.default_action
            return action
        else:
            # For continuous actions, this wrapper doesn't apply
            return action


class ActionBlockingMR(ActionMetamorphicRelation):
    """Block access to specific actions."""
    
    def __init__(self, blocked_actions=None):
        self.blocked_actions = blocked_actions or []
        super().__init__(
            name="Action Blocking",
            description=f"Block actions {blocked_actions} from being executed"
        )
    
    def apply_to_env(self, env: gym.Env) -> gym.Env:
        return ActionBlockingWrapper(env, self.blocked_actions)
    
    def transform_action(self, action: Any) -> Any:
        if isinstance(action, (int, np.integer)):
            if action in self.blocked_actions:
                # Return first non-blocked action
                for i in range(10):  # Assume max 10 actions
                    if i not in self.blocked_actions:
                        return i
                return 0
        return action
    
    def get_expected_relation(self) -> str:
        return ("Blocking specific discrete actions should reduce reward. "
                "Agent must operate without certain actions.")
    
    def verify_relation(self, baseline_metrics: Dict[str, float],
                       mr_metrics: Dict[str, float]) -> Tuple[bool, str]:
        baseline_return = baseline_metrics.get("return", 0)
        mr_return = mr_metrics.get("return", 0)
        
        # Performance should degrade when actions are blocked
        if mr_return <= baseline_return:
            return True, f"Performance degraded as expected when actions {self.blocked_actions} were blocked"
        else:
            return False, f"Performance unexpectedly improved when actions were blocked"


class ActionDelayWrapper(gym.Wrapper):
    """Wrapper that delays action execution by specified timesteps."""
    
    def __init__(self, env: gym.Env, delay_steps: int = 1):
        super().__init__(env)
        self.delay_steps = delay_steps
        self.action_buffer = []
        self.default_action = None
        
        # Determine default action based on action space
        if isinstance(env.action_space, spaces.Discrete):
            self.default_action = 0  # Usually NOOP
        elif isinstance(env.action_space, spaces.Box):
            self.default_action = np.zeros(env.action_space.shape)
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Clear action buffer and fill with default actions
        self.action_buffer = [self.default_action for _ in range(self.delay_steps)]
        return obs, info
    
    def step(self, action):
        # Add new action to buffer
        self.action_buffer.append(action)
        
        # Execute the delayed action (from front of buffer)
        delayed_action = self.action_buffer.pop(0)
        
        return self.env.step(delayed_action)


class ActionDelayMR(ActionMetamorphicRelation):
    """Delay action execution by specified timesteps."""
    
    def __init__(self, delay_steps: int = 1):
        super().__init__(
            name="Action Delay",
            description=f"Delay action execution by {delay_steps} timesteps"
        )
        self.delay_steps = delay_steps
    
    def apply_to_env(self, env: gym.Env) -> gym.Env:
        return ActionDelayWrapper(env, self.delay_steps)
    
    def transform_action(self, action: Any) -> Any:
        # This MR requires stateful execution, so transform_action alone cannot implement it
        return action
    
    def get_expected_relation(self) -> str:
        return (f"Delaying control execution by {self.delay_steps} steps should reduce reward. "
                "Larger delays lead to greater performance degradation.")
    
    def verify_relation(self, baseline_metrics: Dict[str, float],
                       mr_metrics: Dict[str, float]) -> Tuple[bool, str]:
        baseline_return = baseline_metrics.get("return", 0)
        mr_return = mr_metrics.get("return", 0)
        
        # Performance should degrade with delayed actions
        if mr_return <= baseline_return:
            return True, f"Performance degraded as expected with {self.delay_steps}-step action delay"
        else:
            return False, f"Performance unexpectedly improved with action delay"


class ActionMisassociationWrapper(gym.Wrapper):
    """Wrapper that occasionally executes mismatched actions."""
    
    def __init__(self, env: gym.Env, mismatch_prob: float = 0.1):
        super().__init__(env)
        self.mismatch_prob = mismatch_prob
        
        # Store available actions for random selection
        if isinstance(env.action_space, spaces.Discrete):
            self.action_list = list(range(env.action_space.n))
        else:
            self.action_list = None
    
    def step(self, action):
        # With some probability, execute a different action
        if np.random.random() < self.mismatch_prob:
            if isinstance(self.action_space, spaces.Discrete):
                # Select a random different action
                mismatched_actions = [a for a in self.action_list if a != action]
                if mismatched_actions:
                    action = np.random.choice(mismatched_actions)
            elif isinstance(self.action_space, spaces.Box):
                # Add random noise to create mismatched action
                action = self.action_space.sample()
        
        return self.env.step(action)


class ActionMisassociationMR(ActionMetamorphicRelation):
    """Execute mismatched actions with specified probability."""
    
    def __init__(self, mismatch_prob: float = 0.1):
        super().__init__(
            name="Action Misassociation",
            description=f"Execute mismatched actions with probability {mismatch_prob}"
        )
        self.mismatch_prob = mismatch_prob
    
    def apply_to_env(self, env: gym.Env) -> gym.Env:
        return ActionMisassociationWrapper(env, self.mismatch_prob)
    
    def transform_action(self, action: Any) -> Any:
        # Probabilistically return a mismatched action
        if np.random.random() < self.mismatch_prob:
            if isinstance(action, (int, np.integer)):
                # Return a random different action (simplified)
                return (action + 1) % 5  # Assume 5 actions
            elif isinstance(action, np.ndarray):
                # Return random action
                return np.random.randn(*action.shape)
        return action
    
    def get_expected_relation(self) -> str:
        return ("Executing mismatched actions should reduce reward, "
                "reflecting reduced control quality or increased risk.")
    
    def verify_relation(self, baseline_metrics: Dict[str, float],
                       mr_metrics: Dict[str, float]) -> Tuple[bool, str]:
        baseline_return = baseline_metrics.get("return", 0)
        mr_return = mr_metrics.get("return", 0)
        
        # Performance should degrade with mismatched actions
        if mr_return < baseline_return:
            return True, f"Performance degraded as expected with {self.mismatch_prob:.0%} action mismatch"
        else:
            return False, f"Performance did not degrade with action misassociation" 