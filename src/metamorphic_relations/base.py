from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np


class MetamorphicRelation(ABC):
    """Base class for all metamorphic relations."""
    
    def __init__(self, name: str, description: str):
        """Initialize a metamorphic relation.
        
        Args:
            name: Name of the metamorphic relation
            description: Description of what this MR tests and expects
        """
        self.name = name
        self.description = description
        self._enabled = True
    
    @abstractmethod
    def apply_to_env(self, env: gym.Env) -> gym.Env:
        """Apply this metamorphic relation to an environment.
        
        Args:
            env: The original environment
            
        Returns:
            A wrapped environment implementing this MR
        """
        pass
    
    @abstractmethod
    def get_expected_relation(self) -> str:
        """Get the expected relationship between original and transformed results.
        
        Returns:
            A string describing what we expect (e.g. "performance should be no worse")
        """
        pass
    
    @abstractmethod
    def verify_relation(self, baseline_metrics: Dict[str, float],
                       mr_metrics: Dict[str, float]) -> Tuple[bool, str]:
        """Verify if the metamorphic relation holds.
        
        Args:
            baseline_metrics: Metrics from baseline run
            mr_metrics: Metrics from run with this MR applied
            
        Returns:
            (holds, explanation) tuple - whether relation holds and why/why not
        """
        pass
    
    def enable(self):
        """Enable this metamorphic relation."""
        self._enabled = True
    
    def disable(self):
        """Disable this metamorphic relation."""
        self._enabled = False
    
    @property
    def is_enabled(self) -> bool:
        """Check if this MR is enabled."""
        return self._enabled


class StateMetamorphicRelation(MetamorphicRelation):
    """Base class for state/observation-level metamorphic relations."""
    
    def __init__(self, name: str, description: str):
        super().__init__(name, description)
    
    @abstractmethod
    def transform_observation(self, obs: Any) -> Any:
        """Transform an observation according to this MR.
        
        Args:
            obs: Original observation from environment
            
        Returns:
            Transformed observation
        """
        pass


class ActionMetamorphicRelation(MetamorphicRelation):
    """Base class for action-level metamorphic relations."""
    
    def __init__(self, name: str, description: str):
        super().__init__(name, description)
    
    @abstractmethod
    def transform_action(self, action: Any) -> Any:
        """Transform an action according to this MR.
        
        Args:
            action: Original action from agent
            
        Returns:
            Transformed action
        """
        pass 