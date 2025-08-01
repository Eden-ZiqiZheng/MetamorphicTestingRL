from typing import Dict, List, Optional, Type

import gymnasium as gym

from ..metamorphic_relations.base import MetamorphicRelation


class MRManager:
    """Manages the collection and application of metamorphic relations."""
    
    def __init__(self):
        self.mrs: Dict[str, MetamorphicRelation] = {}
        self._active_mrs: List[str] = []
    
    def add_mr(self, mr: MetamorphicRelation):
        """Add a metamorphic relation to the manager.
        
        Args:
            mr: The metamorphic relation to add
        """
        self.mrs[mr.name] = mr
        if mr.is_enabled:
            self._active_mrs.append(mr.name)
    
    def remove_mr(self, mr_name: str):
        """Remove a metamorphic relation from the manager.
        
        Args:
            mr_name: Name of the MR to remove
        """
        if mr_name in self._active_mrs:
            self._active_mrs.remove(mr_name)
        self.mrs.pop(mr_name, None)
    
    def enable_mr(self, mr_name: str):
        """Enable a metamorphic relation.
        
        Args:
            mr_name: Name of the MR to enable
        """
        if mr_name in self.mrs:
            self.mrs[mr_name].enable()
            if mr_name not in self._active_mrs:
                self._active_mrs.append(mr_name)
    
    def disable_mr(self, mr_name: str):
        """Disable a metamorphic relation.
        
        Args:
            mr_name: Name of the MR to disable
        """
        if mr_name in self.mrs:
            self.mrs[mr_name].disable()
            if mr_name in self._active_mrs:
                self._active_mrs.remove(mr_name)
    
    def get_active_mrs(self) -> List[MetamorphicRelation]:
        """Get list of currently active metamorphic relations.
        
        Returns:
            List of active MRs
        """
        return [self.mrs[name] for name in self._active_mrs]
    
    def get_mr(self, mr_name: str) -> Optional[MetamorphicRelation]:
        """Get a specific metamorphic relation by name.
        
        Args:
            mr_name: Name of the MR to get
            
        Returns:
            The requested MR or None if not found
        """
        return self.mrs.get(mr_name)
    
    def apply_mr_to_env(self, env: gym.Env, mr_name: str) -> gym.Env:
        """Apply a specific metamorphic relation to an environment.
        
        Args:
            env: The environment to modify
            mr_name: Name of the MR to apply
            
        Returns:
            Modified environment
            
        Raises:
            ValueError: If MR not found
        """
        if mr_name not in self.mrs:
            raise ValueError(f"Unknown MR: {mr_name}")
        return self.mrs[mr_name].apply_to_env(env)
    
    def apply_active_mrs_to_env(self, env: gym.Env) -> gym.Env:
        """Apply all active metamorphic relations to an environment.
        
        Args:
            env: The environment to modify
            
        Returns:
            Modified environment with all active MRs applied
        """
        modified_env = env
        for mr_name in self._active_mrs:
            modified_env = self.apply_mr_to_env(modified_env, mr_name)
        return modified_env
    
    def verify_relations(self, baseline_metrics: Dict[str, float],
                        mr_metrics: Dict[str, Dict[str, float]]) -> Dict[str, tuple]:
        """Verify if metamorphic relations hold for given metrics.
        
        Args:
            baseline_metrics: Metrics from baseline run
            mr_metrics: Dict mapping MR names to their metrics
            
        Returns:
            Dict mapping MR names to (holds, explanation) tuples
        """
        results = {}
        for mr_name, mr in self.mrs.items():
            if mr_name in mr_metrics:
                results[mr_name] = mr.verify_relation(baseline_metrics, mr_metrics[mr_name])
        return results
    
    def get_mr_descriptions(self) -> Dict[str, str]:
        """Get descriptions of all metamorphic relations.
        
        Returns:
            Dict mapping MR names to their descriptions
        """
        return {name: mr.description for name, mr in self.mrs.items()}
    
    def get_expected_relations(self) -> Dict[str, str]:
        """Get expected relations for all MRs.
        
        Returns:
            Dict mapping MR names to their expected relations
        """
        return {name: mr.get_expected_relation() for name, mr in self.mrs.items()} 