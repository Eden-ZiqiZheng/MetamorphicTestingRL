from typing import Dict, List, Optional, Tuple, Union

import gymnasium as gym

from .agent_loader import AgentLoader
from .execution import ExecutionEngine
from .logger import TestLogger
from .mr_manager import MRManager
from .scenario_gen import ScenarioConfig, ScenarioGenerator
from ..metamorphic_relations import MetamorphicRelation


class TestFramework:
    """Main framework for metamorphic testing of RL agents."""
    
    def __init__(self, log_dir: str = "results"):
        """
        Args:
            log_dir: Directory to store test results
        """
        self.agent_loader = AgentLoader()
        self.mr_manager = MRManager()
        self.scenario_generator = ScenarioGenerator()
        self.logger = TestLogger(log_dir)
        
        self.execution_engine = ExecutionEngine(
            self.agent_loader,
            self.mr_manager,
            self.scenario_generator
        )
    
    def load_agent(self, path: str, env: Optional[gym.Env] = None):
        """Load a pre-trained agent.
        
        Args:
            path: Path to saved model
            env: Optional environment to load with
        """
        return self.agent_loader.load_agent(path, env)
    
    def add_mr(self, mr: MetamorphicRelation):
        """Add a metamorphic relation to test.
        
        Args:
            mr: The metamorphic relation
        """
        self.mr_manager.add_mr(mr)
    
    def run_tests(self,
                  config: Optional[ScenarioConfig] = None,
                  n_episodes: int = 10) -> Dict[str, Tuple[bool, str]]:
        """Run all metamorphic tests.
        
        Args:
            config: Test scenario configuration
            n_episodes: Number of episodes per test
            
        Returns:
            Dict mapping MR names to verification results
        """
        if config is None:
            config = ScenarioConfig()  # Use defaults
        
        # Start new test session
        self.logger.start_test()
        self.logger.log_config(vars(config))
        
        # Run tests
        baseline_metrics, mr_metrics = self.execution_engine.run_all_mrs(
            config, n_episodes)
        
        # Log results
        self.logger.log_baseline_metrics(baseline_metrics)
        for mr_name, metrics in mr_metrics.items():
            self.logger.log_mr_metrics(mr_name, metrics)
        
        # Verify relations
        verification_results = self.mr_manager.verify_relations(
            baseline_metrics, mr_metrics)
        
        # Log verification results
        for mr_name, (holds, explanation) in verification_results.items():
            self.logger.log_verification_result(mr_name, holds, explanation)
        
        # Save results
        self.logger.save_test_results()
        self.logger.save_metrics_summary()
        
        return verification_results
    
    def get_active_mrs(self) -> List[MetamorphicRelation]:
        """Get list of active metamorphic relations.
        
        Returns:
            List of active MRs
        """
        return self.mr_manager.get_active_mrs()
    
    def get_test_results(self) -> Dict:
        """Get results from the last test run.
        
        Returns:
            Dictionary of test results
        """
        return self.logger.get_current_test_data()


__all__ = [
    'TestFramework',
    'AgentLoader',
    'ExecutionEngine',
    'TestLogger',
    'MRManager',
    'ScenarioConfig',
    'ScenarioGenerator'
] 