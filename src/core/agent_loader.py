from typing import Optional, Union

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm


class AgentLoader:
    """Utility class for loading and managing RL agents."""
    
    def __init__(self):
        self.agent: Optional[BaseAlgorithm] = None
        self.env: Optional[gym.Env] = None
    
    def load_agent(self, path: str, env: Optional[gym.Env] = None) -> BaseAlgorithm:
        """Load a pre-trained agent from file.
        
        Args:
            path: Path to the saved model file
            env: Optional environment to load the agent with
            
        Returns:
            The loaded agent
        """
        self.agent = PPO.load(path, env=env)
        self.env = env
        return self.agent
    
    def create_agent(self, env: gym.Env, **kwargs) -> BaseAlgorithm:
        """Create a new agent for training.
        
        Args:
            env: The environment to train on
            **kwargs: Additional arguments for PPO constructor
            
        Returns:
            The created agent
        """
        self.agent = PPO("MlpPolicy", env, **kwargs)
        self.env = env
        return self.agent
    
    def save_agent(self, path: str):
        """Save the current agent to file.
        
        Args:
            path: Path to save the model to
        """
        if self.agent is None:
            raise ValueError("No agent loaded to save")
        self.agent.save(path)
    
    def get_agent(self) -> BaseAlgorithm:
        """Get the currently loaded agent.
        
        Returns:
            The current agent
            
        Raises:
            ValueError: If no agent is loaded
        """
        if self.agent is None:
            raise ValueError("No agent loaded")
        return self.agent
    
    def predict(self, observation: Union[list, dict], deterministic: bool = True):
        """Get action from the agent for given observation.
        
        Args:
            observation: The environment observation
            deterministic: Whether to use deterministic action selection
            
        Returns:
            action, state tuple from agent.predict()
            
        Raises:
            ValueError: If no agent is loaded
        """
        if self.agent is None:
            raise ValueError("No agent loaded")
        return self.agent.predict(observation, deterministic=deterministic) 