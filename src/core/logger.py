import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd


class TestLogger:
    """Logger for metamorphic testing results."""
    
    def __init__(self, log_dir: str = "results"):
        """
        Args:
            log_dir: Directory to store log files
        """
        self.log_dir = log_dir
        self.current_test_id = None
        self.current_test_data = {}
        
        # Create log directory if it doesn't exist
        os.makedirs(log_dir, exist_ok=True)
    
    def start_test(self, test_id: Optional[str] = None):
        """Start a new test session.
        
        Args:
            test_id: Optional identifier for the test session
        """
        if test_id is None:
            test_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self.current_test_id = test_id
        self.current_test_data = {
            "test_id": test_id,
            "timestamp": datetime.now().isoformat(),
            "baseline": {},
            "mr_results": {},
            "verification": {}
        }
    
    def log_config(self, config: Dict[str, Any]):
        """Log test configuration.
        
        Args:
            config: Configuration dictionary
        """
        self._ensure_test_started()
        self.current_test_data["config"] = config
    
    def log_baseline_metrics(self, metrics: Dict[str, float]):
        """Log baseline run metrics.
        
        Args:
            metrics: Dictionary of metric values
        """
        self._ensure_test_started()
        self.current_test_data["baseline"] = metrics
    
    def log_mr_metrics(self, mr_name: str, metrics: Dict[str, float]):
        """Log metrics for a specific metamorphic relation test.
        
        Args:
            mr_name: Name of the metamorphic relation
            metrics: Dictionary of metric values
        """
        self._ensure_test_started()
        if "mr_results" not in self.current_test_data:
            self.current_test_data["mr_results"] = {}
        self.current_test_data["mr_results"][mr_name] = metrics
    
    def log_verification_result(self, mr_name: str, holds: bool, explanation: str):
        """Log verification result for a metamorphic relation.
        
        Args:
            mr_name: Name of the metamorphic relation
            holds: Whether the relation holds
            explanation: Explanation of the verification result
        """
        self._ensure_test_started()
        if "verification" not in self.current_test_data:
            self.current_test_data["verification"] = {}
        self.current_test_data["verification"][mr_name] = {
            "holds": holds,
            "explanation": explanation
        }
    
    def log_episode_data(self, episode_id: int, data: Dict[str, Any]):
        """Log detailed data from a single episode.
        
        Args:
            episode_id: Episode identifier
            data: Dictionary of episode data
        """
        self._ensure_test_started()
        if "episodes" not in self.current_test_data:
            self.current_test_data["episodes"] = {}
        self.current_test_data["episodes"][str(episode_id)] = data
    
    def save_test_results(self, filename: Optional[str] = None):
        """Save current test results to file.
        
        Args:
            filename: Optional filename override
        """
        self._ensure_test_started()
        
        if filename is None:
            filename = f"test_{self.current_test_id}.json"
        
        filepath = os.path.join(self.log_dir, filename)
        with open(filepath, 'w') as f:
            json.dump(self.current_test_data, f, indent=2)
    
    def save_metrics_summary(self, filename: Optional[str] = None):
        """Save a CSV summary of test metrics.
        
        Args:
            filename: Optional filename override
        """
        self._ensure_test_started()
        
        if filename is None:
            filename = f"metrics_{self.current_test_id}.csv"
        
        # Prepare data for DataFrame
        data = []
        
        # Add baseline
        baseline_row = {"test_type": "baseline"}
        baseline_row.update(self.current_test_data["baseline"])
        data.append(baseline_row)
        
        # Add MR results
        for mr_name, metrics in self.current_test_data["mr_results"].items():
            mr_row = {"test_type": mr_name}
            mr_row.update(metrics)
            data.append(mr_row)
        
        # Create DataFrame and save
        df = pd.DataFrame(data)
        filepath = os.path.join(self.log_dir, filename)
        df.to_csv(filepath, index=False)
    
    def load_test_results(self, filename: str) -> Dict[str, Any]:
        """Load test results from file.
        
        Args:
            filename: Name of the file to load
            
        Returns:
            Dictionary of test data
        """
        filepath = os.path.join(self.log_dir, filename)
        with open(filepath, 'r') as f:
            data = json.load(f)
        return data
    
    def _ensure_test_started(self):
        """Ensure a test session is active."""
        if self.current_test_id is None:
            self.start_test()
    
    def get_current_test_data(self) -> Dict[str, Any]:
        """Get current test data.
        
        Returns:
            Dictionary of current test data
        """
        return self.current_test_data.copy()
    
    def clear_current_test(self):
        """Clear current test data."""
        self.current_test_id = None
        self.current_test_data = {} 