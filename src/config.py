"""
Configuration Management
"""

import yaml
from pathlib import Path
from typing import Dict, Any


class Config:
    """Configuration loader and manager"""

    def __init__(self, config_file: str = "config.yaml"):
        """
        Load configuration from YAML file
        Args:
            config_file: Path to configuration file
        """
        config_path = Path(config_file)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_file}")

        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

    def __getitem__(self, key: str) -> Any:
        """Access config values like dictionary"""
        return self.config[key]

    def get(self, key: str, default: Any = None) -> Any:
        """Get config value with default fallback"""
        return self.config.get(key, default)

    @property
    def paths(self) -> Dict:
        """Get paths configuration"""
        return self.config.get('paths', {})

    @property
    def model(self) -> Dict:
        """Get model configuration"""
        return self.config.get('model', {})

    @property
    def preprocessing(self) -> Dict:
        """Get preprocessing configuration"""
        return self.config.get('preprocessing', {})

    @property
    def diffusion(self) -> Dict:
        """Get diffusion configuration"""
        return self.config.get('diffusion', {})

    def __repr__(self):
        return f"Config({len(self.config)} sections)"

    def __str__(self):
        return yaml.dump(self.config, default_flow_style=False)