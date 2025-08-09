"""
Configuration Management for FlowNetRL
配置管理模块

This module handles configuration loading, validation, and management
for the FlowNetRL framework.
"""

import os
import yaml
from typing import Dict, Any, Optional
from pathlib import Path
import logging
from dataclasses import dataclass, field

# 尝试导入omegaconf，如果没有则使用标准dict
try:
    from omegaconf import OmegaConf, DictConfig
    HAS_OMEGACONF = True
except ImportError:
    HAS_OMEGACONF = False
    print("Warning: omegaconf not found, using standard dict for configuration")

logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """实验配置"""
    name: str = "flownetrl_experiment"
    seed: int = 42
    device: str = "auto"
    log_level: str = "INFO"
    save_dir: str = "./results"


@dataclass
class DataConfig:
    """数据配置"""
    source: str = "custom"
    symbols: list = field(default_factory=list)
    start_date: str = "2018-01-01"
    end_date: str = "2024-12-31"
    features: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelConfig:
    """模型配置"""
    transformer: Dict[str, Any] = field(default_factory=dict)
    liquidity_mask: Dict[str, Any] = field(default_factory=dict)
    sac_agent: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RewardConfig:
    """奖励函数配置"""
    alpha: float = 0.4
    beta: float = 0.3
    gamma: float = 0.2
    delta: float = 0.1
    risk_measure: str = "volatility"
    risk_window: int = 20
    transaction_cost: float = 0.001
    impact_cost: float = 0.0005


@dataclass
class TrainingConfig:
    """训练配置"""
    num_episodes: int = 1000
    max_steps_per_episode: int = 252
    batch_size: int = 64
    replay_buffer_size: int = 100000
    learning_starts: int = 1000
    train_freq: int = 1
    target_update_freq: int = 1
    gradient_steps: int = 1
    eval_freq: int = 100
    eval_episodes: int = 10
    save_freq: int = 500
    checkpoint_dir: str = "./checkpoints"


@dataclass
class BacktestingConfig:
    """回测配置"""
    train_start: str = "2018-01-01"
    train_end: str = "2022-12-31"
    test_start: str = "2023-01-01"
    test_end: str = "2024-12-31"
    initial_capital: float = 1000000
    rebalance_freq: str = "monthly"
    max_positions: int = 50
    min_weight: float = 0.01
    max_weight: float = 0.1
    benchmark: str = "equal_weight"


class Config:
    """
    FlowNetRL配置管理器
    
    负责加载、验证和管理所有配置参数
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化配置管理器
        
        Args:
            config_path: 配置文件路径，如果为None则使用默认配置
        """
        self.config_path = config_path
        self._config = None
        self._load_config()
    
    def _load_config(self):
        """加载配置文件"""
        if self.config_path is None:
            # 使用默认配置
            default_config_path = Path(__file__).parent.parent / "config" / "default_config.yaml"
            self.config_path = str(default_config_path)
        
        if not os.path.exists(self.config_path):
            logger.warning(f"配置文件不存在: {self.config_path}，使用默认配置")
            self._config = self._get_default_config()
        else:
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    self._config = yaml.safe_load(f)
                logger.info(f"成功加载配置文件: {self.config_path}")
            except Exception as e:
                logger.error(f"加载配置文件失败: {e}")
                self._config = self._get_default_config()
        
        # 使用OmegaConf进行配置管理（如果可用）
        if HAS_OMEGACONF:
            self._config = OmegaConf.create(self._config)
        # 否则保持为标准字典
    
    def _get_default_config(self) -> Dict[str, Any]:
        """获取默认配置"""
        return {
            "experiment": {
                "name": "flownetrl_experiment",
                "seed": 42,
                "device": "auto",
                "log_level": "INFO",
                "save_dir": "./results"
            },
            "data": {
                "source": "custom",
                "symbols": [],
                "start_date": "2018-01-01",
                "end_date": "2024-12-31",
                "features": {
                    "log_returns": True,
                    "trading_volume": True,
                    "turnover_rate": True,
                    "volatility": True,
                    "amihud_liquidity": True,
                    "bid_ask_spread": True,
                    "rsi_period": 14,
                    "ma_periods": [5, 10, 20, 50],
                    "macd_params": [12, 26, 9],
                    "lookback_window": 20,
                    "prediction_horizon": 1
                }
            },
            "model": {
                "transformer": {
                    "d_model": 256,
                    "nhead": 8,
                    "num_layers": 6,
                    "dim_feedforward": 1024,
                    "dropout": 0.1,
                    "activation": "relu"
                },
                "liquidity_mask": {
                    "volume_threshold": 1000000,
                    "amihud_threshold": 0.01,
                    "volatility_threshold": 0.05
                },
                "sac_agent": {
                    "actor_lr": 3e-4,
                    "critic_lr": 3e-4,
                    "alpha_lr": 3e-4,
                    "gamma": 0.99,
                    "tau": 0.005,
                    "alpha": 0.2,
                    "automatic_entropy_tuning": True,
                    "hidden_size": 256
                }
            },
            "reward": {
                "alpha": 0.4,
                "beta": 0.3,
                "gamma": 0.2,
                "delta": 0.1,
                "risk_measure": "volatility",
                "risk_window": 20,
                "transaction_cost": 0.001,
                "impact_cost": 0.0005
            },
            "training": {
                "num_episodes": 1000,
                "max_steps_per_episode": 252,
                "batch_size": 64,
                "replay_buffer_size": 100000,
                "learning_starts": 1000,
                "train_freq": 1,
                "target_update_freq": 1,
                "gradient_steps": 1,
                "eval_freq": 100,
                "eval_episodes": 10,
                "save_freq": 500,
                "checkpoint_dir": "./checkpoints"
            },
            "backtesting": {
                "train_start": "2018-01-01",
                "train_end": "2022-12-31",
                "test_start": "2023-01-01",
                "test_end": "2024-12-31",
                "initial_capital": 1000000,
                "rebalance_freq": "monthly",
                "max_positions": 50,
                "min_weight": 0.01,
                "max_weight": 0.1,
                "benchmark": "equal_weight"
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置值

        Args:
            key: 配置键，支持点分隔的嵌套键
            default: 默认值

        Returns:
            配置值
        """
        try:
            if HAS_OMEGACONF:
                return OmegaConf.select(self._config, key, default=default)
            else:
                # 使用标准字典访问
                keys = key.split('.')
                value = self._config
                for k in keys:
                    if isinstance(value, dict) and k in value:
                        value = value[k]
                    else:
                        return default
                return value
        except Exception:
            return default
    
    def set(self, key: str, value: Any):
        """
        设置配置值

        Args:
            key: 配置键
            value: 配置值
        """
        if HAS_OMEGACONF:
            OmegaConf.set(self._config, key, value)
        else:
            # 使用标准字典设置
            keys = key.split('.')
            config = self._config
            for k in keys[:-1]:
                if k not in config:
                    config[k] = {}
                config = config[k]
            config[keys[-1]] = value

    def update(self, config_dict: Dict[str, Any]):
        """
        更新配置

        Args:
            config_dict: 配置字典
        """
        if HAS_OMEGACONF:
            self._config = OmegaConf.merge(self._config, config_dict)
        else:
            # 递归更新字典
            def deep_update(base_dict, update_dict):
                for key, value in update_dict.items():
                    if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                        deep_update(base_dict[key], value)
                    else:
                        base_dict[key] = value
            deep_update(self._config, config_dict)
    
    def save(self, save_path: str):
        """
        保存配置到文件

        Args:
            save_path: 保存路径
        """
        with open(save_path, 'w', encoding='utf-8') as f:
            if HAS_OMEGACONF:
                OmegaConf.save(self._config, f)
            else:
                yaml.dump(self._config, f, default_flow_style=False, allow_unicode=True)
        logger.info(f"配置已保存到: {save_path}")
    
    @property
    def experiment(self) -> ExperimentConfig:
        """实验配置"""
        exp_config = self.get("experiment", {})
        return ExperimentConfig(**exp_config)
    
    @property
    def data(self) -> DataConfig:
        """数据配置"""
        data_config = self.get("data", {})
        return DataConfig(**data_config)
    
    @property
    def model(self) -> ModelConfig:
        """模型配置"""
        model_config = self.get("model", {})
        return ModelConfig(**model_config)
    
    @property
    def reward(self) -> RewardConfig:
        """奖励配置"""
        reward_config = self.get("reward", {})
        return RewardConfig(**reward_config)
    
    @property
    def training(self) -> TrainingConfig:
        """训练配置"""
        training_config = self.get("training", {})
        return TrainingConfig(**training_config)
    
    @property
    def backtesting(self) -> BacktestingConfig:
        """回测配置"""
        backtesting_config = self.get("backtesting", {})
        return BacktestingConfig(**backtesting_config)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        if HAS_OMEGACONF:
            return OmegaConf.to_container(self._config, resolve=True)
        else:
            return self._config
    
    def __repr__(self) -> str:
        return f"Config(config_path={self.config_path})"
