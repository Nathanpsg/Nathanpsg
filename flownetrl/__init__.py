"""
FlowNetRL: Multi-Objective Reinforcement Learning Framework for Dynamic Stock Portfolio Management
基于深度强化学习的多目标股票池动态管理框架

This package implements a comprehensive framework for dynamic stock portfolio management
using multi-objective reinforcement learning with liquidity and tradability constraints.

Paper Title:
- Chinese: 基于深度强化学习的多目标股票池动态管理框架——兼顾流动性与可交易性的实证研究
- English: A Multi-Objective Reinforcement Learning Framework for Dynamic Stock Pool Management 
  with Liquidity and Tradability Constraints

Authors: [Your Name]
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "Research Team"
__email__ = "research@example.com"

# Core modules
from .core import *
from .data import *
from .models import *

__all__ = [
    # Core components
    "TransformerEncoder",
    "LiquidityMask",
    "SACAgent",
    "MultiObjectiveReward",

    # Data processing
    "DataPreprocessor",
    "FeatureEngineer",
    "StockDataLoader",

    # Utilities
    "Config"
]
