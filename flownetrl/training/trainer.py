"""
FlowNetRL Trainer
训练器

This module implements the main training loop for the FlowNetRL framework,
integrating all components for end-to-end portfolio management learning.
"""

import numpy as np
import pandas as pd
import torch
from typing import Dict, Any, Optional, List, Tuple
import logging
from pathlib import Path
import time
from collections import defaultdict
import json

from ..core.config import Config
from ..models.sac_agent import SACAgent
from ..environments.liquidity_constrained_env import LiquidityConstrainedEnvironment
from ..data.data_loader import StockDataLoader
from ..data.preprocessor import DataPreprocessor
from ..utils.logger import setup_logger
from ..utils.metrics import PerformanceMetrics

logger = logging.getLogger(__name__)


class FlowNetRLTrainer:
    """
    FlowNetRL训练器
    
    负责整个FlowNetRL框架的训练过程，包括数据准备、模型训练和性能评估
    """
    
    def __init__(self, config: Config):
        """
        初始化训练器
        
        Args:
            config: 配置对象
        """
        self.config = config
        self.device = torch.device(config.get('experiment.device', 'cpu'))
        
        # 设置日志
        self.logger = setup_logger(
            name='FlowNetRLTrainer',
            level=config.get('experiment.log_level', 'INFO')
        )
        
        # 训练参数
        self.num_episodes = config.get('training.num_episodes', 1000)
        self.max_steps_per_episode = config.get('training.max_steps_per_episode', 252)
        self.eval_freq = config.get('training.eval_freq', 100)
        self.save_freq = config.get('training.save_freq', 500)
        
        # 创建保存目录
        self.save_dir = Path(config.get('experiment.save_dir', './results'))
        self.checkpoint_dir = self.save_dir / 'checkpoints'
        self.log_dir = self.save_dir / 'logs'
        
        for dir_path in [self.save_dir, self.checkpoint_dir, self.log_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # 组件初始化
        self.data_loader = None
        self.preprocessor = None
        self.environment = None
        self.agent = None
        self.metrics = None
        
        # 训练状态
        self.current_episode = 0
        self.training_stats = defaultdict(list)
        self.best_performance = -np.inf
        
        self.logger.info("FlowNetRL训练器初始化完成")
    
    def setup_components(self):
        """设置训练组件"""
        self.logger.info("开始设置训练组件...")
        
        # 数据加载器
        data_config = self.config.get('data', {})
        self.data_loader = StockDataLoader(data_config)
        
        # 数据预处理器
        preprocessing_config = self.config.get('preprocessing', {})
        self.preprocessor = DataPreprocessor(preprocessing_config)
        
        # 环境
        env_config = {
            **self.config.get('environment', {}),
            **self.config.get('model', {}),
            'reward': self.config.get('reward', {}),
            'device': self.device
        }
        self.environment = LiquidityConstrainedEnvironment(env_config)
        
        # 智能体
        agent_config = {
            **self.config.get('model.sac_agent', {}),
            'device': self.device
        }
        # 环境设置后才能确定状态和动作维度
        # 这里先用默认值，后面会更新
        agent_config.update({
            'state_dim': 128,  # 临时值
            'action_dim': 11   # 临时值（10个资产 + 现金）
        })
        self.agent = SACAgent(agent_config)
        
        # 性能指标
        self.metrics = PerformanceMetrics()
        
        self.logger.info("训练组件设置完成")
    
    def prepare_data(self):
        """准备训练数据"""
        self.logger.info("开始准备训练数据...")
        
        # 加载数据（用户需要提供数据或实现数据加载逻辑）
        # 这里使用示例数据
        data = self.data_loader.transform()
        
        # 数据预处理
        self.preprocessor.fit(data)
        processed_data = self.preprocessor.transform(data)
        
        # 确定特征列和收益率列
        feature_columns = [col for col in processed_data.columns 
                          if col not in ['date', 'symbol'] and 'return' not in col.lower()]
        return_columns = [col for col in processed_data.columns 
                         if 'return' in col.lower() and col != 'log_return']
        
        # 如果没有找到收益率列，创建模拟收益率
        if not return_columns:
            n_assets = self.config.get('environment.n_assets', 10)
            for i in range(n_assets):
                col_name = f'asset_{i}_return'
                processed_data[col_name] = np.random.normal(0.001, 0.02, len(processed_data))
                return_columns.append(col_name)
        
        # 设置环境数据
        self.environment.set_data(processed_data, feature_columns, return_columns)
        
        # 更新智能体的状态和动作维度
        obs = self.environment.reset()
        self.agent.state_dim = len(obs)
        self.agent.action_dim = self.environment.action_space.shape[0]
        
        # 重新初始化智能体网络
        self._reinitialize_agent()
        
        self.logger.info(f"数据准备完成，特征维度: {len(feature_columns)}, 资产数量: {len(return_columns)}")
        self.logger.info(f"状态维度: {self.agent.state_dim}, 动作维度: {self.agent.action_dim}")
    
    def _reinitialize_agent(self):
        """重新初始化智能体网络"""
        agent_config = {
            **self.config.get('model.sac_agent', {}),
            'state_dim': self.agent.state_dim,
            'action_dim': self.agent.action_dim,
            'device': self.device
        }
        self.agent = SACAgent(agent_config)
        self.logger.info("智能体网络已重新初始化")
    
    def train(self):
        """执行训练"""
        self.logger.info(f"开始训练，总回合数: {self.num_episodes}")
        
        start_time = time.time()
        
        for episode in range(self.num_episodes):
            self.current_episode = episode
            
            # 训练一个回合
            episode_stats = self._train_episode()
            
            # 记录统计信息
            self._record_episode_stats(episode_stats)
            
            # 定期评估
            if episode % self.eval_freq == 0:
                eval_stats = self._evaluate()
                self._record_eval_stats(eval_stats)
                
                # 检查是否是最佳性能
                current_performance = eval_stats.get('total_return', -np.inf)
                if current_performance > self.best_performance:
                    self.best_performance = current_performance
                    self._save_best_model()
            
            # 定期保存检查点
            if episode % self.save_freq == 0:
                self._save_checkpoint()
            
            # 打印进度
            if episode % 10 == 0:
                self._print_progress(episode, episode_stats)
        
        total_time = time.time() - start_time
        self.logger.info(f"训练完成，总用时: {total_time:.2f}秒")
        
        # 保存最终结果
        self._save_final_results()
    
    def _train_episode(self) -> Dict[str, float]:
        """训练一个回合"""
        state = self.environment.reset()
        episode_reward = 0.0
        episode_steps = 0
        episode_stats = defaultdict(list)
        
        for step in range(self.max_steps_per_episode):
            # 选择动作
            action = self.agent.act(state, deterministic=False)
            
            # 执行动作
            next_state, reward, done, info = self.environment.step(action)
            
            # 存储经验
            self.agent.add_experience(state, action, reward, next_state, done)
            
            # 更新智能体
            if len(self.agent.replay_buffer) >= self.agent.batch_size:
                update_stats = self.agent.update({})
                for key, value in update_stats.items():
                    episode_stats[key].append(value)
            
            # 记录统计信息
            episode_reward += reward
            episode_steps += 1
            
            # 记录环境信息
            for key, value in info.items():
                if isinstance(value, (int, float)):
                    episode_stats[f'env_{key}'].append(value)
            
            state = next_state
            
            if done:
                break
        
        # 计算回合统计
        episode_summary = {
            'episode_reward': episode_reward,
            'episode_steps': episode_steps,
            'episode_return': info.get('cumulative_return', 0.0),
            'portfolio_value': info.get('portfolio_value', 0.0)
        }
        
        # 添加平均统计
        for key, values in episode_stats.items():
            if values:
                episode_summary[f'avg_{key}'] = np.mean(values)
        
        return episode_summary
    
    def _evaluate(self) -> Dict[str, float]:
        """评估当前策略"""
        eval_episodes = self.config.get('training.eval_episodes', 10)
        eval_stats = defaultdict(list)
        
        for _ in range(eval_episodes):
            state = self.environment.reset()
            episode_reward = 0.0
            
            for step in range(self.max_steps_per_episode):
                # 确定性动作选择
                action = self.agent.act(state, deterministic=True)
                next_state, reward, done, info = self.environment.step(action)
                
                episode_reward += reward
                state = next_state
                
                if done:
                    break
            
            # 记录评估统计
            eval_stats['episode_reward'].append(episode_reward)
            eval_stats['total_return'].append(info.get('cumulative_return', 0.0))
            eval_stats['portfolio_value'].append(info.get('portfolio_value', 0.0))
            
            # 获取投资组合统计
            portfolio_stats = self.environment.get_enhanced_portfolio_stats()
            for key, value in portfolio_stats.items():
                if isinstance(value, (int, float)):
                    eval_stats[key].append(value)
        
        # 计算平均统计
        eval_summary = {}
        for key, values in eval_stats.items():
            if values:
                eval_summary[f'eval_{key}'] = np.mean(values)
        
        return eval_summary
    
    def _record_episode_stats(self, stats: Dict[str, float]):
        """记录回合统计信息"""
        for key, value in stats.items():
            self.training_stats[key].append(value)
    
    def _record_eval_stats(self, stats: Dict[str, float]):
        """记录评估统计信息"""
        for key, value in stats.items():
            self.training_stats[key].append(value)
    
    def _print_progress(self, episode: int, stats: Dict[str, float]):
        """打印训练进度"""
        reward = stats.get('episode_reward', 0.0)
        return_pct = stats.get('episode_return', 0.0) * 100
        portfolio_value = stats.get('portfolio_value', 0.0)
        
        self.logger.info(
            f"Episode {episode:4d} | "
            f"Reward: {reward:8.4f} | "
            f"Return: {return_pct:6.2f}% | "
            f"Portfolio: ${portfolio_value:,.0f}"
        )
    
    def _save_checkpoint(self):
        """保存训练检查点"""
        checkpoint_path = self.checkpoint_dir / f'checkpoint_episode_{self.current_episode}.pt'
        
        checkpoint = {
            'episode': self.current_episode,
            'config': self.config.to_dict(),
            'training_stats': dict(self.training_stats),
            'best_performance': self.best_performance
        }
        
        # 保存智能体
        agent_path = self.checkpoint_dir / f'agent_episode_{self.current_episode}.pt'
        self.agent.save(str(agent_path))
        checkpoint['agent_path'] = str(agent_path)
        
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"检查点已保存: {checkpoint_path}")
    
    def _save_best_model(self):
        """保存最佳模型"""
        best_model_path = self.save_dir / 'best_model.pt'
        self.agent.save(str(best_model_path))
        
        # 保存最佳性能信息
        best_info = {
            'episode': self.current_episode,
            'performance': self.best_performance,
            'timestamp': time.time()
        }
        
        with open(self.save_dir / 'best_model_info.json', 'w') as f:
            json.dump(best_info, f, indent=2)
        
        self.logger.info(f"最佳模型已保存，性能: {self.best_performance:.4f}")
    
    def _save_final_results(self):
        """保存最终训练结果"""
        # 保存训练统计
        stats_df = pd.DataFrame(dict(self.training_stats))
        stats_df.to_csv(self.save_dir / 'training_stats.csv', index=False)
        
        # 保存配置
        with open(self.save_dir / 'config.json', 'w') as f:
            json.dump(self.config.to_dict(), f, indent=2)
        
        # 保存最终模型
        final_model_path = self.save_dir / 'final_model.pt'
        self.agent.save(str(final_model_path))
        
        self.logger.info(f"训练结果已保存到: {self.save_dir}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        加载训练检查点
        
        Args:
            checkpoint_path: 检查点路径
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.current_episode = checkpoint['episode']
        self.training_stats = defaultdict(list, checkpoint['training_stats'])
        self.best_performance = checkpoint['best_performance']
        
        # 加载智能体
        if 'agent_path' in checkpoint:
            self.agent.load(checkpoint['agent_path'])
        
        self.logger.info(f"检查点已加载: {checkpoint_path}")
    
    def get_training_summary(self) -> Dict[str, Any]:
        """
        获取训练摘要
        
        Returns:
            训练摘要字典
        """
        if not self.training_stats:
            return {}
        
        summary = {
            'total_episodes': self.current_episode,
            'best_performance': self.best_performance,
            'final_stats': {}
        }
        
        # 计算最终统计
        for key, values in self.training_stats.items():
            if values:
                summary['final_stats'][key] = {
                    'mean': np.mean(values[-100:]),  # 最后100个值的平均
                    'std': np.std(values[-100:]),
                    'min': np.min(values),
                    'max': np.max(values),
                    'final': values[-1]
                }
        
        return summary
