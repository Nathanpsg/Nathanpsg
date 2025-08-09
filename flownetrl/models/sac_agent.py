"""
Soft Actor-Critic (SAC) Agent for FlowNetRL
SAC智能体

This module implements a SAC agent specifically designed for continuous portfolio
allocation with entropy regularization and automatic temperature tuning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
import logging
from collections import deque
import random

from ..core.base import BaseAgent, BaseModel

logger = logging.getLogger(__name__)


class Actor(BaseModel):
    """
    SAC Actor网络
    
    输出投资组合权重的均值和标准差
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化Actor网络
        
        Args:
            config: 网络配置
        """
        super().__init__(config)
        
        self.state_dim = config.get('state_dim', 64)
        self.action_dim = config.get('action_dim', 10)
        self.hidden_size = config.get('hidden_size', 256)
        self.log_std_min = config.get('log_std_min', -20)
        self.log_std_max = config.get('log_std_max', 2)
        
        # 共享特征提取层
        self.feature_extractor = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU()
        )
        
        # 均值和标准差输出层
        self.mean_layer = nn.Linear(self.hidden_size, self.action_dim)
        self.log_std_layer = nn.Linear(self.hidden_size, self.action_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            state: 状态张量
            
        Returns:
            (均值, 对数标准差)
        """
        features = self.feature_extractor(state)
        
        mean = self.mean_layer(features)
        log_std = self.log_std_layer(features)
        
        # 限制log_std范围
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        
        return mean, log_std
    
    def sample(self, state: torch.Tensor, deterministic: bool = False
               ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        采样动作
        
        Args:
            state: 状态张量
            deterministic: 是否确定性采样
            
        Returns:
            (动作, 对数概率)
        """
        mean, log_std = self.forward(state)
        
        if deterministic:
            action = mean
            log_prob = None
        else:
            std = log_std.exp()
            normal = torch.distributions.Normal(mean, std)
            
            # 重参数化采样
            x_t = normal.rsample()
            
            # 应用tanh变换
            action = torch.tanh(x_t)
            
            # 计算对数概率
            log_prob = normal.log_prob(x_t)
            # 修正tanh变换的雅可比行列式
            log_prob -= torch.log(1 - action.pow(2) + 1e-6)
            log_prob = log_prob.sum(dim=-1, keepdim=True)
        
        # 转换为投资组合权重（使用softmax确保和为1）
        portfolio_weights = F.softmax(action, dim=-1)
        
        return portfolio_weights, log_prob


class Critic(BaseModel):
    """
    SAC Critic网络
    
    估计状态-动作价值函数Q(s,a)
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化Critic网络
        
        Args:
            config: 网络配置
        """
        super().__init__(config)
        
        self.state_dim = config.get('state_dim', 64)
        self.action_dim = config.get('action_dim', 10)
        self.hidden_size = config.get('hidden_size', 256)
        
        # Q网络
        self.q_network = nn.Sequential(
            nn.Linear(self.state_dim + self.action_dim, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            state: 状态张量
            action: 动作张量
            
        Returns:
            Q值
        """
        x = torch.cat([state, action], dim=-1)
        q_value = self.q_network(x)
        return q_value


class ReplayBuffer:
    """
    经验回放缓冲区
    
    存储和采样经验数据
    """
    
    def __init__(self, capacity: int, state_dim: int, action_dim: int):
        """
        初始化回放缓冲区
        
        Args:
            capacity: 缓冲区容量
            state_dim: 状态维度
            action_dim: 动作维度
        """
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 使用numpy数组存储经验
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        
        self.ptr = 0
        self.size = 0
    
    def add(self, state: np.ndarray, action: np.ndarray, reward: float,
            next_state: np.ndarray, done: bool):
        """
        添加经验
        
        Args:
            state: 状态
            action: 动作
            reward: 奖励
            next_state: 下一状态
            done: 是否结束
        """
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        采样批次数据
        
        Args:
            batch_size: 批次大小
            
        Returns:
            (状态, 动作, 奖励, 下一状态, 完成标志)
        """
        indices = np.random.randint(0, self.size, size=batch_size)
        
        states = torch.FloatTensor(self.states[indices])
        actions = torch.FloatTensor(self.actions[indices])
        rewards = torch.FloatTensor(self.rewards[indices])
        next_states = torch.FloatTensor(self.next_states[indices])
        dones = torch.FloatTensor(self.dones[indices])
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        return self.size


class SACAgent(BaseAgent):
    """
    Soft Actor-Critic智能体
    
    专门为连续投资组合分配设计的SAC智能体
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化SAC智能体
        
        Args:
            config: 智能体配置
        """
        super().__init__(config)
        
        # 网络参数
        self.state_dim = config.get('state_dim', 64)
        self.action_dim = config.get('action_dim', 10)
        self.hidden_size = config.get('hidden_size', 256)
        
        # 学习参数
        self.actor_lr = config.get('actor_lr', 3e-4)
        self.critic_lr = config.get('critic_lr', 3e-4)
        self.alpha_lr = config.get('alpha_lr', 3e-4)
        self.gamma = config.get('gamma', 0.99)
        self.tau = config.get('tau', 0.005)
        
        # 熵正则化
        self.alpha = config.get('alpha', 0.2)
        self.automatic_entropy_tuning = config.get('automatic_entropy_tuning', True)
        self.target_entropy = config.get('target_entropy', -self.action_dim)
        
        # 经验回放
        self.replay_buffer_size = config.get('replay_buffer_size', 100000)
        self.batch_size = config.get('batch_size', 64)
        
        # 创建网络
        network_config = {
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'hidden_size': self.hidden_size,
            'device': self.device
        }
        
        # Actor网络
        self.actor = Actor(network_config).to(self.device)
        
        # Critic网络（双Q网络）
        self.critic1 = Critic(network_config).to(self.device)
        self.critic2 = Critic(network_config).to(self.device)
        
        # 目标Critic网络
        self.target_critic1 = Critic(network_config).to(self.device)
        self.target_critic2 = Critic(network_config).to(self.device)
        
        # 复制参数到目标网络
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        
        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic1_optimizer = optim.Adam(self.critic1.parameters(), lr=self.critic_lr)
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), lr=self.critic_lr)
        
        # 自动熵调节
        if self.automatic_entropy_tuning:
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=self.alpha_lr)
        
        # 经验回放缓冲区
        self.replay_buffer = ReplayBuffer(
            self.replay_buffer_size, self.state_dim, self.action_dim
        )
        
        # 训练统计
        self.training_stats = {
            'actor_loss': [],
            'critic1_loss': [],
            'critic2_loss': [],
            'alpha_loss': [],
            'alpha_value': [],
            'q_value': []
        }
        
        self.logger.info(f"SAC智能体初始化完成，参数量: {self._get_total_params():,}")

    def _get_total_params(self) -> int:
        """获取总参数量"""
        total = 0
        for net in [self.actor, self.critic1, self.critic2]:
            total += sum(p.numel() for p in net.parameters() if p.requires_grad)
        return total

    def act(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """
        选择动作

        Args:
            state: 环境状态
            deterministic: 是否确定性选择

        Returns:
            投资组合权重
        """
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action, _ = self.actor.sample(state, deterministic)

        return action.cpu().numpy().flatten()

    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """
        更新智能体

        Args:
            batch: 训练批次数据

        Returns:
            训练指标
        """
        # 从经验回放缓冲区采样
        if len(self.replay_buffer) < self.batch_size:
            return {}

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # 更新Critic网络
        critic_loss = self._update_critics(states, actions, rewards, next_states, dones)

        # 更新Actor网络
        actor_loss = self._update_actor(states)

        # 更新熵系数
        alpha_loss = self._update_alpha(states)

        # 软更新目标网络
        self._soft_update_targets()

        # 记录训练统计
        metrics = {
            'actor_loss': actor_loss,
            'critic1_loss': critic_loss['critic1_loss'],
            'critic2_loss': critic_loss['critic2_loss'],
            'alpha_loss': alpha_loss,
            'alpha_value': self.alpha if isinstance(self.alpha, float) else self.alpha.item(),
            'q_value': critic_loss['avg_q_value']
        }

        self._update_training_stats(metrics)

        return metrics

    def _update_critics(self, states: torch.Tensor, actions: torch.Tensor,
                       rewards: torch.Tensor, next_states: torch.Tensor,
                       dones: torch.Tensor) -> Dict[str, float]:
        """更新Critic网络"""
        with torch.no_grad():
            # 计算目标Q值
            next_actions, next_log_probs = self.actor.sample(next_states)

            target_q1 = self.target_critic1(next_states, next_actions)
            target_q2 = self.target_critic2(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2)

            # 添加熵正则化
            if isinstance(self.alpha, torch.Tensor):
                alpha = self.alpha.exp()
            else:
                alpha = self.alpha

            target_q = target_q - alpha * next_log_probs
            target_q = rewards + (1 - dones) * self.gamma * target_q

        # 当前Q值
        current_q1 = self.critic1(states, actions)
        current_q2 = self.critic2(states, actions)

        # Critic损失
        critic1_loss = F.mse_loss(current_q1, target_q)
        critic2_loss = F.mse_loss(current_q2, target_q)

        # 更新Critic1
        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()

        # 更新Critic2
        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()

        return {
            'critic1_loss': critic1_loss.item(),
            'critic2_loss': critic2_loss.item(),
            'avg_q_value': torch.min(current_q1, current_q2).mean().item()
        }

    def _update_actor(self, states: torch.Tensor) -> float:
        """更新Actor网络"""
        # 采样动作
        actions, log_probs = self.actor.sample(states)

        # 计算Q值
        q1 = self.critic1(states, actions)
        q2 = self.critic2(states, actions)
        q = torch.min(q1, q2)

        # Actor损失（最大化Q值和熵）
        if isinstance(self.alpha, torch.Tensor):
            alpha = self.alpha.exp()
        else:
            alpha = self.alpha

        actor_loss = (alpha * log_probs - q).mean()

        # 更新Actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        return actor_loss.item()

    def _update_alpha(self, states: torch.Tensor) -> float:
        """更新熵系数"""
        if not self.automatic_entropy_tuning:
            return 0.0

        with torch.no_grad():
            _, log_probs = self.actor.sample(states)

        # 熵损失
        alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy)).mean()

        # 更新alpha
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # 更新alpha值
        self.alpha = self.log_alpha.exp()

        return alpha_loss.item()

    def _soft_update_targets(self):
        """软更新目标网络"""
        for target_param, param in zip(self.target_critic1.parameters(), self.critic1.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        for target_param, param in zip(self.target_critic2.parameters(), self.critic2.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def _update_training_stats(self, metrics: Dict[str, float]):
        """更新训练统计"""
        for key, value in metrics.items():
            if key in self.training_stats:
                self.training_stats[key].append(value)

                # 限制统计数据长度
                if len(self.training_stats[key]) > 1000:
                    self.training_stats[key].pop(0)

    def add_experience(self, state: np.ndarray, action: np.ndarray, reward: float,
                      next_state: np.ndarray, done: bool):
        """
        添加经验到回放缓冲区

        Args:
            state: 状态
            action: 动作
            reward: 奖励
            next_state: 下一状态
            done: 是否结束
        """
        self.replay_buffer.add(state, action, reward, next_state, done)

    def save(self, filepath: str):
        """
        保存智能体

        Args:
            filepath: 保存路径
        """
        checkpoint = {
            'actor_state_dict': self.actor.state_dict(),
            'critic1_state_dict': self.critic1.state_dict(),
            'critic2_state_dict': self.critic2.state_dict(),
            'target_critic1_state_dict': self.target_critic1.state_dict(),
            'target_critic2_state_dict': self.target_critic2.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic1_optimizer_state_dict': self.critic1_optimizer.state_dict(),
            'critic2_optimizer_state_dict': self.critic2_optimizer.state_dict(),
            'config': self.config,
            'training_step': self.training_step,
            'episode': self.episode
        }

        if self.automatic_entropy_tuning:
            checkpoint['log_alpha'] = self.log_alpha
            checkpoint['alpha_optimizer_state_dict'] = self.alpha_optimizer.state_dict()

        torch.save(checkpoint, filepath)
        self.logger.info(f"SAC智能体已保存到: {filepath}")

    def load(self, filepath: str):
        """
        加载智能体

        Args:
            filepath: 加载路径
        """
        checkpoint = torch.load(filepath, map_location=self.device)

        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic1.load_state_dict(checkpoint['critic1_state_dict'])
        self.critic2.load_state_dict(checkpoint['critic2_state_dict'])
        self.target_critic1.load_state_dict(checkpoint['target_critic1_state_dict'])
        self.target_critic2.load_state_dict(checkpoint['target_critic2_state_dict'])

        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic1_optimizer.load_state_dict(checkpoint['critic1_optimizer_state_dict'])
        self.critic2_optimizer.load_state_dict(checkpoint['critic2_optimizer_state_dict'])

        if self.automatic_entropy_tuning and 'log_alpha' in checkpoint:
            self.log_alpha = checkpoint['log_alpha']
            self.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer_state_dict'])

        self.training_step = checkpoint.get('training_step', 0)
        self.episode = checkpoint.get('episode', 0)

        self.logger.info(f"SAC智能体已从 {filepath} 加载")

    def get_training_stats(self) -> Dict[str, Dict[str, float]]:
        """获取训练统计信息"""
        stats = {}

        for key, values in self.training_stats.items():
            if values:
                stats[key] = {
                    'mean': np.mean(values[-100:]),  # 最近100步的平均值
                    'std': np.std(values[-100:]),
                    'min': np.min(values[-100:]),
                    'max': np.max(values[-100:]),
                    'latest': values[-1]
                }
            else:
                stats[key] = {'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'latest': 0}

        return stats
