"""
Transformer Encoder for FlowNetRL
Transformer编码器

This module implements a Transformer-based encoder for processing stock time series data
with attention mechanisms and positional encoding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
import math
import logging

try:
    from einops import rearrange, repeat
    HAS_EINOPS = True
except ImportError:
    HAS_EINOPS = False
    print("Warning: einops not found, using manual tensor operations")

from ..core.base import BaseModel

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """
    位置编码模块
    
    为序列数据添加位置信息
    """
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        """
        初始化位置编码
        
        Args:
            d_model: 模型维度
            max_len: 最大序列长度
            dropout: Dropout概率
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # 计算div_term
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        # 应用sin和cos函数
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        # 注册为buffer，不参与梯度更新
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [seq_len, batch_size, d_model]
            
        Returns:
            添加位置编码后的张量
        """
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制
    
    支持掩码的多头自注意力
    """
    
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        """
        初始化多头注意力
        
        Args:
            d_model: 模型维度
            nhead: 注意力头数
            dropout: Dropout概率
        """
        super().__init__()
        assert d_model % nhead == 0
        
        self.d_model = d_model
        self.nhead = nhead
        self.d_k = d_model // nhead
        
        # 线性变换层
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            query: 查询张量
            key: 键张量
            value: 值张量
            mask: 注意力掩码
            
        Returns:
            (输出张量, 注意力权重)
        """
        batch_size, seq_len, _ = query.size()
        
        # 线性变换
        Q = self.w_q(query)
        K = self.w_k(key)
        V = self.w_v(value)
        
        # 重塑为多头形式
        if HAS_EINOPS:
            Q = rearrange(Q, 'b s (h d) -> b h s d', h=self.nhead)
            K = rearrange(K, 'b s (h d) -> b h s d', h=self.nhead)
            V = rearrange(V, 'b s (h d) -> b h s d', h=self.nhead)
        else:
            Q = Q.view(batch_size, seq_len, self.nhead, self.d_k).transpose(1, 2)
            K = K.view(batch_size, seq_len, self.nhead, self.d_k).transpose(1, 2)
            V = V.view(batch_size, seq_len, self.nhead, self.d_k).transpose(1, 2)
        
        # 计算注意力
        attention_output, attention_weights = self._scaled_dot_product_attention(
            Q, K, V, mask
        )
        
        # 合并多头
        if HAS_EINOPS:
            attention_output = rearrange(attention_output, 'b h s d -> b s (h d)')
        else:
            attention_output = attention_output.transpose(1, 2).contiguous().view(
                batch_size, seq_len, self.d_model
            )
        
        # 输出投影
        output = self.w_o(attention_output)
        
        return output, attention_weights
    
    def _scaled_dot_product_attention(self, Q: torch.Tensor, K: torch.Tensor, 
                                    V: torch.Tensor, mask: Optional[torch.Tensor] = None
                                    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        缩放点积注意力
        
        Args:
            Q: 查询张量
            K: 键张量
            V: 值张量
            mask: 注意力掩码
            
        Returns:
            (注意力输出, 注意力权重)
        """
        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        # 应用掩码
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(1).unsqueeze(1)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 计算注意力权重
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 应用注意力权重
        attention_output = torch.matmul(attention_weights, V)
        
        return attention_output, attention_weights


class TransformerEncoderLayer(nn.Module):
    """
    Transformer编码器层
    
    包含多头注意力和前馈网络
    """
    
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, 
                 dropout: float = 0.1, activation: str = 'relu'):
        """
        初始化编码器层
        
        Args:
            d_model: 模型维度
            nhead: 注意力头数
            dim_feedforward: 前馈网络维度
            dropout: Dropout概率
            activation: 激活函数
        """
        super().__init__()
        
        # 多头注意力
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        
        # 前馈网络
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            self._get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
        
        # 层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def _get_activation(self, activation: str) -> nn.Module:
        """获取激活函数"""
        if activation == 'relu':
            return nn.ReLU()
        elif activation == 'gelu':
            return nn.GELU()
        elif activation == 'swish':
            return nn.SiLU()
        else:
            return nn.ReLU()
    
    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            src: 输入张量
            src_mask: 源掩码
            
        Returns:
            (输出张量, 注意力权重)
        """
        # 多头注意力
        attn_output, attn_weights = self.self_attn(src, src, src, src_mask)
        src = self.norm1(src + self.dropout(attn_output))
        
        # 前馈网络
        ff_output = self.feed_forward(src)
        src = self.norm2(src + ff_output)
        
        return src, attn_weights


class TransformerEncoder(BaseModel):
    """
    FlowNetRL Transformer编码器
    
    用于处理股票时间序列数据的Transformer编码器
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化Transformer编码器
        
        Args:
            config: 模型配置
        """
        super().__init__(config)
        
        # 模型参数
        self.input_dim = config.get('input_dim', 64)
        self.d_model = config.get('d_model', 256)
        self.nhead = config.get('nhead', 8)
        self.num_layers = config.get('num_layers', 6)
        self.dim_feedforward = config.get('dim_feedforward', 1024)
        self.dropout = config.get('dropout', 0.1)
        self.activation = config.get('activation', 'relu')
        self.max_seq_len = config.get('max_seq_len', 1000)
        
        # 输入投影
        self.input_projection = nn.Linear(self.input_dim, self.d_model)
        
        # 位置编码
        self.pos_encoder = PositionalEncoding(
            self.d_model, self.max_seq_len, self.dropout
        )
        
        # Transformer编码器层
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(
                self.d_model, self.nhead, self.dim_feedforward,
                self.dropout, self.activation
            ) for _ in range(self.num_layers)
        ])
        
        # 输出层归一化
        self.norm = nn.LayerNorm(self.d_model)
        
        # 初始化权重
        self._init_weights()
        
        self.logger.info(f"Transformer编码器初始化完成，参数量: {self.get_num_parameters():,}")
    
    def _init_weights(self):
        """初始化权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0)
                nn.init.constant_(module.weight, 1.0)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                return_attention: bool = False) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, seq_len, input_dim]
            mask: 注意力掩码 [batch_size, seq_len] 或 [batch_size, seq_len, seq_len]
            return_attention: 是否返回注意力权重
            
        Returns:
            编码后的张量 [batch_size, seq_len, d_model]
            如果return_attention=True，还返回注意力权重列表
        """
        batch_size, seq_len, _ = x.size()
        
        # 输入投影
        x = self.input_projection(x)
        
        # 转换为 [seq_len, batch_size, d_model] 用于位置编码
        x = x.transpose(0, 1)
        
        # 添加位置编码
        x = self.pos_encoder(x)
        
        # 转换回 [batch_size, seq_len, d_model]
        x = x.transpose(0, 1)
        
        # 通过编码器层
        attention_weights = []
        for layer in self.encoder_layers:
            x, attn_weights = layer(x, mask)
            if return_attention:
                attention_weights.append(attn_weights)
        
        # 最终层归一化
        x = self.norm(x)
        
        if return_attention:
            return x, attention_weights
        else:
            return x
    
    def encode_sequence(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
                       ) -> torch.Tensor:
        """
        编码序列并返回最后一个时间步的表示
        
        Args:
            x: 输入张量
            mask: 掩码
            
        Returns:
            最后时间步的编码表示
        """
        encoded = self.forward(x, mask)
        
        if mask is not None:
            # 找到每个序列的最后一个有效位置
            if mask.dim() == 2:
                seq_lengths = mask.sum(dim=1) - 1  # 最后一个有效位置的索引
                batch_indices = torch.arange(encoded.size(0), device=encoded.device)
                last_encoded = encoded[batch_indices, seq_lengths]
            else:
                # 如果是注意力掩码，使用最后一个位置
                last_encoded = encoded[:, -1, :]
        else:
            # 使用最后一个时间步
            last_encoded = encoded[:, -1, :]
        
        return last_encoded
    
    def get_attention_weights(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
                            ) -> List[torch.Tensor]:
        """
        获取注意力权重
        
        Args:
            x: 输入张量
            mask: 掩码
            
        Returns:
            每层的注意力权重列表
        """
        _, attention_weights = self.forward(x, mask, return_attention=True)
        return attention_weights
