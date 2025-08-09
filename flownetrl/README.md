# FlowNetRL: Multi-Objective Reinforcement Learning for Dynamic Stock Portfolio Management

**基于深度强化学习的多目标股票池动态管理框架——兼顾流动性与可交易性的实证研究**

## 📖 项目简介

FlowNetRL是一个先进的多目标强化学习框架，专门用于动态股票投资组合管理。该框架集成了Transformer编码器、动态流动性掩码机制和SAC（Soft Actor-Critic）智能体，能够在考虑流动性约束的同时优化投资组合的收益、风险和交易成本。

### 🎯 核心特性

- **🧠 Transformer编码器**: 处理股票时间序列数据，捕捉复杂的市场动态
- **💧 动态流动性掩码**: 基于多个流动性指标过滤非流动性股票
- **🎭 SAC智能体**: 连续动作空间的投资组合权重分配
- **🎯 多目标奖励函数**: 平衡收益、风险、交易成本和流动性约束
- **📊 综合特征工程**: 包含技术指标、基本面特征和流动性指标
- **🔄 完整训练框架**: 端到端的训练、评估和回测系统

### 🏗️ 系统架构

```
FlowNetRL Framework
├── 数据处理层 (Data Layer)
│   ├── 数据加载器 (StockDataLoader)
│   ├── 特征工程 (FeatureEngineer)
│   ├── 流动性计算 (LiquidityCalculator)
│   └── 数据预处理 (DataPreprocessor)
├── 模型层 (Model Layer)
│   ├── Transformer编码器 (TransformerEncoder)
│   ├── 流动性掩码 (LiquidityMask)
│   ├── SAC智能体 (SACAgent)
│   └── 多目标奖励 (MultiObjectiveReward)
├── 环境层 (Environment Layer)
│   ├── 基础投资组合环境 (PortfolioEnvironment)
│   └── 流动性约束环境 (LiquidityConstrainedEnvironment)
└── 训练层 (Training Layer)
    ├── 训练器 (FlowNetRLTrainer)
    ├── 评估器 (FlowNetRLEvaluator)
    └── 性能指标 (PerformanceMetrics)
```

## 🚀 快速开始

### 环境要求

- Python 3.11+
- PyTorch 1.12+
- NumPy, Pandas, 等科学计算库

### 安装依赖

```bash
# 安装所需依赖
D:\anaconda\envs\py311\python.exe tools/install_deps_simple.py
```

### 验证安装

```bash
# 运行基础功能测试
D:\anaconda\envs\py311\python.exe test_flownetrl_basic.py
```

### 运行示例

```bash
# 准备示例数据
python -m flownetrl.tools.data_preparation

# 运行基础训练示例
D:\anaconda\envs\py311\python.exe examples/basic_training_example.py
```

## 📊 技术规格

### 输入格式
- **数据维度**: [N stocks, T time steps, F features]
- **特征包含**: 对数收益率、交易量、换手率、波动率、Amihud流动性、RSI、MA、MACD等
- **动作空间**: 连续投资组合权重 [w_cash, w_stock1, ..., w_stockN]，权重和为1

### 流动性掩码
- **掩码类型**: 基于交易量、Amihud比率、波动率阈值的二进制0/1掩码
- **动态调整**: 根据市场条件实时更新流动性约束
- **掩码策略**: 支持硬掩码、软掩码和学习型掩码

### 多目标奖励函数
```
R(s,a,s') = α·R_return - β·R_risk - γ·R_cost - δ·R_liquidity
```
- **α (收益权重)**: 默认0.4
- **β (风险权重)**: 默认0.3  
- **γ (交易成本权重)**: 默认0.2
- **δ (流动性权重)**: 默认0.1

## 🔧 配置说明

### 主要配置参数

```yaml
# 模型配置
model:
  transformer:
    d_model: 256        # Transformer维度
    nhead: 8           # 注意力头数
    num_layers: 6      # 编码器层数
    
  liquidity_mask:
    volume_threshold: 1000000    # 最小交易量
    amihud_threshold: 0.01       # Amihud流动性阈值
    volatility_threshold: 0.05   # 波动率阈值
    
  sac_agent:
    actor_lr: 3e-4      # Actor学习率
    critic_lr: 3e-4     # Critic学习率
    gamma: 0.99         # 折扣因子
    tau: 0.005          # 软更新系数

# 奖励函数配置
reward:
  alpha: 0.4          # 收益权重
  beta: 0.3           # 风险权重
  gamma: 0.2          # 交易成本权重
  delta: 0.1          # 流动性权重
```

## 📈 实验设置

### 基线模型对比
- **规则基础**: 基于排名的top-N选择策略
- **机器学习**: XGBoost、ALSTM、TCN
- **强化学习**: PPO、标准SAC

### 消融研究
- 移除流动性掩码的影响
- 移除Transformer编码器的影响  
- 单目标vs多目标奖励函数对比

### 评估指标
- **收益指标**: 年化收益率、总收益率、超额收益
- **风险指标**: 波动率、最大回撤、VaR、CVaR
- **风险调整收益**: 夏普比率、索提诺比率、卡尔马比率
- **交易指标**: 换手率、交易成本、命中率
- **流动性指标**: 平均流动性得分、流动性加权收益

## 📁 项目结构

```
flownetrl/                          # 🧠 核心框架
├── core/                          # 核心模块
│   ├── config.py                  # 配置管理
│   └── base.py                    # 基础类定义
├── data/                          # 数据处理
│   ├── data_loader.py            # 数据加载
│   ├── preprocessor.py           # 数据预处理
│   ├── feature_engineer.py       # 特征工程
│   └── liquidity_calculator.py   # 流动性计算
├── models/                        # 模型组件
│   ├── transformer_encoder.py    # Transformer编码器
│   ├── liquidity_mask.py         # 流动性掩码
│   ├── sac_agent.py              # SAC智能体
│   └── multi_objective_reward.py # 多目标奖励
├── environments/                  # 强化学习环境
│   ├── portfolio_env.py          # 基础投资组合环境
│   └── liquidity_constrained_env.py # 流动性约束环境
├── training/                      # 训练框架
│   ├── trainer.py                # 训练器
│   └── evaluator.py              # 评估器
├── utils/                         # 工具函数
│   ├── logger.py                 # 日志工具
│   └── metrics.py                # 性能指标
├── tools/                         # 🔧 辅助工具
│   └── data_preparation.py       # 数据准备工具
└── config/                        # 配置文件
    └── default_config.yaml        # 默认配置

examples/                           # 📚 使用示例
├── data/                          # 示例数据
│   └── demo_stock_data.csv        # 演示股票数据
├── basic_training_example.py      # 基础训练示例
└── train_flownetrl.py            # 完整训练示例

tools/                             # 🛠️ 系统工具
└── install_deps_simple.py        # 依赖安装脚本

docs/                              # 📖 文档
└── PROJECT_SUMMARY.md             # 项目技术总结

test_flownetrl_basic.py            # ✅ 基础功能测试
README.md                          # 📋 项目说明
```

## 📖 使用指南

### 第一步：准备数据

#### 选项A：使用示例数据（快速开始）
```bash
# 运行数据准备工具
python -m flownetrl.tools.data_preparation
# 选择选项2创建示例数据
```

#### 选项B：使用真实数据（推荐）
```python
# 示例：使用yfinance获取美股数据
import yfinance as yf
import pandas as pd

symbols = ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN']
data_list = []

for symbol in symbols:
    ticker = yf.Ticker(symbol)
    hist = ticker.history(start='2020-01-01', end='2024-01-01')
    hist = hist.reset_index()
    hist['symbol'] = symbol
    hist.columns = hist.columns.str.lower()
    data_list.append(hist)

df = pd.concat(data_list, ignore_index=True)
df.to_csv('my_real_data.csv', index=False)
```

### 第二步：运行训练

```bash
# 基础训练示例
python examples/basic_training_example.py

# 完整功能训练
python examples/train_flownetrl.py
```

### 第三步：分析结果

训练完成后，您可以：
- 查看投资组合价值变化
- 分析AI学到的投资策略
- 调整参数优化性能

## 🔧 配置说明

### 主要配置参数

- **数据配置**: 股票代码、时间范围
- **环境配置**: 资产数量、初始资金、交易成本
- **模型配置**: 网络结构、学习率、批次大小
- **奖励配置**: 多目标权重 (α, β, γ, δ)

详细配置请参考 `flownetrl/config/default_config.yaml`

## 🔬 研究贡献

1. **创新的流动性约束机制**: 首次将动态流动性掩码集成到强化学习投资组合管理中
2. **多目标优化框架**: 同时优化收益、风险、成本和流动性四个目标
3. **Transformer时序建模**: 利用注意力机制捕捉股票间的复杂关系
4. **端到端学习框架**: 从原始市场数据到投资决策的完整学习管道

## 📚 相关论文

如果您使用了FlowNetRL框架，请引用以下论文：

```bibtex
@article{flownetrl2024,
  title={A Multi-Objective Reinforcement Learning Framework for Dynamic Stock Pool Management with Liquidity and Tradability Constraints},
  author={Your Name},
  journal={Journal Name},
  year={2024}
}
```

## 🤝 贡献指南

欢迎贡献代码、报告问题或提出改进建议！

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request


