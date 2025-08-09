"""
FlowNetRL基础功能测试
测试FlowNetRL框架的核心组件是否正常工作

使用方法:
D:\anaconda\envs\py311\python.exe test_flownetrl_basic.py
"""

import sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path

# 添加项目路径
sys.path.append('.')

def test_core_components():
    """测试核心组件"""
    print("🧪 测试FlowNetRL核心组件")
    print("=" * 50)
    
    try:
        # 1. 测试配置系统
        print("1️⃣ 测试配置系统...")
        from flownetrl.core.config import Config
        config = Config()
        print(f"   ✅ 配置加载成功: {config.get('experiment.name')}")
        
        # 2. 测试数据处理
        print("2️⃣ 测试数据处理...")
        from flownetrl.data.preprocessor import DataPreprocessor
        from flownetrl.data.feature_engineer import FeatureEngineer
        from flownetrl.data.liquidity_calculator import LiquidityCalculator
        
        # 创建示例数据
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        data = pd.DataFrame({
            'date': dates,
            'open': 100 + np.random.randn(100).cumsum(),
            'high': 102 + np.random.randn(100).cumsum(),
            'low': 98 + np.random.randn(100).cumsum(),
            'close': 100 + np.random.randn(100).cumsum(),
            'volume': np.random.randint(1000000, 10000000, 100)
        })
        
        # 测试预处理器
        preprocessor = DataPreprocessor({'scaler_type': 'standard'})
        processed_data = preprocessor.fit_transform(data[['open', 'high', 'low', 'close', 'volume']])
        print(f"   ✅ 数据预处理成功，输出形状: {processed_data.shape}")
        
        # 测试特征工程
        feature_engineer = FeatureEngineer({
            'features': {
                'log_returns': True,
                'volatility': True,
                'rsi_period': 14,
                'ma_periods': [5, 10, 20]
            }
        })
        feature_data = feature_engineer.fit_transform(data)
        print(f"   ✅ 特征工程成功，生成特征: {len(feature_engineer.get_feature_list())} 个")
        
        # 测试流动性计算
        liquidity_calc = LiquidityCalculator({})
        liquidity_data = liquidity_calc.fit_transform(data)
        print(f"   ✅ 流动性计算成功，生成指标: {len(liquidity_calc.get_liquidity_metrics())} 个")
        
        # 3. 测试模型组件
        print("3️⃣ 测试模型组件...")
        
        # 测试Transformer编码器
        from flownetrl.models.transformer_encoder import TransformerEncoder
        transformer_config = {
            'input_dim': 32,
            'd_model': 64,
            'nhead': 4,
            'num_layers': 2,
            'device': 'cpu'
        }
        transformer = TransformerEncoder(transformer_config)
        x = torch.randn(2, 10, 32)  # batch_size=2, seq_len=10, input_dim=32
        output = transformer(x)
        print(f"   ✅ Transformer编码器测试成功，输出形状: {output.shape}")
        
        # 测试流动性掩码
        from flownetrl.models.liquidity_mask import LiquidityMask
        mask_config = {
            'volume_threshold': 1000000,
            'mask_strategy': 'soft'
        }
        liquidity_mask = LiquidityMask(mask_config)
        features = torch.randn(1, 5, 64)  # 5个资产
        liquidity_indicators = {
            'volume': torch.tensor([[2000000, 500000, 1500000, 800000, 3000000]]),
            'liquidity_score': torch.tensor([[0.8, 0.3, 0.6, 0.4, 0.9]])
        }
        mask, mask_info = liquidity_mask(features, liquidity_indicators)
        print(f"   ✅ 流动性掩码测试成功，流动性比例: {mask_info['liquidity_ratio']:.2%}")
        
        # 测试多目标奖励函数
        from flownetrl.models.multi_objective_reward import MultiObjectiveReward
        reward_config = {
            'alpha': 0.4, 'beta': 0.3, 'gamma': 0.2, 'delta': 0.1
        }
        reward_func = MultiObjectiveReward(reward_config)
        
        # 模拟奖励计算
        state = np.random.randn(64)
        action = np.array([0.2, 0.3, 0.1, 0.15, 0.25])  # 投资组合权重
        next_state = np.random.randn(64)
        info = {
            'portfolio_return': 0.01,
            'portfolio_value': 1010000,
            'previous_weights': np.array([0.25, 0.25, 0.2, 0.15, 0.15]),
            'asset_returns': np.array([0.02, -0.01, 0.005, 0.015, 0.008]),
            'liquidity_mask': np.array([1, 0, 1, 1, 1])
        }
        reward = reward_func.calculate(state, action, next_state, info)
        print(f"   ✅ 多目标奖励函数测试成功，奖励值: {reward:.4f}")
        
        # 测试SAC智能体
        from flownetrl.models.sac_agent import SACAgent
        agent_config = {
            'state_dim': 64,
            'action_dim': 6,  # 5个资产 + 现金
            'hidden_size': 128,
            'device': 'cpu'
        }
        agent = SACAgent(agent_config)
        
        # 测试动作选择
        state = np.random.randn(64)
        action = agent.act(state, deterministic=True)
        print(f"   ✅ SAC智能体测试成功，动作形状: {action.shape}")
        
        # 4. 测试环境
        print("4️⃣ 测试环境...")
        from flownetrl.environments.portfolio_env import PortfolioEnvironment
        
        env_config = {
            'n_assets': 5,
            'lookback_window': 10,
            'initial_capital': 1000000,
            'max_steps': 50
        }
        env = PortfolioEnvironment(env_config)
        
        # 设置数据
        market_data = pd.DataFrame({
            'date': pd.date_range('2023-01-01', periods=60, freq='D'),
            'feature_1': np.random.randn(60),
            'feature_2': np.random.randn(60),
            'asset_0_return': np.random.normal(0.001, 0.02, 60),
            'asset_1_return': np.random.normal(0.001, 0.02, 60),
            'asset_2_return': np.random.normal(0.001, 0.02, 60),
            'asset_3_return': np.random.normal(0.001, 0.02, 60),
            'asset_4_return': np.random.normal(0.001, 0.02, 60)
        })
        
        feature_columns = ['feature_1', 'feature_2']
        return_columns = [f'asset_{i}_return' for i in range(5)]
        
        env.set_data(market_data, feature_columns, return_columns)
        
        # 测试环境交互
        obs = env.reset()
        action = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.0])  # 等权重 + 无现金
        next_obs, reward, done, info = env.step(action)
        
        print(f"   ✅ 投资组合环境测试成功")
        print(f"      观察维度: {obs.shape}")
        print(f"      奖励: {reward:.4f}")
        print(f"      投资组合价值: ${info['portfolio_value']:,.2f}")
        
        print("\n🎉 所有核心组件测试通过！")
        return True
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_integration():
    """测试组件集成"""
    print("\n🔗 测试组件集成")
    print("=" * 50)
    
    try:
        from flownetrl.environments.liquidity_constrained_env import LiquidityConstrainedEnvironment
        
        # 创建集成环境
        env_config = {
            'n_assets': 3,
            'lookback_window': 5,
            'initial_capital': 100000,
            'max_steps': 20,
            'use_transformer': True,
            'use_liquidity_mask': True,
            'use_feature_engineering': True,
            'transformer': {
                'd_model': 32,
                'nhead': 2,
                'num_layers': 1
            },
            'liquidity_mask': {
                'mask_strategy': 'soft'
            },
            'reward': {
                'alpha': 0.5, 'beta': 0.3, 'gamma': 0.1, 'delta': 0.1
            }
        }
        
        env = LiquidityConstrainedEnvironment(env_config)
        
        # 创建测试数据
        dates = pd.date_range('2023-01-01', periods=30, freq='D')
        test_data = pd.DataFrame({
            'date': dates,
            'open': 100 + np.random.randn(30).cumsum() * 0.1,
            'high': 102 + np.random.randn(30).cumsum() * 0.1,
            'low': 98 + np.random.randn(30).cumsum() * 0.1,
            'close': 100 + np.random.randn(30).cumsum() * 0.1,
            'volume': np.random.randint(500000, 2000000, 30),
            'asset_0_return': np.random.normal(0.001, 0.015, 30),
            'asset_1_return': np.random.normal(0.001, 0.015, 30),
            'asset_2_return': np.random.normal(0.001, 0.015, 30)
        })
        
        feature_columns = ['open', 'high', 'low', 'close', 'volume']
        return_columns = ['asset_0_return', 'asset_1_return', 'asset_2_return']
        
        env.set_data(test_data, feature_columns, return_columns)
        
        # 测试完整的交互流程
        obs = env.reset()
        total_reward = 0
        
        for step in range(5):
            # 随机动作
            action = np.random.dirichlet([1, 1, 1, 1])  # 3个资产 + 现金
            obs, reward, done, info = env.step(action)
            total_reward += reward
            
            if done:
                break
        
        print(f"✅ 集成测试成功")
        print(f"   总奖励: {total_reward:.4f}")
        print(f"   最终投资组合价值: ${info['portfolio_value']:,.2f}")
        print(f"   流动性比例: {info.get('liquidity_ratio', 1.0):.2%}")
        
        # 获取增强统计
        stats = env.get_enhanced_portfolio_stats()
        print(f"   总收益率: {stats.get('total_return', 0):.2%}")
        
        return True
        
    except Exception as e:
        print(f"❌ 集成测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主测试函数"""
    print("🚀 FlowNetRL框架基础功能测试")
    print("=" * 60)
    
    # 测试核心组件
    core_test_passed = test_core_components()
    
    # 测试组件集成
    integration_test_passed = test_integration()
    
    print("\n" + "=" * 60)
    print("📊 测试结果汇总")
    print("=" * 60)
    print(f"核心组件测试: {'✅ 通过' if core_test_passed else '❌ 失败'}")
    print(f"集成测试: {'✅ 通过' if integration_test_passed else '❌ 失败'}")
    
    if core_test_passed and integration_test_passed:
        print("\n🎉 FlowNetRL框架基础功能测试全部通过！")
        print("💡 您现在可以开始使用FlowNetRL进行投资组合管理研究了。")
        print("\n📖 下一步:")
        print("   1. 准备您的股票数据")
        print("   2. 修改配置文件以适应您的需求")
        print("   3. 运行完整的训练流程")
        return 0
    else:
        print("\n❌ 部分测试失败，请检查错误信息并修复问题。")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
