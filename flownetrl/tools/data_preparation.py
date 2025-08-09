"""
FlowNetRL Data Preparation Tool
FlowNetRL数据准备工具

This tool helps you prepare stock data for FlowNetRL training:
1. Show required data format
2. Provide data acquisition examples
3. Create sample data files
4. Validate data format
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def show_required_format():
    """展示需要的数据格式"""
    print("📊 FlowNetRL需要的数据格式")
    print("=" * 50)
    print("CSV文件需要包含以下列：")
    print("- date: 日期 (YYYY-MM-DD格式)")
    print("- symbol: 股票代码")
    print("- open: 开盘价")
    print("- high: 最高价") 
    print("- low: 最低价")
    print("- close: 收盘价")
    print("- volume: 成交量")
    print()
    print("示例数据格式：")
    print("date,symbol,open,high,low,close,volume")
    print("2023-01-01,000001,10.50,10.80,10.30,10.70,1500000")
    print("2023-01-01,000002,15.20,15.50,15.00,15.30,2000000")
    print("2023-01-02,000001,10.70,11.00,10.60,10.90,1800000")
    print("2023-01-02,000002,15.30,15.60,15.10,15.40,2200000")
    print()

def create_sample_data(num_stocks=5, num_days=500, save_path="sample_stock_data.csv"):
    """创建示例股票数据"""
    print(f"🔧 创建示例数据：{num_stocks}只股票，{num_days}天数据")
    print("=" * 50)
    
    # 生成日期序列（跳过周末）
    start_date = datetime(2022, 1, 1)
    dates = []
    current_date = start_date
    
    while len(dates) < num_days:
        # 跳过周末
        if current_date.weekday() < 5:  # 0-4是周一到周五
            dates.append(current_date)
        current_date += timedelta(days=1)
    
    # 股票代码列表
    stock_symbols = [f"STOCK_{chr(65+i)}" for i in range(num_stocks)]  # STOCK_A, STOCK_B, ...
    
    data_list = []
    
    for symbol in stock_symbols:
        print(f"   生成 {symbol} 的数据...")
        
        # 为每只股票设置不同的随机种子，确保数据一致性
        np.random.seed(hash(symbol) % 2**32)
        
        # 初始价格
        initial_price = 50 + np.random.normal(0, 20)
        initial_price = max(initial_price, 10)  # 确保价格不会太低
        
        # 生成价格序列（几何布朗运动）
        returns = np.random.normal(0.0005, 0.02, len(dates))  # 日收益率
        prices = initial_price * np.exp(np.cumsum(returns))
        
        for i, (date, close_price) in enumerate(zip(dates, prices)):
            # 生成OHLC数据
            if i == 0:
                open_price = close_price * (1 + np.random.normal(0, 0.005))
            else:
                # 开盘价基于前一日收盘价
                open_price = prices[i-1] * (1 + np.random.normal(0, 0.01))
            
            # 生成当日高低价
            daily_volatility = abs(np.random.normal(0, 0.015))
            high_price = max(open_price, close_price) * (1 + daily_volatility)
            low_price = min(open_price, close_price) * (1 - daily_volatility)
            
            # 生成成交量
            base_volume = 1000000
            volume = int(base_volume * (1 + np.random.normal(0, 0.5)))
            volume = max(volume, 10000)  # 最小成交量
            
            data_list.append({
                'date': date.strftime('%Y-%m-%d'),
                'symbol': symbol,
                'open': round(open_price, 2),
                'high': round(high_price, 2),
                'low': round(low_price, 2),
                'close': round(close_price, 2),
                'volume': volume
            })
    
    # 创建DataFrame并保存
    df = pd.DataFrame(data_list)
    df = df.sort_values(['date', 'symbol']).reset_index(drop=True)
    
    df.to_csv(save_path, index=False)
    print(f"✅ 示例数据已保存到: {save_path}")
    print(f"   数据形状: {df.shape}")
    print(f"   日期范围: {df['date'].min()} 到 {df['date'].max()}")
    print(f"   股票数量: {df['symbol'].nunique()}")
    print()
    
    return df

def validate_data(file_path):
    """验证数据格式"""
    print(f"🔍 验证数据文件: {file_path}")
    print("=" * 50)
    
    try:
        df = pd.read_csv(file_path)
        print(f"✅ 文件读取成功，数据形状: {df.shape}")
        
        # 检查必要列
        required_columns = ['date', 'symbol', 'open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            print(f"❌ 缺少必要列: {missing_columns}")
            return False
        else:
            print("✅ 所有必要列都存在")
        
        # 检查数据类型
        print("\n数据类型检查:")
        for col in ['open', 'high', 'low', 'close', 'volume']:
            if df[col].dtype in ['int64', 'float64']:
                print(f"✅ {col}: {df[col].dtype}")
            else:
                print(f"⚠️ {col}: {df[col].dtype} (建议转换为数值类型)")
        
        # 检查日期格式
        try:
            pd.to_datetime(df['date'])
            print("✅ date: 日期格式正确")
        except:
            print("❌ date: 日期格式有问题")
        
        # 基本统计
        print(f"\n基本统计:")
        print(f"   日期范围: {df['date'].min()} 到 {df['date'].max()}")
        print(f"   股票数量: {df['symbol'].nunique()}")
        print(f"   总记录数: {len(df)}")
        print(f"   平均每只股票记录数: {len(df) / df['symbol'].nunique():.0f}")
        
        # 检查缺失值
        missing_data = df.isnull().sum()
        if missing_data.sum() > 0:
            print(f"\n⚠️ 发现缺失值:")
            for col, count in missing_data.items():
                if count > 0:
                    print(f"   {col}: {count} 个缺失值")
        else:
            print("\n✅ 没有缺失值")
        
        # 检查OHLC逻辑
        invalid_ohlc = (df['high'] < df[['open', 'close']].max(axis=1)) | \
                       (df['low'] > df[['open', 'close']].min(axis=1))
        
        if invalid_ohlc.sum() > 0:
            print(f"\n⚠️ 发现 {invalid_ohlc.sum()} 条OHLC逻辑错误的记录")
        else:
            print("\n✅ OHLC数据逻辑正确")
        
        print("\n✅ 数据验证完成！")
        return True
        
    except Exception as e:
        print(f"❌ 数据验证失败: {e}")
        return False

def show_data_sources():
    """展示数据获取来源"""
    print("📈 股票数据获取来源建议")
    print("=" * 50)
    print("国内数据源:")
    print("1. Tushare (tushare.pro) - 需要注册获取token")
    print("2. AKShare (akshare) - 免费开源")
    print("3. 聚宽 (joinquant) - 量化平台")
    print("4. 米筐 (ricequant) - 量化平台")
    print()
    print("国外数据源:")
    print("1. Yahoo Finance (yfinance) - 免费")
    print("2. Alpha Vantage - 需要API key")
    print("3. Quandl - 部分免费")
    print("4. IEX Cloud - 需要API key")
    print()
    print("示例代码 (使用yfinance获取数据):")
    print("```python")
    print("import yfinance as yf")
    print("import pandas as pd")
    print()
    print("# 获取多只股票数据")
    print("symbols = ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN']")
    print("data_list = []")
    print()
    print("for symbol in symbols:")
    print("    ticker = yf.Ticker(symbol)")
    print("    hist = ticker.history(start='2022-01-01', end='2024-01-01')")
    print("    hist = hist.reset_index()")
    print("    hist['symbol'] = symbol")
    print("    hist.columns = hist.columns.str.lower()")
    print("    data_list.append(hist)")
    print()
    print("df = pd.concat(data_list, ignore_index=True)")
    print("df.to_csv('my_stock_data.csv', index=False)")
    print("```")
    print()

class DataPreparationTool:
    """FlowNetRL数据准备工具类"""

    def __init__(self):
        self.name = "FlowNetRL Data Preparation Tool"

    def run_interactive(self):
        """运行交互式界面"""
        return main()

def main():
    """主函数"""
    print("🚀 FlowNetRL数据准备工具")
    print("=" * 60)
    
    while True:
        print("\n请选择操作:")
        print("1. 查看数据格式要求")
        print("2. 创建示例数据")
        print("3. 验证现有数据")
        print("4. 查看数据获取来源")
        print("5. 退出")
        
        choice = input("\n请输入选择 (1-5): ").strip()
        
        if choice == '1':
            show_required_format()
            
        elif choice == '2':
            print("\n创建示例数据:")
            num_stocks = input("股票数量 (默认5): ").strip()
            num_stocks = int(num_stocks) if num_stocks else 5
            
            num_days = input("交易天数 (默认500): ").strip()
            num_days = int(num_days) if num_days else 500
            
            save_path = input("保存文件名 (默认sample_stock_data.csv): ").strip()
            save_path = save_path if save_path else "sample_stock_data.csv"
            
            create_sample_data(num_stocks, num_days, save_path)
            
        elif choice == '3':
            file_path = input("请输入数据文件路径: ").strip()
            if os.path.exists(file_path):
                validate_data(file_path)
            else:
                print(f"❌ 文件不存在: {file_path}")
                
        elif choice == '4':
            show_data_sources()
            
        elif choice == '5':
            print("👋 再见！")
            break
            
        else:
            print("❌ 无效选择，请重新输入")

if __name__ == "__main__":
    main()
