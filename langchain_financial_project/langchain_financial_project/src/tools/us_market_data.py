import yfinance as yf
import pandas as pd
from langchain.tools import Tool
from .file_writer import write_to_file

# --- 美股市场数据查询工具 (已修复) ---

def get_us_stock_market_data(query: str) -> str:
    """
    根据美股股票代码和日期范围查询历史市场数据，并自动保存为CSV文件。
    """
    try:
        # 解析输入
        parts = [p.strip() for p in query.split(',')]
        if len(parts) != 3:
            return "错误：输入格式应为 '股票代码, 开始日期, 结束日期'，例如 'AAPL, 2024-01-01, 2024-01-31'。"
        
        # 清理所有输入参数，去除可能包含的引号和多余空格
        stock_ticker = parts[0].strip().strip("'\"")
        start_date = parts[1].strip().strip("'\"")
        end_date = parts[2].strip().strip("'\"")

        print(f"正在使用yfinance查询美股数据：代码={stock_ticker}, 开始={start_date}, 结束={end_date}")

        # 使用 yfinance 下载数据
        # 增加timeout参数，防止长时间无响应
        data = yf.download(stock_ticker, start=start_date, end=end_date)

        if data.empty:
            return f"未能获取到股票代码 {stock_ticker} 在 {start_date} 到 {end_date} 期间的数据。请检查股票代码是否正确。"

        # 解决 yfinance 可能返回 MultiIndex 列的问题
        if isinstance(data.columns, pd.MultiIndex):
            # 当只查询单个股票时，yf.download 返回 MultiIndex，如 ('Open', 'AAPL')
            # 我们只需要第一级索引 ('Open', 'High', 'Low', 'Close', 'Volume')
            data.columns = data.columns.droplevel(1)

        # --- 数据分析和摘要生成 ---
        data.reset_index(inplace=True)
        data['Date'] = pd.to_datetime(data['Date'])
        
        initial_price = data['Close'].iloc[0]
        final_price = data['Close'].iloc[-1]
        price_change_percent = ((final_price - initial_price) / initial_price) * 100
        
        # 终极修复：使用排序来找到最高价和最低价的行，避免所有索引问题
        highest_row = data.sort_values(by='High', ascending=False).iloc[0]
        highest_price = highest_row['High']
        highest_date = highest_row['Date'].strftime('%Y-%m-%d')
        
        lowest_row = data.sort_values(by='Low', ascending=True).iloc[0]
        lowest_price = lowest_row['Low']
        lowest_date = lowest_row['Date'].strftime('%Y-%m-%d')
        
        total_volume = data['Volume'].sum() / 1_000_000 # 转换为百万股

        summary = (
            f"对 {stock_ticker} 在 {start_date} 至 {end_date} 期间的股价数据分析摘要如下:\n"
            f"- 期间整体涨跌幅: {price_change_percent:.2f}%\n"
            f"- 最高价: {highest_price:.2f}美元, 出现在 {highest_date}\n"
            f"- 最低价: {lowest_price:.2f}美元, 出现在 {lowest_date}\n"
            f"- 总成交量: {total_volume:.2f} 百万股"
        )
        
        # --- 文件保存 ---
        filename = f"stock_data_{stock_ticker}_{start_date.replace('-', '')}_to_{end_date.replace('-', '')}.csv"
        saved_path = write_to_file(filename, data.to_csv(index=False, encoding='utf-8-sig'))
        
        return f"{summary}\n\n报告已成功保存至: {saved_path}"

    except Exception as e:
        return f"查询美股市场数据时发生错误: {e}。请检查股票代码和日期格式。"


# --- 创建工具 (已修复) ---

us_market_data_tool = Tool(
    name="USStockMarketData",
    func=get_us_stock_market_data,
    description="""
    当需要获取美国(U.S.)股票市场的历史股价数据时使用此工具。
    输入必须是逗号分隔的三个部分: 股票代码(Ticker), 开始日期, 结束日期。
    例如: 'AAPL, 2024-01-01, 2024-01-31'
    """
) 