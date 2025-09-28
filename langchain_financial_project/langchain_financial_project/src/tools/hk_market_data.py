import akshare as ak
import pandas as pd
from langchain.tools import Tool
from .file_writer import write_to_file
import re

# --- 港股市场数据查询工具 ---

def get_hk_stock_market_data(query: str) -> str:
    """
    根据港股股票代码和日期范围查询历史市场数据，并自动保存为CSV文件。
    港股代码通常是5位数字，如 '00700'。
    """
    try:
        # 修正正则表达式以正确处理 '9988.HK' 或 '00700' 这样的输入
        code_match = re.search(r'(\d{4,5})', query)
        if not code_match:
            return f"错误：在输入 '{query}' 中未能找到有效的4位或5位港股股票代码。"
        
        stock_code = code_match.group(0)
        # akshare 需要5位数的代码，不足5位的前面补0
        stock_code = stock_code.zfill(5)

        date_matches = re.findall(r'\d{4}-\d{2}-\d{2}', query)
        if len(date_matches) < 2:
            return f"错误：在输入 '{query}' 中未能找到两个有效的日期（格式 YYYY-MM-DD）。"
        start_date, end_date = date_matches[0], date_matches[1]

        print(f"正在使用akshare查询港股数据：代码={stock_code}, 开始={start_date}, 结束={end_date}")

        # 调用akshare获取港股数据
        df = ak.stock_hk_hist(symbol=stock_code, period="daily", start_date=start_date.replace("-", ""), end_date=end_date.replace("-", ""), adjust="qfq")

        if df.empty:
            return f"未能获取到港股代码 {stock_code} 在 {start_date} 到 {end_date} 期间的数据。"

        # --- 数据分析和摘要生成 ---
        df['日期'] = pd.to_datetime(df['日期'])
        df.set_index('日期', inplace=True)
        
        initial_price = df['收盘'].iloc[0]
        final_price = df['收盘'].iloc[-1]
        price_change_percent = ((final_price - initial_price) / initial_price) * 100
        
        highest_price = df['最高'].max()
        highest_date = df['最高'].idxmax().strftime('%Y-%m-%d')
        
        lowest_price = df['最低'].min()
        lowest_date = df['最低'].idxmin().strftime('%Y-%m-%d')
        
        total_volume_hkd = (df['成交量'] * df['收盘']).sum() / 100_000_000 # 转换为亿港元

        summary = (
            f"对港股 {stock_code} 在 {start_date} 至 {end_date} 期间的股价数据分析摘要如下:\n"
            f"- 期间整体涨跌幅: {price_change_percent:.2f}%\n"
            f"- 最高价: {highest_price:.2f}港元, 出现在 {highest_date}\n"
            f"- 最低价: {lowest_price:.2f}港元, 出现在 {lowest_date}\n"
            f"- 总成交额: {total_volume_hkd:.2f} 亿港元"
        )
        
        # --- 文件保存 ---
        filename = f"hk_stock_data_{stock_code}_{start_date.replace('-', '')}_to_{end_date.replace('-', '')}.csv"
        saved_path = write_to_file(filename, df.to_csv(encoding='utf-8-sig'))
        
        return f"{summary}\n\n报告已成功保存至: {saved_path}"

    except Exception as e:
        return f"查询港股市场数据时发生错误: {e}。请检查股票代码和日期格式是否正确。"


get_hk_stock_market_data_tool = Tool(
    name="HKShareMarketData",
    func=get_hk_stock_market_data,
    description="""
    当需要获取香港(Hong Kong)股票市场的历史股价数据时使用此工具。
    输入必须是逗号分隔的三个部分: 5位股票代码, 开始日期, 结束日期。
    例如: '00700, 2024-01-01, 2024-01-31'
    这个工具专门用于港股，不要用它查询A股。
    """
)


def get_hk_stock_code(company_name: str) -> str:
    """
    根据港股上市公司的中英文名称查询其股票代码。
    """
    try:
        cleaned_name = company_name.replace('"', '').replace("'", "").strip()
        
        # 使用 ak.stock_hk_spot_em() 作为数据源
        stock_df = ak.stock_hk_spot_em()
        
        # 筛选出与公司名称匹配的股票 (同时在中文名和英文名中搜索)
        result_df = stock_df[
            stock_df['name'].str.contains(cleaned_name, na=False, case=False) |
            stock_df['ename'].str.contains(cleaned_name, na=False, case=False)
        ]
        
        if result_df.empty:
            return f"未能找到与 '{cleaned_name}' 相关的港股上市公司。请检查公司名称是否正确。"
        
        # 格式化输出
        output = f"为 '{cleaned_name}' 找到以下匹配的港股公司和代码:\n"
        for _, row in result_df.iterrows():
            output += f"- 公司名称: {row['name']} ({row['ename']}), 股票代码: {row['code']}\n"
            
        return output

    except Exception as e:
        return f"查询港股股票代码时发生错误: {e}"

get_hk_stock_code_tool = Tool(
    name="HKShareStockCode",
    func=get_hk_stock_code,
    description="""
    当需要根据港股上市公司的中文或英文名称查找其5位股票代码时使用此工具。
    例如，输入 "腾讯" 或 "Tencent"，它会返回 "00700"。
    在获取任何港股股价数据之前，如果只有公司名称没有代码，你应该先使用这个工具。
    """
)


def get_hk_news(query: str) -> str:
    """
    根据港股股票代码查询相关新闻。仅接受一个参数，即5位数的股票代码字符串。
    例如: '00700'
    """
    try:
        # 清理输入，确保只提取数字代码
        match = re.search(r'\d{4,5}', query)
        if not match:
            return f"输入 '{query}' 中未找到有效的4或5位港股股票代码。"
        
        stock_code = match.group(0).zfill(5)
        print(f"正在使用 akshare 的 stock_hk_news_em 函数查询港股个股新闻: symbol='{stock_code}'")

        # 使用正确的函数 stock_hk_news_em
        news_df = ak.stock_hk_news_em(symbol=stock_code)

        if news_df.empty:
            return f"未能找到与股票代码 '{stock_code}' 相关的港股新闻。"

        # 格式化输出
        output = f"以下是关于 '{stock_code}' 的最新港股新闻:\n\n"
        for _, row in news_df.head(25).iterrows(): # 只返回最新的25条
            output += f"- 标题: {row['title']}\n"
            output += f"  发布时间: {row['datetime_str']}\n"
            output += f"  链接: {row['url']}\n\n"
            
        return output

    except Exception as e:
        return f"查询港股新闻时发生错误: {e}"

get_hk_news_tool = Tool(
    name="HKShareNews",
    func=get_hk_news,
    description="""
    当需要获取香港(Hong Kong)股票市场的公司新闻时使用此工具。
    输入必须是公司的5位股票代码 (例如: '00700')。
    这个工具只提供新闻，不提供股价数据。
    """
) 