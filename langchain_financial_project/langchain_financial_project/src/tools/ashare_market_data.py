import akshare as ak
import pandas as pd
from langchain.tools import Tool
from .file_writer import write_to_file
import re
from langchain_core.tools import tool

# --- A股市场数据查询工具 (已修复) ---

def get_ashare_market_data(query: str) -> str:
    """
    根据A股股票代码和日期范围查询历史市场数据，并自动保存为CSV文件。
    """
    try:
        # 终极修复：使用正则表达式提取关键信息，不再依赖逗号分割
        
        # 1. 提取股票代码
        code_match = re.search(r'\d{6}', query)
        if not code_match:
            return f"错误：在输入 '{query}' 中未能找到有效的6位A股股票代码。"
        stock_code = code_match.group(0)

        # 2. 提取日期
        date_matches = re.findall(r'\d{4}-\d{2}-\d{2}', query)
        if len(date_matches) < 2:
            return f"错误：在输入 '{query}' 中未能找到两个有效的日期（格式 YYYY-MM-DD）。"
        start_date, end_date = date_matches[0], date_matches[1]

        print(f"正在使用akshare查询A股数据：代码={stock_code}, 开始={start_date}, 结束={end_date}")
        
        # 调用akshare获取数据
        df = ak.stock_zh_a_hist(symbol=stock_code, period="daily", start_date=start_date.replace("-", ""), end_date=end_date.replace("-", ""), adjust="qfq")

        if df.empty:
            return f"未能获取到股票代码 {stock_code} 在 {start_date} 到 {end_date} 期间的数据。"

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
        
        total_volume_yuan = (df['成交量'] * df['收盘']).sum() / 100_000_000 # 转换为亿

        summary = (
            f"对 {stock_code} 在 {start_date} 至 {end_date} 期间的股价数据分析摘要如下:\n"
            f"- 期间整体涨跌幅: {price_change_percent:.2f}%\n"
            f"- 最高价: {highest_price:.2f}元, 出现在 {highest_date}\n"
            f"- 最低价: {lowest_price:.2f}元, 出现在 {lowest_date}\n"
            f"- 总成交额: {total_volume_yuan:.2f} 亿元"
        )
        
        # --- 文件保存 ---
        # 使用专门的文件写入工具
        filename = f"stock_data_{stock_code}_{start_date.replace('-', '')}_to_{end_date.replace('-', '')}.csv"
        saved_path = write_to_file(filename, df.to_csv(encoding='utf-8-sig'))
        
        return f"{summary}\n\n报告已成功保存至: {saved_path}"

    except Exception as e:
        return f"查询A股市场数据时发生错误: {e}。请检查股票代码和日期格式是否正确。"


def get_ashare_stock_code(company_name: str) -> str:
    """
    根据A股上市公司的中文名称查询其股票代码。
    """
    try:
        # 终极修复：使用更可靠的方法，先替换掉所有引号，再去除首尾空格
        cleaned_name = company_name.replace('"', '').replace("'", "").strip()

        # 使用 ak.stock_info_a_code_name() 作为更稳定可靠的数据源
        stock_df = ak.stock_info_a_code_name()
        
        # 筛选出与公司名称匹配的股票
        # 我们使用 str.contains 来进行模糊匹配，因为公司全称可能很长
        result_df = stock_df[stock_df['name'].str.contains(cleaned_name, na=False)]
        
        if result_df.empty:
            return f"未能找到与 '{cleaned_name}' 相关的A股上市公司。请检查公司名称是否正确。"
        
        # 格式化输出
        output = f"为 '{cleaned_name}' 找到以下匹配的A股公司和代码:\n"
        for _, row in result_df.iterrows():
            output += f"- 公司名称: {row['name']}, 股票代码: {row['code']}\n"
            
        return output

    except Exception as e:
        return f"查询A股股票代码时发生错误: {e}"


def get_ashare_news(query: str) -> str:
    """
    根据A股股票代码查询相关新闻。仅接受一个参数，即6位数的股票代码字符串。
    例如: '300572'
    """
    try:
        # 清理输入，确保只提取6位数字代码
        match = re.search(r'\d{6}', query)
        if not match:
            return f"输入 '{query}' 中未找到有效的6位A股股票代码。"
        
        stock_code = match.group(0)
        print(f"正在使用 akshare 的 stock_news_em 函数查询A股个股新闻: symbol='{stock_code}'")

        # 使用正确的函数 stock_news_em
        news_df = ak.stock_news_em(symbol=stock_code)

        if news_df.empty:
            return f"未能找到与股票代码 '{stock_code}' 相关的A股新闻。"

        # 格式化输出
        output = f"以下是关于 '{stock_code}' 的最新A股新闻:\n\n"
        # ak.stock_news_em 返回的列名是: '关键词', '新闻标题', '新闻内容', '发布时间', '文章来源', '新闻链接'
        for _, row in news_df.head(25).iterrows(): # 只返回最新的25条
            output += f"- 标题: {row['新闻标题']}\n"
            output += f"  发布时间: {row['发布时间']}\n"
            output += f"  链接: {row['新闻链接']}\n\n"
            
        return output

    except Exception as e:
        # 增加更详细的错误日志
        print(f"查询A股新闻时发生严重错误: {e}")
        import traceback
        traceback.print_exc()
        return f"查询A股新闻时发生错误: {e}"


# --- 创建工具 (已修复) ---

get_ashare_market_data_by_code_tool = Tool(
    name="AShareMarketData",
    func=get_ashare_market_data,
    description="""
    当需要获取中国A股(Chinese A-Share)市场的历史股价数据时使用此工具。
    输入必须是逗号分隔的三个部分: 股票代码, 开始日期, 结束日期。
    例如: '600519, 2024-01-01, 2024-01-31'
    """
)

get_ashare_stock_code_tool = Tool(
    name="AShareStockCode",
    func=get_ashare_stock_code,
    description="""
    当需要根据A股上市公司的中文名称查找其6位股票代码时使用此工具。
    例如，输入 "贵州茅台"，它会返回 "600519"。
    在获取任何A股股价数据之前，如果只有公司名称没有代码，你应该先使用这个工具。
    """
)

get_ashare_news_tool = Tool(
    name="AShareNews",
    func=get_ashare_news,
    description="""
    当需要获取中国A股(Chinese A-Share)市场的公司新闻时使用此工具。
    输入可以是公司的6位股票代码 (例如: '300572') 或公司中文名称 (例如: '安车检测').
    这个工具只提供新闻，不提供股价数据。
    """
)

@tool
def get_stock_code(company_name: str) -> str:
    """
    根据公司名称，在A股和港股市场中智能搜索最匹配的股票代码。
    
    Args:
        company_name: 公司名称 (例如 "贵州茅台", "腾讯控股").

    Returns:
        返回一个带有市场前缀的唯一股票代码 (例如 'sh600519', 'hk00700')，
        如果找不到，则返回错误信息。
    """
    cleaned_name = company_name.replace("\"", "").replace("'", "").strip()
    if not cleaned_name:
        return "错误：公司名称不能为空。"
        
    try:
        search_df = ak.stock_search(symbol=cleaned_name)
        if search_df.empty:
            return f"错误：未能找到与 '{cleaned_name}' 相关的股票代码。"

        # 优先港股，然后是A股市场
        search_df['priority'] = search_df['market'].map({'HK': 1, 'SH': 2, 'SZ': 3, 'BJ': 4}).fillna(5)
        best_match = search_df.sort_values(by=['priority']).iloc[0]

        code = best_match['code']
        market = best_match['market']

        if market in ['SH', 'SZ']:
            return f"{market.lower()}{code}"
        elif market == 'HK':
            return f"hk{code}"
        else:
            return f"错误：找到股票代码 {code}，但其所在市场 {market} 不受支持。"
            
    except Exception as e:
        return f"错误：通过公司名 '{cleaned_name}' 查询股票代码时发生网络或API错误: {e}"

@tool
def get_stock_price(prefixed_code: str) -> str:
    """
    使用带有市场前缀的股票代码获取最新股价。
    """
    try:
        # akshare 的 stock_quote_from_sina 可以直接处理 'sh600519' 或 'hk00700' 这样的代码
        price_data = ak.stock_quote_from_sina(stock=prefixed_code)
        if price_data is not None and 'price' in price_data and price_data['price']:
            return f"股票代码 {prefixed_code} 的最新价格是 {price_data['price']}。"
        else:
            return f"错误：无法获取股票代码 {prefixed_code} 的价格数据。"
    except Exception as e:
        return f"错误：查询股票 {prefixed_code} 价格时发生网络或API错误: {e}"

@tool
def get_stock_news(prefixed_code: str) -> str:
    """
    使用带有市场前缀的股票代码获取最新新闻。
    """
    try:
        # 新闻接口需要纯数字代码
        numeric_code = ''.join(filter(str.isdigit, prefixed_code))
        if not numeric_code:
            return "错误：无效的股票代码格式。"

        news_df = ak.stock_news_em(stock=numeric_code)
        if news_df.empty:
            return f"未能找到股票代码 {numeric_code} 的相关新闻。"

        formatted_news = []
        for _, row in news_df.head(5).iterrows():
            title = str(row['title'])
            content = str(row['content'])
            url = str(row['url'])
            formatted_news.append(f"标题: {title}\\n摘要: {content}\\n链接: {url}")
        
        return "\\n\\n".join(formatted_news)
    except Exception as e:
        return f"错误：获取股票 {numeric_code} 新闻时发生网络或API错误: {e}" 