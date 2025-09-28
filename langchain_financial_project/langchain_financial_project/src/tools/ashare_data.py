import akshare as ak
import pandas as pd
from langchain.tools import Tool

def get_ashare_news(query: str) -> str:
    """
    Fetches real-time news for a specific stock in the Chinese A-share market
    using its name or ticker symbol.
    """
    try:
        # Use akshare to get stock news from Eastmoney
        news_df = ak.stock_news_em(symbol=query)
        
        if news_df.empty:
            return f"No A-share news found for '{query}'."
            
        # We'll take the top 10 most recent articles
        top_10_news = news_df.head(10)
        
        # Format the output
        output = f"Here are the top A-share news for '{query}' from Eastmoney:\n\n"
        for index, row in top_10_news.iterrows():
            title = row['新闻标题']
            content = row['新闻内容']
            # The content can be long, so we truncate it
            truncated_content = content[:200] + '...' if len(content) > 200 else content
            url = row['新闻链接']
            
            output += f"- Title: {title}\n"
            output += f"  Content: {truncated_content}\n"
            output += f"  URL: {url}\n\n"
            
        return output

    except Exception as e:
        return f"An error occurred while fetching A-share news for '{query}': {e}. Please check if the stock name or symbol is correct."

# Create the LangChain Tool for A-share data
ashare_news_tool = Tool(
    name="AShareNews",
    func=get_ashare_news,
    description="""
    Useful for when you need to find recent text-based NEWS about a specific company or stock in the Chinese A-share market (中国A股).
    The input can be the company's Chinese name or its 6-digit stock ticker. For example: '贵州茅台' or '600519'.
    This tool provides news articles only. For stock price performance (like price change, high, low), use the 'AShareMarketData' tool.
    """
) 