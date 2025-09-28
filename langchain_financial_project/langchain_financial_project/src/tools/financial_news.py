import os
from langchain.tools import Tool
from newsapi import NewsApiClient

def get_financial_news(query: str) -> str:
    """
    Fetches financial news articles for a given query from NewsAPI.
    The query should be a company name (e.g., Apple) or a stock ticker (e.g., AAPL).
    This function now checks for the API key at runtime.
    """
    news_api_key = os.getenv("NEWS_API_KEY")
    if not news_api_key:
        return "Error: NEWS_API_KEY not found in environment variables. This tool cannot be used. Please check your .env file."
    
    newsapi = NewsApiClient(api_key=news_api_key)

    try:
        # 直接使用传入的query作为搜索词
        top_headlines = newsapi.get_everything(
            q=query,
            language='en',
            sort_by='publishedAt',
            page_size=25  # 限制返回25条新闻
        )
        
        articles = top_headlines.get('articles', [])
        
        if not articles:
            return f"No financial news found for '{query}'."
            
        # Format the output
        output = f"Here are the top financial news for '{query}':\n\n"
        for article in articles:
            title = article.get('title')
            description = article.get('description')
            url = article.get('url')
            output += f"- Title: {title}\n"
            output += f"  Description: {description}\n"
            output += f"  URL: {url}\n\n"
            
        return output

    except Exception as e:
        return f"An error occurred while fetching news: {e}"

# Now, we create the LangChain Tool
financial_news_tool = Tool(
    name="FinancialNews",
    func=get_financial_news,
    description="""
    Useful for when you need to find recent financial or business news about a specific company.
    The input MUST be ONLY the company name (e.g., 'Tesla', 'Apple') or its stock ticker (e.g., 'TSLA', 'AAPL').
    Do NOT include any other words, phrases, or dates in the input.

    For example, for the query "What is the news about Apple?", the input should be just "Apple".
    
    This tool provides NEWS ARTICLES ONLY. For stock price performance (like price change, high, low), use the 'USStockMarketData' tool for U.S. stocks or 'AShareMarketData' for Chinese A-shares.
    """
) 