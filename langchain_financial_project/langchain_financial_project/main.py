import os
from dotenv import load_dotenv
from datetime import datetime

# --- Disable LangSmith Logging ---
# This disables the warning about the LANGSMITH_API_KEY not being set.
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_API_KEY"] = " " # Set a dummy value

from langchain_openai import ChatOpenAI
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub
from langchain.memory import ConversationBufferMemory
from src.tools.financial_news import financial_news_tool
from src.tools.ashare_data import ashare_news_tool
from src.tools.ashare_market_data import ashare_market_data_tool
from src.tools.us_market_data import us_market_data_tool

def initialize_llm():
    """
    Initializes the language model based on available API keys in .env file.
    Priority: OpenRouter > DeepSeek > OpenAI.
    """
    llm = None
    provider = None

    # 1. Check for OpenRouter
    if os.getenv("OPENROUTER_API_KEY"):
        provider = "OpenRouter"
        llm = ChatOpenAI(
            model="deepseek/deepseek-chat",
            openai_api_key=os.getenv("OPENROUTER_API_KEY"),
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=0,
            default_headers={
                "HTTP-Referer": "http://localhost:3000", # A required header for OpenRouter
                "X-Title": "LangChain Financial Project" # A friendly name for your app
            }
        )
        print(f"Using LLM provider: {provider} (Model: {llm.model_name})")

    # 2. Check for DeepSeek if OpenRouter is not found
    elif os.getenv("DEEPSEEK_API_KEY"):
        provider = "DeepSeek"
        llm = ChatOpenAI(
            model="deepseek-chat",
            openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
            openai_api_base="https://api.deepseek.com/v1",
            temperature=0
        )
        print(f"Using LLM provider: {provider}")

    # 3. Check for OpenAI as a fallback
    elif os.getenv("OPENAI_API_KEY"):
        provider = "OpenAI"
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        print(f"Using LLM provider: {provider}")
    
    return llm

def main():
    # Load environment variables from .env file
    load_dotenv()

    # Force disable LangSmith tracing again after dotenv load, to be absolutely sure.
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGCHAIN_API_KEY"] = " " 

    # Initialize the LLM based on available keys
    llm = initialize_llm()
    if not llm:
        print("Error: No LLM API key found.")
        print("Please add OPENROUTER_API_KEY, DEEPSEEK_API_KEY, or OPENAI_API_KEY to your .env file.")
        return

    # Check for the news API key
    if not os.getenv("NEWS_API_KEY"):
        print("Error: NEWS_API_KEY is not set.")
        print("Please add your NewsAPI key to the .env file.")
        return

    print("\nInitializing LangChain agent with multiple tools...")

    # We package all our tools into a list. The agent will decide which one to use.
    tools = [
        financial_news_tool,
        us_market_data_tool,
        ashare_news_tool,
        ashare_market_data_tool
    ]

    # Get the ReAct chat prompt template which supports chat history.
    prompt = hub.pull("hwchase17/react-chat")

    # Create the agent
    agent = create_react_agent(llm, tools, prompt)

    # Setup memory for the conversation
    memory = ConversationBufferMemory(memory_key="chat_history")

    # Create an agent executor, which is the runtime for an agent.
    # We add memory to the executor.
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=True,
        handle_parsing_errors=True
    )


    print("Agent initialized with memory. You can now have a conversation.")
    print("Type 'exit' to quit.")
    print("-" * 30)

    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() == 'exit':
                break
            
            # --- Dynamic Prompt Injection ---
            # Get the current date and format it.
            current_date_str = datetime.now().strftime('%Y-%m-%d')
            # Inject the current date and language instruction into the prompt for the agent.
            prompt_with_date = (
                f"Today's date is {current_date_str}. Please answer the following user query in Chinese: '{user_input}'.\n"
                f"Important:\n"
                f"1. When you decide to use a tool, think about the appropriate language for the query. "
                f"For Chinese market tools (like AShareNews, AShareMarketData), use Chinese keywords. "
                f"For international market tools (like FinancialNews, USStockMarketData), please translate the query to English keywords.\n"
                f"2. If a tool returns irrelevant or unsatisfactory results, try rephrasing your query with more specific keywords and call the tool again before giving up."
            )

            print(f"--- System Info: Sending the following to agent ---\n{prompt_with_date}\n-------------------------------------------------")
            
            # Run the agent with the enhanced prompt
            response = agent_executor.invoke({"input": prompt_with_date})
            print(f"Agent: {response['output']}")

        except Exception as e:
            print(f"An error occurred: {e}")


if __name__ == "__main__":
    main() 