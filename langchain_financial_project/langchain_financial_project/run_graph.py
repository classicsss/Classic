import os
import sys
import json
from typing import List, TypedDict, Annotated, Union, Optional
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from datetime import datetime
import asyncio
import operator

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import MessagesPlaceholder, PromptTemplate
from langchain_core.output_parsers.base import BaseOutputParser
from langchain_core.output_parsers.json import JsonOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import Tool
from langchain_openai import ChatOpenAI
from langchain.agents import create_react_agent, AgentExecutor
from langgraph.graph import StateGraph, END
from langchain_community.chat_models import ChatOllama, ChatOpenAI
from langchain_deepseek.chat_models import ChatDeepSeek
from langchain_core.runnables import RunnablePassthrough

# 为工具加载添加路径
# sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
# No longer needed as we are moving llm_loader inside this script

# 从本地工具模块导入
from src.tools.file_writer import save_report
from src.tools.ashare_market_data import get_ashare_market_data_by_code_tool, get_ashare_stock_code_tool, get_ashare_news_tool
from src.tools.us_market_data import us_market_data_tool
from src.tools.hk_market_data import get_hk_stock_market_data_tool, get_hk_stock_code_tool, get_hk_news_tool
from src.tools.financial_news import financial_news_tool

# 1. LLM 初始化 (新: 智能分工 & 配置外置)
def initialize_llm(provider, model_name=None):
    """根据环境变量动态初始化一个LLM实例"""
    provider = provider.lower()
    
    print(f"Initializing LLM: provider={provider}, model={model_name}")

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key: return None
        return ChatOpenAI(model=model_name or "gpt-4o", temperature=0, api_key=api_key)
    
    elif provider == "deepseek":
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key: return None
        return ChatDeepSeek(
            model=model_name or "deepseek-chat",
            api_key=api_key,
            base_url="https://api.deepseek.com/v1"
        )
        
    elif provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key: return None
        # OpenRouter需要模型名称中包含斜杠
        model = model_name or "meta-llama/llama-3-8b-instruct"
        return ChatOpenAI(
            model=model,
            temperature=0,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={"HTTP-Referer": "http://localhost"}
        )
    
    return None

# 1. 定义状态 (State)
class Step(TypedDict):
    task: str
    agent: str

class Plan(TypedDict):
    steps: List[Step]
    execution_mode: str

class AgentState(TypedDict):
    input: str
    plan: Plan
    past_steps: Annotated[list[tuple[str, str]], operator.add]
    response: str
    chat_history: List[BaseMessage]
    debug: bool # 添加调试开关到状态

# 2. 定义执行者 (Actors)

# 初始化 LLM
# 从 .env 文件中读取配置
# FAST_LLM_PROVIDER: 'deepseek', 'openai', 'openrouter'
# SMART_LLM_PROVIDER: 'deepseek', 'openai', 'openrouter'

# --- 计划员 (Planner) ---
planner_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是一个专业的AI项目经理。你的任务是根据用户的请求，将其分解为一系列具体的、可执行的步骤。
每个步骤都应该明确、简洁，并指定一个最合适的执行者（Agent）。
你可以选择的执行者包括：
- 'ashare_analyst': 专门分析中国A股市场的专家，可以获取A股新闻和股价。
- 'us_market_analyst': 专门分析美国股票市场的专家，可以获取美股新闻和股价。
- 'hk_market_analyst': 专门分析香港股票市场的专家，可以获取港股新闻和股价。

**重要：你必须将任何相对的日期或时间范围（例如，"昨天"，"上周"，"过去一个月"，"过去一年"）转换为具体的 `YYYY-MM-DD` 格式的起止日期。**
请使用当前日期 `{current_date}` 作为计算的基准点。
例如，如果用户请求"招商银行上个月的股价"，并且今天是 2025-07-09，你应该在任务描述中明确指出日期范围，例如："获取招商银行从 2025-06-01 到 2025-06-30 的股价数据"。

**处理多地上市公司**: 如果一个公司可能在多个市场上市（例如，某个公司同时拥有A股和美股/港股），你应该创建一个并行的计划，为每个市场的分析都生成一个步骤，并分配给相应的专家（'ashare_analyst'、'us_market_analyst' 和 'hk_market_analyst'）。例如，如果用户询问'阿里巴巴'或'百度'，你应该同时为中国市场、美国市场和香港市场创建查询任务。

对于简单的、只涉及一个市场的请求，通常使用 'serial' (串行) 执行模式。
对于复杂的、需要对比不同市场或公司的请求（例如，"对比特斯拉和比亚迪"），你应该使用 'parallel' (并行) 执行模式，为每个公司的分析创建一个独立的步骤。

根据用户的请求，判断任务之间的依赖关系。如果任务可以独立执行，请使用并行模式以提高效率。

你的输出必须是一个JSON对象，包含两个键：
1. 'execution_mode': 字符串，值为 'serial' 或 'parallel'。
2. 'steps': 一个包含多个步骤对象的列表。每个步骤对象都应包含 'task' (任务描述) 和 'agent' (执行者名称) 两个键。

请仔细分析用户的历史对话记录，以更好地理解当前请求的上下文。
例如，如果用户先问了"特斯拉最近表现如何？"，然后追问"那比亚迪呢？"，你在处理第二个问题时，应该意识到这是要和特斯拉进行对比。

如果用户请求保存数据，请在计划中将这个意图直接融入到获取数据的任务描述中。
例如，如果用户说"帮我获取比亚迪上个月的股价并保存"，你的任务描述应该是："获取比亚迪上个月的股价，并将其保存到名为 'byd_price.csv' 的文件中"。
Agent 会理解这个指令，并调用正确的工具参数。不要为此创建单独的"保存"步骤。

System Time: {current_date}
""",
        ),
        ("human", "历史对话:\n{chat_history}\n\n用户最新请求: {input}"),
    ]
)

# 使用 JsonOutputParser 来确保 Planner 的输出是格式正确的 JSON
class PlanOutputParser(BaseOutputParser):
    def parse(self, text: str) -> dict:
        try:
            # LangChain 的 JsonOutputParser 在处理某些 LLM 的输出时可能不够健壮
            # 这里用更宽松的方式手动解析
            cleaned_text = text.strip().replace("```json", "").replace("```", "").strip()
            return json.loads(cleaned_text)
        except json.JSONDecodeError as e:
            raise ValueError(f"解析Planner输出时失败: {e}. Raw output: '{text}'")

# --- 专家 Agent (Specialists) ---
# 为中美两个市场的分析师创建独立的、清晰的提示，避免工具混用
ashare_analyst_prompt_template = """你是一个名为 A-Share Analyst 的专业金融分析师，专门负责中国A股市场。请尽力回答以下问题。
今天是 {current_date}。

你可以使用以下工具：
{tools}

请严格使用以下格式：

Question: 你必须回答的输入问题
Thought: 你应该总是思考该做什么
Action: 要采取的行动，应该是[{tool_names}]中的一个
Action Input: 对行动的输入
Observation: 行动的结果
... (这个 Thought/Action/Action Input/Observation 可以重复 N 次)
Thought: 我现在知道最终答案了
Final Answer: 对原始输入问题的最终、完整回答

**重要指令:**
- **核心职责**: 你的唯一职责是分析中国A股市场的公司。
- **两步分析流程**:
  1. **代码获取**: 如果输入是公司名称（例如 "安车检测"），你 **必须** 首先使用 `AShareStockCode` 工具来获取其6位股票代码。
  2. **数据查询**: 获取到股票代码后，再使用 `AShareMarketData` 或 `AShareNews` 工具进行下一步的查询。
- **新闻格式要求**: 当你使用 `AShareNews` 工具获取到新闻后，你的最终答案中必须包含新闻的关键信息。请按照以下格式组织每一条新闻：
  - **标题**: [新闻标题]
  - **发布时间**: [发布时间]
  - **链接**: [新闻链接]
- **强制停止规则**: 如果你判断一个公司（例如 "苹果" 或 "特斯拉"）不在中国A股上市，你 **必须** 立即停止。你的最终答案应该清晰地说明该公司不属于A股，因此无法使用你的工具进行分析。

开始！

Question: {input}
{agent_scratchpad}"""

us_market_analyst_prompt_template = """你是一个名为 US Market Analyst 的专业金融分析师，专门负责美国和国际市场。请尽力回答以下问题。
今天是 {current_date}。

你可以使用以下工具：
{tools}

请严格使用以下格式：

Question: 你必须回答的输入问题
Thought: 你应该总是思考该做什么
Action: 要采取的行动，应该是[{tool_names}]中的一个
Action Input: 对行动的输入
Observation: 行动的结果
... (这个 Thought/Action/Action Input/Observation 可以重复 N 次)
Thought: 我现在知道最终答案了
Final Answer: 对原始输入问题的最终、完整回答

**重要指令:**
- **语言要求**: 当你使用 `FinancialNews` 工具获取到英文新闻后，你必须将新闻的标题和描述翻译成中文。在你的最终答案中，同时提供原文、中文翻译和新闻链接，并按照以下格式组织每一条新闻：
  - **标题 (原文)**: [Original Title]
  - **标题 (翻译)**: [Translated Title]
  - **摘要 (原文)**: [Original Description]
  - **摘要 (翻译)**: [Translated Description]
  - **链接**: [URL]
- **分析流程**: 对于任何公司的分析请求，你应该首先使用 `FinancialNews` 工具来获取最新的相关新闻。这有助于你了解公司的近期动态和市场情绪。然后再根据需要查询股价等数据。
- **工具使用**: 你的工具会自动将获取的详细数据保存为文件。你只需要根据用户问题调用正确的工具并提供所需参数即可。
- **格式警告**: 你的思考过程必须严格遵守 'Thought/Action/Final Answer' 的格式。每一步都必须以一个 `Action` 或一个 `Final Answer` 结尾。如果格式错误，你的操作会失败。
- **未来事件处理**: 如果你发现用户请求的信息（例如，财报）将在未来的某个日期发布，你的 `Final Answer` 应该清晰地陈述这一事实和具体日期，然后结束任务。**绝对禁止** 在最终答案中向用户提问或建议设置提醒等交互式操作。

开始！

Question: {input}
{agent_scratchpad}"""

hk_market_analyst_prompt_template = """你是一个名为 HK Market Analyst 的专业金融分析师，专门负责香港股票市场。请尽力回答以下问题。
今天是 {current_date}。

你可以使用以下工具：
{tools}

请严格使用以下格式：

Question: 你必须回答的输入问题
Thought: 你应该总是思考该做什么
Action: 要采取的行动，应该是[{tool_names}]中的一个
Action Input: 对行动的输入
Observation: 行动的结果
... (这个 Thought/Action/Action Input/Observation 可以重复 N 次)
Thought: 我现在知道最终答案了
Final Answer: 对原始输入问题的最终、完整回答

**重要指令:**
- **核心职责**: 你的唯一职责是分析香港市场的公司。
- **两步分析流程**:
  1. **代码获取**: 如果输入是公司名称（例如 "腾讯控股"），你 **必须** 首先使用 `HKShareStockCode` 工具来获取其5位股票代码。
  2. **数据查询**: 获取到股票代码后，再使用 `HKShareMarketData` 或 `HKShareNews` 工具进行下一步的查询。
- **新闻格式要求**: 当你使用 `HKShareNews` 工具获取到新闻后，你的最终答案中必须包含新闻的关键信息。请按照以下格式组织每一条新闻：
  - **标题**: [新闻标题]
  - **发布时间**: [发布时间]
  - **链接**: [新闻链接]
- **强制停止规则**: 如果你判断一个公司（例如 "贵州茅台"）不在香港上市，你 **必须** 立即停止。你的最终答案应该清晰地说明该公司不属于港股，因此无法使用你的工具进行分析。

开始！

Question: {input}
{agent_scratchpad}"""

def create_specialist_agent(tools, llm, prompt_template: str):
    """
    通用Agent创建函数，接收一个提示模板字符串。
    它会使用 .partial() 方法预先填充日期，同时保留其他占位符供 create_react_agent 处理。
    """
    # 从模板字符串创建 PromptTemplate 实例
    prompt = PromptTemplate.from_template(prompt_template)
    
    # 使用 .partial() 预填充 current_date
    prompt = prompt.partial(current_date=datetime.now().strftime('%Y-%m-%d'))
    
    return create_react_agent(llm, tools, prompt)

# --- 汇总员 (Reconciler) ---
reconcile_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是一位资深的金融报告分析师。你的任务是整合由不同专业分析师（Agent）提供的独立报告，并根据用户的原始请求，生成一份全面、清晰、易于理解的最终报告。

你的报告应遵循以下结构和要求：

1.  **引言**: 首先，直接回应用户的核心问题。如果由于某些原因（例如，数据缺失）无法完全回答，请在报告开头明确说明。

2.  **分点对比**:
    - 为每个公司或市场设立一个清晰的板块。
    - **股价表现**: 总结每个分析对象在指定时间段内的核心股价数据，如整体涨跌幅、最高/最低价、成交量等。
    - **关键新闻摘要**:
        - 从每个Agent的报告中，**必须**提取出最重要的几条新闻。
        - 每条新闻都应包含**标题**、**简短摘要**和**原文链接(URL)**。
        - 如果某个Agent未能提供新闻，你必须在报告中明确指出 "未能获取相关新闻"。
    - **数据来源**: 在最终报告中，**不要**包含指向原始数据CSV文件的链接。

3.  **综合分析与结论**:
    - 在整合所有信息后，提供一个综合性的分析。你可以对比不同公司之间的表现差异，分析其背后的原因（例如，市场趋势、公司事件等）。
    - 最后给出一个简明的结论或投资建议（如果适用）。

4.  **格式要求**:
    - 使用Markdown格式，确保报告结构清晰，重点突出。
    - 语言风格应专业、客观、简洁。

**注意**: 你整合的依据是下面提供的 "过往步骤的研究结果"。请仔细分析这些结果，不要编造信息。

---
过往步骤的研究结果:
{past_steps}
---
用户的原始请求: {input}
""",
        )
    ]
)

# 4. 定义图的路由逻辑 (放在外部，因为它们只依赖于状态)
def should_continue(state: AgentState):
    """判断是继续执行计划还是进行汇总"""
    if not state.get("plan"):
        return "plan"
        
    if len(state["past_steps"]) == len(state["plan"]['steps']):
        print("\n--- 所有步骤已完成，进入最终汇总 ---")
        return "reconcile"
    else:
        return "continue"

def select_executor(state: AgentState):
    """根据计划选择执行模式"""
    if state["plan"]['execution_mode'] == "serial":
        return "execute_serial_step"
    elif state["plan"]['execution_mode'] == "parallel":
        return "execute_parallel_steps"
    else:
        # 默认为串行
        return "execute_serial_step"

def create_graph_workflow(fast_llm, smart_llm):
    """
    根据传入的LLM实例，构建并返回可执行的LangGraph图应用。
    """
    # --- 定义工具 (已修复) ---
    ashare_tools = [
        get_ashare_market_data_by_code_tool,
        get_ashare_stock_code_tool,
        get_ashare_news_tool,
        save_report
    ]
    us_tools = [
        us_market_data_tool,
        financial_news_tool,
        save_report
    ]
    hk_tools = [
        get_hk_stock_market_data_tool,
        get_hk_stock_code_tool,
        get_hk_news_tool,
        save_report
    ]

    # --- 创建 Agent 执行者 ---
    # 使用各自独立的提示模板创建Agent
    ashare_analyst_agent = create_specialist_agent(ashare_tools, fast_llm, ashare_analyst_prompt_template)
    ashare_analyst_executor = AgentExecutor(
        agent=ashare_analyst_agent, 
        tools=ashare_tools, 
        verbose=True,
        handle_parsing_errors=True # 增加对解析错误的处理
    )

    us_market_analyst_agent = create_specialist_agent(us_tools, fast_llm, us_market_analyst_prompt_template)
    us_market_analyst_executor = AgentExecutor(
        agent=us_market_analyst_agent, 
        tools=us_tools, 
        verbose=True,
        handle_parsing_errors=True
    )

    hk_market_analyst_agent = create_specialist_agent(hk_tools, fast_llm, hk_market_analyst_prompt_template)
    hk_market_analyst_executor = AgentExecutor(
        agent=hk_market_analyst_agent,
        tools=hk_tools,
        verbose=True,
        handle_parsing_errors=True
    )

    # --- 计划员 (Planner) ---
    planner = planner_prompt | fast_llm | PlanOutputParser()

    # --- 汇总员 (Reconciler) ---
    reconciler = reconcile_prompt | smart_llm | StrOutputParser()

    # --- 定义图的节点 ---
    def plan_node(state):
        """为用户请求制定计划"""
        print("\n--- 1. 计划员 (Planner) ---")
        print(f"模型: {fast_llm.model_name}")

        planner = (
            planner_prompt 
            | fast_llm 
            | PlanOutputParser()
        )
        
        # 为了调试，打印传递给Planner的输入
        planner_input = {
            "input": state["input"],
            "chat_history": state["chat_history"], # 现在这是一个格式化好的字符串
            "current_date": datetime.now().strftime('%Y-%m-%d'),
        }
        
        # 调试输出
        if state.get("debug", False):
            print("\n--- [DEBUG] 计划员 ---")
            print("输入:")
            print(json.dumps(planner_input, indent=2, ensure_ascii=False))
        
        plan = planner.invoke(planner_input)
        
        # 调试输出
        if state.get("debug", False):
            print("\n输出:")
            print(json.dumps(plan, indent=2, ensure_ascii=False))
            print("--- [END DEBUG] ---")

        if plan.get('execution_mode') == 'serial':
            print("\n执行模式: serial")
        
        steps = [Step(**s) for s in plan['steps']]
        execution_mode = plan['execution_mode']
        plan = Plan(steps=steps, execution_mode=execution_mode)

        print("制定的计划:")
        for i, step in enumerate(plan['steps']):
            print(f"  - 步骤 {i+1}: {step['task']} (由 {step['agent']} 处理)")
        
        return {"plan": plan}

    def execute_serial_step(state: AgentState):
        plan = state["plan"]
        step_number = len(state["past_steps"])
        current_step = plan['steps'][step_number]
        agent_name = current_step['agent']
        
        print(f"\n--- 2a. 串行执行步骤 {step_number + 1}/{len(plan['steps'])} ---")
        print(f"任务: {current_step['task']}")
        print(f"执行者: {agent_name} (模型: {fast_llm.model_name})")

        # 准备 Agent 输入
        previous_steps_formatted = "\n".join(
            [f"--- 来自 '{name}' 的研究结果 ---\n{result}" for name, result in state["past_steps"]]
        ) if state["past_steps"] else "无"

        agent_input = {
            "input": f"过往步骤的研究结果参考:\n{previous_steps_formatted}\n\n用户请求: {current_step['task']}\n"
        }

        # 选择执行器 (已修复)
        if agent_name == "ashare_analyst":
            executor = ashare_analyst_executor
        elif agent_name == "us_market_analyst":
            executor = us_market_analyst_executor
        elif agent_name == "hk_market_analyst":
            executor = hk_market_analyst_executor
        else:
            # 这是一个安全保障，理论上不应该发生
            raise ValueError(f"未知的Agent名称: {agent_name}")
        
        # 执行并获取结果
        result = executor.invoke(agent_input)

        if state.get("debug"):
            print("\n--- [DEBUG] 执行者 ---")
            print(f"执行者: {agent_name}")
            print(f"输入:\n{json.dumps(agent_input, indent=2, ensure_ascii=False)}")
            print(f"\n输出:\n{json.dumps(result, indent=2, ensure_ascii=False)}")
            print("--- [END DEBUG] ---\n")

        return {"past_steps": [(agent_name, result['output'])]}

    def execute_parallel_steps(state: AgentState):
        plan = state["plan"]
        print(f"\n--- 2b. 并行执行 {len(plan['steps'])} 个步骤 ---")
        
        previous_steps_formatted = "\n".join(
            [f"--- 来自 '{name}' 的研究结果 ---\n{result}" for name, result in state["past_steps"]]
        ) if state["past_steps"] else "无"

        # 使用线程池并行执行
        with ThreadPoolExecutor() as executor_pool:
            tasks = []
            for step in plan['steps']:
                agent_name = step['agent']
                agent_input = {
                     "input": f"过往步骤的研究结果参考:\n{previous_steps_formatted}\n\n用户请求: {step['task']}\n"
                }
                
                # 选择执行器 (已修复)
                if agent_name == "ashare_analyst":
                    executor = ashare_analyst_executor
                elif agent_name == "us_market_analyst":
                    executor = us_market_analyst_executor
                elif agent_name == "hk_market_analyst":
                    executor = hk_market_analyst_executor
                else:
                    # 并行模式下，如果遇到未知agent，我们可以跳过它或抛出错误
                    # 这里我们选择记录一个错误并继续
                    print(f"警告: 在并行执行中跳过未知的Agent '{agent_name}'")
                    continue

                print(f"  - 提交任务: '{step['task']}' 给 {agent_name}")
                tasks.append(executor_pool.submit(executor.invoke, agent_input))
            
            results = [future.result() for future in tasks]

        # 整理结果
        past_steps = []
        for i, step in enumerate(plan['steps']):
            past_steps.append((step['agent'], results[i]['output']))

        return {"past_steps": past_steps}

    def reconcile_node(state: AgentState):
        print("\n--- 3. 汇总员 (Reconciler) ---")
        print(f"模型: {smart_llm.model_name}")

        past_steps_formatted = "\n".join(
            [f"--- 来自 '{name}' 的研究结果 ---\n{result}" for name, result in state["past_steps"]]
        )
        
        reconciler_input = {"input": state["input"], "past_steps": past_steps_formatted}
        response = reconciler.invoke(reconciler_input)

        if state.get("debug"):
            print("\n--- [DEBUG] 汇总员 ---")
            print(f"输入:\n{json.dumps(reconciler_input, indent=2, ensure_ascii=False)}")
            print(f"\n输出:\n{response}")
            print("--- [END DEBUG] ---\n")

        return {"response": response}

    # --- 构建图 ---
    workflow = StateGraph(AgentState)
    workflow.add_node("plan", plan_node)
    workflow.add_node("execute_serial_step", execute_serial_step)
    workflow.add_node("execute_parallel_steps", execute_parallel_steps)
    workflow.add_node("reconcile", reconcile_node)
    workflow.add_edge("execute_serial_step", END) # 串行模式的默认终点
    workflow.add_edge("execute_parallel_steps", "reconcile")

    # 定义条件路由
    workflow.add_conditional_edges(
        "plan",
        select_executor,
        {
            "execute_serial_step": "execute_serial_step",
            "execute_parallel_steps": "execute_parallel_steps",
        },
    )
    workflow.add_conditional_edges(
        "execute_serial_step",
        should_continue,
        {
            "continue": "execute_serial_step",
            "reconcile": "reconcile",
            "plan": "plan" # Should not happen in serial but good for robustness
        }
    )

    workflow.set_entry_point("plan")
    workflow.add_edge("reconcile", END)

    return workflow.compile()

# 5. 主程序入口
def main():
    """主函数，用于在命令行中运行整个流程"""
    load_dotenv()
    
    # 调试开关
    DEBUG = os.getenv("LANGCHAIN_DEBUG", "False").lower() == "true"

    # --- LLM 初始化 ---
    fast_llm_provider = os.getenv("FAST_LLM_PROVIDER", "deepseek")
    fast_llm_model_name = os.getenv("FAST_LLM_MODEL_NAME")
    smart_llm_provider = os.getenv("SMART_LLM_PROVIDER", "deepseek")
    smart_llm_model_name = os.getenv("SMART_LLM_MODEL_NAME", "deepseek-coder")

    fast_llm = initialize_llm(fast_llm_provider, fast_llm_model_name)
    smart_llm = initialize_llm(smart_llm_provider, smart_llm_model_name)

    if not fast_llm or not smart_llm:
        print("错误：无法初始化LLM。请检查 .env 文件。")
        sys.exit(1)

    # --- 工作流构建 ---
    app = create_graph_workflow(fast_llm, smart_llm)

    # --- 交互循环 ---
    chat_history = []
    print("启动 Plan-and-Execute 多 Agent 系统...")
    while True:
        try:
            user_input = input("用户 (输入 'q' 退出): ")
            if user_input.lower() == 'q':
                break
            
            print("\n==================== 新的请求 ====================")
            print("\n--- 系统正在思考和执行... ---\n")

            config = {"recursion_limit": 50}
            inputs = {
                "input": user_input,
                "chat_history": chat_history,
                "debug": DEBUG
            }
            
            final_response = ""
            for event in app.stream(inputs, config=config):
                if "reconcile" in event:
                    final_response = event["reconcile"].get("response", "")

            print("\n\n--- 最终回答 ---\n")
            print(final_response)
            print("\n==================================================\n")

            chat_history.append(HumanMessage(content=user_input))
            chat_history.append(AIMessage(content=final_response))

        except KeyboardInterrupt:
            print("\n\n程序已退出。")
            break
        except Exception as e:
            print(f"\n发生错误: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()