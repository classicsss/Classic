import os
from langchain_core.tools import tool
from loguru import logger
import re
import json

# 修正：路径应该是相对于项目根目录的 'output'
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

def sanitize_filename(filename):
    """
    清理文件名，移除或替换不兼容的字符，特别是处理LLM可能生成的多余引号。
    """
    # 移除路径相关的斜杠
    filename = re.sub(r'[/\\]', '', filename)
    # 移除可能存在于开头和结尾的引号
    filename = filename.strip('\'"')
    # 将其他不建议的字符替换为下划线
    filename = re.sub(r'[^a-zA-Z0-9_.-]', '_', filename)
    return filename

def write_to_file(filename: str, content: str) -> str:
    """
    核心的文件写入函数，将内容保存到output目录下的指定文件中。
    这个函数不被LangChain直接作为工具，而是作为内部逻辑被其他工具调用。
    """
    safe_filename = sanitize_filename(filename)
    file_path = os.path.join(output_dir, safe_filename)

    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        logger.info(f"报告已成功保存至: {file_path}")
        return f"报告已成功保存至: {file_path}"
    except Exception as e:
        logger.error(f"保存文件失败: {e}")
        return f"错误：无法将报告保存至 {file_path}。原因: {e}"

@tool
def save_report(raw_input: str) -> str:
    """
    (供Agent使用) 用于将生成的分析报告或任何文本内容保存到文件中。
    输入必须是一个包含JSON对象的字符串，JSON对象应包含'filename'和'content'两个键。
    
    示例:
    Action Input:
    ```json
    {
      "filename": "aapl_report_2025.txt",
      "content": "苹果公司股价表现强劲，但其市盈率需要关注。"
    }
    ```
    """
    # 尝试从markdown代码块中提取JSON
    match = re.search(r"```json\s*(\{.*?\})\s*```", raw_input, re.DOTALL)
    if match:
        json_str = match.group(1)
    else:
        # 如果没有找到markdown块，则假定整个输入就是JSON字符串
        json_str = raw_input

    try:
        # 解析JSON字符串
        data = json.loads(json_str)
        filename = data.get("filename")
        content = data.get("content")

        if not filename or not content:
            return "错误：输入的JSON中必须包含 'filename' 和 'content' 两个键。"

        # 调用核心写入函数
        return write_to_file(filename, content)

    except json.JSONDecodeError:
        return f"错误：输入格式无法被解析为有效的JSON。请检查格式。收到的输入: {raw_input}"
    except Exception as e:
        return f"处理输入并保存文件时发生未知错误: {e}" 