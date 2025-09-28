import os
import sys
from flask import Flask, request, jsonify, render_template, send_from_directory, Response
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
import logging

from loguru import logger

# 将 run_graph 所在的目录添加到系统路径中，以便导入
# (这是一个简单的解决方案，在大型项目中可能会使用更复杂的包管理)
# sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from run_graph import initialize_llm, create_graph_workflow

# --- 初始化 Flask 应用 ---
app = Flask(__name__)

# 定义输出文件夹的绝对路径
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')

# --- 安全设置 ---
# 1. CORS 设置：默认情况下，允许所有源。在生产环境中，应将其限制为您的前端域名。
# 例如: CORS(app, resources={r"/chat": {"origins": "https://your-frontend-domain.com"}})
CORS(app)

# 2. 速率限制设置
#    - get_remote_address 是默认的key_func，这里显式指定以便理解。
#    - default_limits 是应用于所有路由的全局限制。
#    - 我们将为 /chat 路由设置更严格的特定限制。
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["200 per day", "50 per hour"]
)

# --- 全局加载和初始化 ---
# 在应用启动时，只执行一次重量级操作
load_dotenv()

print("正在初始化LLM和图工作流...")
fast_llm_provider = os.getenv("FAST_LLM_PROVIDER", "deepseek")
fast_llm_model_name = os.getenv("FAST_LLM_MODEL_NAME", "deepseek-chat")
smart_llm_provider = os.getenv("SMART_LLM_PROVIDER", "deepseek")
smart_llm_model_name = os.getenv("SMART_LLM_MODEL_NAME", "deepseek-coder")

fast_llm = initialize_llm(fast_llm_provider, fast_llm_model_name)
smart_llm = initialize_llm(smart_llm_provider, smart_llm_model_name)

if not fast_llm or not smart_llm:
    print("致命错误：无法初始化LLM。请检查 .env 文件中的API密钥。")
    sys.exit(1)

# 创建图应用实例
graph_app = create_graph_workflow(fast_llm, smart_llm)
print("系统已就绪，等待请求...")

# --- API 路由定义 ---
@app.route('/')
def index():
    """提供前端聊天页面"""
    return render_template('index.html')

@app.route('/api/files', methods=['GET'])
def list_files():
    """提供 output 文件夹中所有 .csv 文件的列表，按修改时间降序排列"""
    if not os.path.exists(OUTPUT_DIR):
        return jsonify([])
    
    try:
        files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.csv')]
        
        # 按修改时间对文件进行排序（降序）
        files_with_mtime = []
        for f in files:
            file_path = os.path.join(OUTPUT_DIR, f)
            try:
                mtime = os.path.getmtime(file_path)
                files_with_mtime.append((f, mtime))
            except OSError:
                # 如果文件在获取修改时间时被删除，则忽略
                continue

        # 按mtime降序排序
        sorted_files = sorted(files_with_mtime, key=lambda x: x[1], reverse=True)
        
        # 只返回文件名
        filenames = [f[0] for f in sorted_files]
        
        return jsonify(filenames)
    except Exception as e:
        logger.error(f"列出文件时出错: {e}")
        return jsonify({"error": "无法列出文件"}), 500

@app.route('/download/<path:filename>')
def download_file(filename):
    """安全地提供 output 文件夹中文件的下载"""
    return send_from_directory(OUTPUT_DIR, filename, as_attachment=True)

@app.route('/chat', methods=['POST'])
@limiter.limit("20 per minute") # 为此路由应用特定的速率限制
def chat():
    """处理聊天请求，并以流式响应返回每一步的进展"""
    try:
        data = request.json
        user_input = data.get('message')
        if not user_input:
            # 对于流式端点，我们不能返回JSON错误，但可以提前退出
            return Response("Error: Message content cannot be empty", status=400)

        # --- 聊天历史处理 ---
        chat_history_raw = data.get('history', [])
        MAX_HISTORY_PAIRS = 5
        if len(chat_history_raw) > MAX_HISTORY_PAIRS * 2:
            chat_history_raw = chat_history_raw[-(MAX_HISTORY_PAIRS * 2):]
        
        formatted_history_str = ""
        for msg in chat_history_raw:
            formatted_history_str += f"{msg['role'].capitalize()}: {msg['content']}\n"
        
        print(f"\n收到流式请求: {user_input}")

        def generate_stream():
            import json
            # 准备图的输入
            inputs = {
                "input": user_input,
                "chat_history": formatted_history_str,
                "debug": True
            }
            config = {"recursion_limit": 50}
            
            final_response = ""
            try:
                # 使用 stream() 方法并迭代事件
                for event in graph_app.stream(inputs, config=config):
                    for key, value in event.items():
                        # 我们只关心图节点的事件
                        if key in ["plan", "execute_serial_step", "execute_parallel_steps", "reconcile"]:
                            # 格式化事件以便发送到前端
                            # 'plan' 节点完成后，我们能拿到具体的计划步骤
                            if key == "plan" and "steps" in value:
                                plan_details = [f"步骤 {i+1}: {s['task']} (由 {s['agent']} 处理)" for i, s in enumerate(value['steps'])]
                                event_data = {"type": "plan", "data": {"plan": plan_details}}
                            # 'reconcile' 节点完成后，我们拿到最终答案
                            elif key == "reconcile" and "response" in value:
                                final_response = value["response"]
                                event_data = {"type": "final_response", "data": {"response": final_response}}
                            # 对于其他执行节点，我们可以发送一个通用的状态更新
                            else:
                                event_data = {"type": "step", "data": {"step_name": key, "status": "completed"}}
                            
                            # 以SSE格式发送JSON数据
                            yield f"data: {json.dumps(event_data)}\n\n"
                
                print(f"流式响应完成。最终回答: {final_response[:80]}...")

            except Exception as e:
                print(f"流式处理中发生错误: {e}")
                error_data = {"type": "error", "data": {"message": str(e)}}
                yield f"data: {json.dumps(error_data)}\n\n"

        # 返回一个流式响应
        return Response(generate_stream(), mimetype='text/event-stream')

    except Exception as e:
        print(f"处理 /chat 请求时发生严重错误: {e}")
        # 对于流式端点的父级错误，我们无法发送JSON，所以这里只在服务器端记录
        # 客户端的 EventSource 会触发 'onerror' 事件
        return Response("Internal Server Error", status=500)

# --- 运行应用 ---
if __name__ == '__main__':
    # 注意: debug=True 会让Flask应用重启两次，这可能导致初始化函数运行两次
    # 在生产环境中应使用Gunicorn等WSGI服务器
    app.run(host='0.0.0.0', port=21012, debug=False) 