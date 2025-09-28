# Gunicorn config file
# Docs: https://docs.gunicorn.org/en/stable/settings.html

# 1. 基础设置 (Worker Processes)
#    - workers: The number of worker processes for handling requests.
#      A good starting rule is (2 x $num_cores) + 1.
workers = 4

# 2. 网络设置 (Server Socket)
#    - bind: The socket to bind to.
#      '0.0.0.0:5000' makes the app accessible from any IP address on port 5000.
bind = "0.0.0.0:21012"

# 3. 超时设置 (Timeout)
#    - timeout: Workers silent for more than this many seconds are killed and restarted.
#      We increase this from the default of 30s to 120s to allow for long-running LLM tasks.
timeout = 600

# 4. 日志设置 (Logging)
#    - accesslog: The path to the access log file. '-' means log to stdout.
#    - errorlog: The path to the error log file. '-' means log to stdout.
accesslog = "-"
errorlog = "-"

# 5. 进程命名 (Process Naming)
#    - proc_name: A base to use with setproctitle for process naming.
#      Makes it easier to identify the Gunicorn processes.
proc_name = "financial_analyst_app" 