import logging
import datetime
import os

formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
now = datetime.datetime.now()
current_date = now.strftime("%Y_%m_%d")

# 创建一个独立的日志记录器
logger_sim = logging.getLogger("SimModel")
logger_sim.setLevel(logging.DEBUG)  # 设置日志级别

# 设置日志路径
log_sim_path = f'log/SimModel/{current_date}.log'
os.makedirs(os.path.dirname(log_sim_path), exist_ok=True)

# 创建文件处理器并设置日志格式
file_handler_sim = logging.FileHandler(log_sim_path, mode='a')
file_handler_sim.stream = open(file_handler_sim.baseFilename, file_handler_sim.mode, buffering=1, encoding='utf-8')
file_handler_sim.setFormatter(formatter)
logger_sim.addHandler(file_handler_sim)

# 创建控制台日志
# console_handler_sim = logging.StreamHandler()                # 默认输出到 sys.stderr
# console_handler_sim.setFormatter(formatter)                  # 沿用上面定义好的格式
# logger_sim.addHandler(console_handler_sim)

logger_cot = logging.getLogger("CoT")
logger_cot.setLevel(logging.DEBUG)

log_cot_path = f'log/CoT/{current_date}.log'
os.makedirs(os.path.dirname(log_cot_path), exist_ok=True)

file_handler_cot = logging.FileHandler(log_cot_path, mode='a')
file_handler_cot.stream = open(file_handler_cot.baseFilename, file_handler_cot.mode, buffering=1, encoding='utf-8')
file_handler_cot.setFormatter(formatter)
logger_cot.addHandler(file_handler_cot)

console_handler_cot = logging.StreamHandler()
console_handler_cot.setFormatter(formatter)
logger_cot.addHandler(console_handler_cot)

if __name__ == '__main__':
    logger_cot.info('测试中文符号 ¥')
    logger_cot.handlers[0].flush()