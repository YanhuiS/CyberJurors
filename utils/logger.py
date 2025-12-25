import logging
import datetime
import os

# 创建一个独立的日志记录器
logger_sim = logging.getLogger("SimModel")
logger_sim.setLevel(logging.DEBUG)  # 设置日志级别

# 设置日志路径
now = datetime.datetime.now()
current_date = now.strftime("%Y_%m_%d")
log_path = f'log/SimModel/{current_date}.log'
os.makedirs(os.path.dirname(log_path), exist_ok=True)

# 创建文件处理器并设置日志格式
file_handler = logging.FileHandler(log_path, mode='a')
file_handler.stream = open(file_handler.baseFilename, file_handler.mode, buffering=1, encoding='utf-8')
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)

# 将文件处理器添加到日志记录器
logger_sim.addHandler(file_handler)

if __name__ == '__main__':
    logger_sim.info('测试中文符号 ¥')
    logger_sim.handlers[0].flush()