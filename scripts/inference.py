import os
import sys
import random
import asyncio
import tracemalloc
import yaml
from pathlib import Path
import openai
import json
_file = os.path.abspath(__file__)
for _ in range(2):
    _file = os.path.dirname(_file)
if _file not in sys.path:
    sys.path.insert(0, _file)
from utils.model import SimFEND
from utils.logger import logger_sim
from utils import settings


def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    api_key = settings.OPENAI_API_KEY
    base_url = settings.BASE_URL
    async_client = openai.AsyncOpenAI(api_key=api_key, base_url=base_url)
    config['async_client'] = async_client
    config['result_path'] = str(Path(config['result_dir']) / config['result_path'])
    config['comment_path_template'] = str(Path(config['result_dir']) / config['comment_path_template'])
    config['mf_text_path_template'] = str(Path(config['result_dir']) / config['mf_text_path_template'])
    if config.get('following_network_default_path', None):
        config['following_network_default_path'] = str(Path(config['result_dir']) / config['following_network_default_path'])
    if os.path.isfile(config['comment_model']):
        with open(config['comment_model'], 'r', encoding='utf-8') as f:
            config['comment_model'] = json.load(f)
    return config

def inference(config):
    os.makedirs(os.path.dirname(config['result_path']), exist_ok=True)
    os.makedirs(os.path.dirname(config['comment_path_template']), exist_ok=True)
    os.makedirs(os.path.dirname(config['mf_text_path_template']), exist_ok=True)
    random.seed(config['seed'])

    tracemalloc.start()

    model = SimFEND(config)
    asyncio.run(model.task_scheduler.run())

    # 可选：打印内存统计
    snapshot = tracemalloc.take_snapshot()
    top_stats = snapshot.statistics('lineno')
    print("[内存使用前10]")
    for stat in top_stats[:10]:
        print(stat)

def inference_for_debug(config, test_ids):
    os.makedirs(os.path.dirname(config['result_path']), exist_ok=True)
    os.makedirs(os.path.dirname(config['comment_path_template']), exist_ok=True)
    os.makedirs(os.path.dirname(config['mf_text_path_template']), exist_ok=True)
    random.seed(config['seed'])

    tracemalloc.start()

    model = SimFEND(config)
    asyncio.run(model.task_scheduler.items_test(test_ids))

    # 可选：打印内存统计
    snapshot = tracemalloc.take_snapshot()
    top_stats = snapshot.statistics('lineno')
    print("[内存使用前10]")
    for stat in top_stats[:10]:
        print(stat)

if __name__ == '__main__':
    logger_sim.info('####################'*5)
    config_path = 'scripts/config/base_sim.yaml'
    config = load_config(config_path)
    if not os.path.isfile(config['result_path']):
        from scripts import data_preprocess
        data_preprocess.result_preprocess(config['result_path'], 'dataset\\summary_filtered_new.json', './')
        following_path = Path(config['result_dir']) / 'following.json'
        data_preprocess.save_following_network(following_path)
    if False:
        inference(config)
    else:
        test_ids_int = range(3501, 3502)
        test_ids = []
        for id_int in test_ids_int:
            test_ids.append(f"CASE_{id_int:06d}")
        inference_for_debug(config, test_ids=test_ids)
    print('Inference finished.')
