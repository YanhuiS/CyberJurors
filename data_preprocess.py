import json
from pathlib import Path
import os
import openai
import random

from utils.logger import logger_sim


def data_preprocess(result_path, src_path, src_dir='dataset_1326'):
    with open(src_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    for item in data:
        item['sim_finish'] = False
        item['epoch'] = 0
        item['stage'] = 0
        # for evidence in item['case_details']['evidences']:
        #     if evidence['identity'] == '买家' or evidence['identity'] == '卖家':
        #         if evidence['content']['video_paths'] is not None:
        #             for video_id, video_path in enumerate(evidence['content']['video_paths']):
        #                 evidence['content']['video_paths'][video_id] = str(Path(src_dir) / Path(video_path))
        #         if evidence['content']['image_paths'] is not None:
        #             for image_id, image_path in enumerate(evidence['content']['image_paths']):
        #                 evidence['content']['image_paths'][image_id] = str(Path(src_dir) / Path(image_path))
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

if __name__ == '__main__':

    agent_number = 17

    logger_sim.info('####################'*5)
    api_key = 'sk-5PUl7sDNgBKzUUj41PfsuT0TtCPP4FrIbiYSnN7EYSHxfGxd'
    client = openai.OpenAI(api_key=api_key, base_url='https://yunwu.ai/v1')
    async_client = openai.AsyncOpenAI(api_key=api_key, base_url='https://yunwu.ai/v1')
    config = {
        'result_path': f'result/testing_{agent_number}/result.json', 
        # 'client': client, 
        'async_client': async_client, 
        # 'profile_path': 'profiles/profiles_500.csv', 
        'comment_path_template': f'result/testing_{agent_number}/comments/' + 'item_{item_id}.json', 
        'mf_text_path_template': f'result/testing_{agent_number}/mf_text/' + 'item_{item_id}.json', 
        'mf_math_path_template': f'result/testing_{agent_number}/mf_math/' + 'item_{item_id}.npy', 
        'comment_model': 'gpt-4o-mini', 
        'summary_model': 'gpt-4o-mini', 
        'judge_model': 'gpt-4o-mini', 
        'activate_type': 'random', 
        'max_comment_agent': 10, 
        'max_tokens': 1024, 
        'temperature': 1.0, 
        'max_epoch': 3, 
        # 'max_workers': 16, 
        'batch_size': 16, 
        'seed': 42, 
        'default_pred': None, 
        'to_summary': False
    }
    os.makedirs(os.path.dirname(config['result_path']), exist_ok=True)
    os.makedirs(os.path.dirname(config['comment_path_template']), exist_ok=True)
    os.makedirs(os.path.dirname(config['mf_text_path_template']), exist_ok=True)
    # os.makedirs(os.path.dirname(config['mf_math_path_template']), exist_ok=True)
    random.seed(config['seed'])

    data_preprocess(config['result_path'], 'dataset/summary_filtered_old.json', 'dataset')