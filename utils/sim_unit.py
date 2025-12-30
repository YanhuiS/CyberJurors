import json
import asyncio
import os
import csv
import openai
import sys
import numpy as np
import random
_file = os.path.abspath(__file__)
for _ in range(2):
    _file = os.path.dirname(_file)
if _file not in sys.path:
    sys.path.insert(0, _file)
from utils.agent import CommentAgent, SummaryAgent, JudgeAgent
from utils.normal_utils import safe_dump, get_temp_filename, build_image_url, MaxAttempt
from utils import prompt
from utils.logger import logger_sim
from utils import settings

class SimUnit():
    def __init__(self, config, fend_model=None, id=0):
        super().__init__()
        logger_sim.debug(f"SimUnit {id} initialize")
        self.unit_id = id
        self.config = config
        self.current_comment_result = []
        self.mf_text = []
        self.following_network = None
        if not config['dynamic_following']:
            self.following_network_path = config['following_network_default_path']
            self.build_following_network()
        # self.client = config['client']
        self.async_client = config['async_client']

        self.fend_model = fend_model

        if not fend_model:
            self.result_path = config['result_path']
            with open(self.result_path, 'r', encoding='utf-8') as f:
                self.result_data = json.load(f)
            self.task_data = [item for item in self.result_data if not item['sim_finish']]

        # 从配置文件中读取评论智能体的人物画像
        with open(config['profile_path'], 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            comment_agent_profiles = list(reader)

        # 创建评论智能体
        self.comment_agent_list = []
        for profile in comment_agent_profiles:
            agent = CommentAgent(self, profile)
            self.comment_agent_list.append(agent)

        self.num_comment_agents = len(self.comment_agent_list)
        self.mf_math = [[prompt.DEFAULT_TRUSTING_SCORE] * self.num_comment_agents]

        # 创建分析智能体
        self.summary_agent = SummaryAgent(self)

        self.judge_agent = JudgeAgent(self)

        # 设置调度器
        self.schedule = AsyncScheduler(self)

    async def run(self):
        for item in self.task_data:
            self.fetch_item(item)
            self.upload()
            await self.schedule.simulate()
            if not self.config['judge_each_epoch']:
                await self.schedule.judge()
            self.item['sim_finish'] = True
            self.download()

    def clear(self):
        self.comment_result = []
        self.current_comment_result = []
        self.mf_text = []
        if self.config['dynamic_following']:
            self.following_network = None

    def fetch_item(self, item):
        logger_sim.debug(f"item {item['case_id']} is fetched by unit {self.unit_id}")
        self.clear()
        self.item = item
        self.comment_path = self.config['comment_path_template'].format(item_id=self.item['case_id'])
        self.comment_temp_path = get_temp_filename(self.comment_path)
        self.mf_text_path = self.config['mf_text_path_template'].format(item_id=self.item['case_id'])
        self.content_text_prompt = prompt.get_case_info_text(item)

    def reset_item(self):
        logger_sim.warning(f"item {self.item['case_id']} reset")
        self.item['epoch'] = 0
        self.item['stage'] = 0
        self.item['sim_finish'] = False
        self.clear()

    def build_following_network(self):
        with open(self.following_network_path, 'r', encoding='utf-8') as f:
            self.following_network = json.load(f)

    def upload(self):
        logger_sim.debug(f"item {self.item['case_id']} is uploading")
        item_epoch = self.item['epoch']
        item_stage = self.item['stage']

        if item_epoch >= self.config['max_epoch']:
            with open(self.comment_path, 'r', encoding='utf-8') as f:
                self.comment_result = json.load(f)[:item_epoch]
            self.current_comment_result = self.comment_result[item_epoch - 1]
            with open(self.mf_text_path, 'r', encoding='utf-8') as f:
                self.mf_text = json.load(f)[:item_epoch]

        if item_epoch > 0 or item_stage > 0:
            try:
                epoch_revision = 0 if item_stage > 0 else -1
                with open(self.comment_path, 'r', encoding='utf-8') as f:
                    self.comment_result = json.load(f)[:item_epoch + epoch_revision + 1]
                self.current_comment_result = self.comment_result[item_epoch + epoch_revision]
            except Exception as e:
                logger_sim.error(f"item {self.item['case_id']} fail to upload comment: {e}")
                self.reset_item()
                return False
        else:
            self.comment_result = []
            self.current_comment_result = []
        
        if self.config['to_summary']:
            if item_epoch > 0 or item_stage > 1:
                try:
                    epoch_revision = 1 if item_stage > 1 else 0
                    with open(self.mf_text_path, 'r', encoding='utf-8') as f:
                        self.mf_text = json.load(f)[:item_epoch + epoch_revision]
                except Exception as e:
                    logger_sim.error(f"item {self.item['case_id']} fail to upload mf: {e}")
                    self.reset_item()
                    return False
            else:
                self.mf_text = []
                self.mf_math = [[prompt.DEFAULT_TRUSTING_SCORE] * self.num_comment_agents]
        return True
        
    def download(self):
        logger_sim.debug(f"item {self.item['case_id']} is downloading")
        if self.fend_model:
            asyncio.create_task(self.fend_model.download())
        else:
            safe_dump(self.result_data, self.result_path)

    def comment_agent_activate(self, max_num):
        if self.config['activate_type'] == 'random':
            return self.comment_agent_activate_random(max_num)
        elif self.config['activate_type'] == 'first':
            return self.comment_agent_list[:max_num]
        logger_sim.error(f"invalid activate_type: {self.config.get('activate_type', 'not found')}")

    def comment_agent_activate_random(self, max_num):
        active_agents = random.sample(self.comment_agent_list, min(self.num_comment_agents, max_num))
        return active_agents
    
class AsyncScheduler():
    def __init__(self, model):
        self.model = model
        self.config = model.config

    async def simulate(self):
        while self.model.item['epoch'] < self.config['max_epoch']:
            await self.step()
        self.model.item['sim_finish'] = True

    async def step(self):
        if self.model.item['stage'] == 0:
            logger_sim.info(f"item {self.model.item['case_id']} start COMMENT phase in epoch {self.model.item['epoch']}")
            await self.comment(self.model.comment_agent_activate(self.config['max_comment_agent']))
            self.model.item['stage'] = 1
        elif self.model.item['stage'] == 1:
            logger_sim.info(f"item {self.model.item['case_id']} start SUMMARY phase in epoch {self.model.item['epoch']}")
            await self.summary()
            self.model.item['stage'] = 2 if self.config['judge_each_epoch'] else 3
        elif self.model.item['stage'] == 2:
            logger_sim.info(f"item {self.model.item['case_id']} start JUDGE phase in epoch {self.model.item['epoch']}")
            await self.judge()
            self.model.item['stage'] = 3
        elif self.model.item['stage'] == 3:
            logger_sim.info(f"item {self.model.item['case_id']} start UPDATE phase in epoch {self.model.item['epoch']}")
            await self.update()
            self.model.item['stage'] = 0
            self.model.item['epoch'] += 1
        await asyncio.to_thread(self.model.download)
        logger_sim.handlers[0].flush()
    
    async def comment(self, agent_list):
        try:
            # 直接使用当前事件循环，不再创建新循环
            tasks = [agent.comment() for agent in agent_list]
            agent_outputs = await asyncio.gather(*tasks, return_exceptions=True)
            
            # 处理结果，过滤异常
            valid_outputs = []
            for i, result in enumerate(agent_outputs):
                if isinstance(result, MaxAttempt):
                    raise MaxAttempt
                if isinstance(result, Exception):
                    logger_sim.error(f"Agent {agent_list[i].agent_id} failed: {result}")
                    valid_outputs.append(agent_list[i].default_result)
                else:
                    valid_outputs.append(result)
            
            # 保存结果
            with open(self.model.comment_temp_path, 'w', encoding='utf-8') as f:
                json.dump(valid_outputs, f, ensure_ascii=False, indent=2)
            
            await asyncio.to_thread(self.merge_comment_file, self.model.comment_temp_path, self.model.comment_path)
            os.remove(self.model.comment_temp_path)
            self.model.current_comment_result = valid_outputs
            
        except Exception as e:
            logger_sim.error(f"item {self.model.item['case_id']} comment phase failed: {type(e).__name__} -> {e}")
            if isinstance(e, MaxAttempt):
                raise MaxAttempt

    def merge_comment_file(self, temp_path, result_path):
        # 文件合并逻辑保持不变，但通过asyncio.to_thread调用
        logger_sim.debug(f"item {self.model.item['case_id']} merge comment file at epoch {self.model.item['epoch']}")
        if self.model.item['epoch'] == 0:
            logger_sim.debug(f"comment result file not exist, create new one at {result_path}")
            with open(temp_path, 'r', encoding='utf-8') as f:
                temp_data = json.load(f)
            result_data = []
            result_data.append(temp_data)
            with open(result_path, 'w', encoding='utf-8') as f:
                json.dump(result_data, f, ensure_ascii=False, indent=2)
            return
        
        with open(result_path, 'r', encoding='utf-8') as f:
            result_data = json.load(f)
        with open(temp_path, 'r', encoding='utf-8') as f:
            temp_data = json.load(f)

        item_epoch = self.model.item['epoch']
        if len(result_data) == item_epoch:
            logger_sim.debug(f"{result_path} append latest comment")
            result_data.append(temp_data)
        elif len(result_data) == item_epoch + 1:
            result_data[item_epoch] = temp_data
            logger_sim.debug(f"{result_path} renew latest comment")
        elif len(result_data) > item_epoch + 1:
            result_data[item_epoch] = temp_data
            result_data = result_data[:item_epoch]
            logger_sim.warning(f"model.item['epoch'] < comment_file epoch, delete redundant comment")
        else:
            logger_sim.error(f"comment_file mismatch model.item['epoch'] {item_epoch}!")
            self.model.reset_item()
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, ensure_ascii=False, indent=2)

    async def summary(self):
        try:
            result = await self.model.summary_agent.summary()
            self.model.mf_text.append(result)
            
            # 使用线程池执行文件IO
            await asyncio.to_thread(self.save_mf_data)
            
        except Exception as e:
            logger_sim.error(f"item {self.model.item['case_id']} summary phase failed: {e}")

    def save_mf_data(self):
        """同步保存MF数据"""
        safe_dump(self.model.mf_text, self.model.mf_text_path)

    async def update(self):
        pass

    async def judge(self):
        try:
            result = await self.model.judge_agent.judge()
            self.process_judge_result(result)
        except Exception as e:
            logger_sim.error(f"item {self.model.item['case_id']} judge phase failed: {e}")

    def process_judge_result(self, result):
        for k, v in result.items():
            self.model.item[k] = v
        if self.config['judge_each_epoch']:
            k = f"Conclusion_{self.model.item['epoch']}"
            print(f'item {self.model.item["id"]} judged as {self.model.item[k]} at {k}')
        else:
            print(f'item {self.model.item["id"]} judged as {self.model.item["Conclusion"]}')

if __name__ == '__main__':
    logger_sim.info('####################'*5)
    api_key = settings.OPENAI_API_KEY
    client = openai.OpenAI(api_key=api_key, base_url='https://yunwu.ai/v1')
    async_client = openai.AsyncOpenAI(api_key=api_key, base_url='https://yunwu.ai/v1')
    config = {
        'result_path': 'result/testing_mf/result.json', 
        # 'client': client, 
        'async_client': async_client, 
        'profile_path': 'profiles/profiles_17.csv', 
        'comment_path_template': 'result/testing_mf/comments/item_{item_id}.json', 
        'mf_text_path_template': 'result/testing_mf/mf_text/item_{item_id}.json', 
        'mf_math_path_template': 'result/testing_mf/mf_math/item_{item_id}.npy', 
        'comment_model': 'gpt-4o-mini', 
        'summary_model': 'gpt-4o-mini', 
        'judge_model': 'gpt-4o-mini', 
        'activate_type': 'first', 
        'max_comment_agent': 100, 
        'max_tokens': 1024, 
        'base_wait_time': 0.04, 
        'temperature': 1.0, 
        'max_epoch': 5, 
        # 'max_workers': 16, 
        # 'batch_size': 16, 
        'seed': 42, 
        # 'default_pred': None, 
        'to_summary': True, 
        'judge_each_epoch': True
    }
    os.makedirs(os.path.dirname(config['result_path']), exist_ok=True)
    os.makedirs(os.path.dirname(config['comment_path_template']), exist_ok=True)
    os.makedirs(os.path.dirname(config['mf_text_path_template']), exist_ok=True)
    # os.makedirs(os.path.dirname(config['mf_math_path_template']), exist_ok=True)
    random.seed(config['seed'])
    
    sim_model = SimUnit(config)
    asyncio.run(sim_model.run())
