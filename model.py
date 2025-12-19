import json
import asyncio
import os
import openai
import sys
import random
from utils.sim_unit import SimUnit

_file = os.path.abspath(__file__)
for _ in range(2):
    _file = os.path.dirname(_file)
if _file not in sys.path:
    sys.path.insert(0, _file)

from utils.normal_utils import safe_dump, get_temp_filename
from utils.logger import logger_sim

class SimFEND:
    def __init__(self, config):
        self.config = config
        self.num_sim_unit = max(config['summary_batch_size'], config['judge_batch_size'], config['comment_batch_size'])
        self.sim_units = []
        for id in range(self.num_sim_unit):
            sim_unit = SimUnit(config, self, id)
            self.sim_units.append(sim_unit)
        self.result_path = config['result_path']
        self.result_temp_path = get_temp_filename(self.result_path)
        with open(self.result_path, 'r', encoding='utf-8') as f:
            self.result_data = json.load(f)
        self.task_scheduler = AsyncTaskScheduler(self)
    
    def download(self):
        safe_dump(self.result_data, self.result_path)
        logger_sim.info("result downloaded")

class AsyncTaskScheduler:
    def __init__(self, fend_model):
        self.fend_model = fend_model
        self.config = fend_model.config
        self.task_stack = []
        self.comment_list = []
        self.summary_list = []
        self.update_list = []
        self.judge_list = []
        self.need_download = False

    def upload_task(self):
        self.task_stack = [item for item in self.fend_model.result_data if not item['sim_finish']]
        self.task_stack.reverse()

    def upload_unit(self, unit):
        success_flag = unit.upload()
        if not success_flag:
            unit.item = None
        return success_flag
    
    async def run(self):
        self.upload_task()
        while self.task_stack:
            self.need_download = False
            self.assign_task()
            await self.execute_batch_task()
            if self.need_download:
                self.fend_model.download()

    async def items_test(self, item_ids):
        self.task_stack = [item for item in self.fend_model.result_data if item['id'] in item_ids]
        while self.task_stack:
            self.need_download = False
            self.assign_task()
            await self.execute_batch_task()
            if self.need_download:
                self.fend_model.download()
    
    def assign_task(self):
        """异步分配和执行任务"""
        if not self.task_stack:
            return
        
        # 分类任务
        item = self.task_stack.pop()
        if item['epoch'] >= self.config['max_epoch']:
            self.judge_list.append(item)
            logger_sim.debug(f"item {item['id']} assigned to judge")
        elif item['stage'] == 0:
            self.comment_list.append(item)
            logger_sim.debug(f"item {item['id']} assigned to comment")
        elif item['stage'] == 1:
            if self.config['to_summary']:
                self.summary_list.append(item)
                logger_sim.debug(f"item {item['id']} assigned to summary")
            else:
                self.update_list.append(item)
                logger_sim.debug(f"item {item['id']} assigned to update")
        elif item['stage'] == 2:
            self.update_list.append(item)
            logger_sim.debug(f"item {item['id']} assigned to update")

    async def execute_batch_task(self):
        """批量执行各类任务"""
        # 执行评论任务
        if len(self.comment_list) >= self.config['comment_batch_size'] or (self.comment_list and not self.task_stack):
            logger_sim.info(f"TO comment - {len(self.comment_list)} items")
            await self.comment()
            self.task_stack.extend(self.comment_list)
            self.comment_list = []
            self.need_download = True
            logger_sim.info(f"DONE comment")
        
        # 执行更新任务
        if len(self.update_list) >= self.config['judge_batch_size'] or (self.update_list and not self.task_stack):
            logger_sim.info(f"TO update")
            await self.update()
            self.task_stack.extend(self.update_list)
            self.update_list = []
            self.need_download = True
            logger_sim.info(f"DONE update")
        
        # 执行判断任务
        if len(self.judge_list) >= self.config['judge_batch_size'] or (self.judge_list and not self.task_stack):
            logger_sim.info(f"TO judge - {len(self.judge_list)} items")
            await self.judge()
            for item in self.judge_list:
                item['sim_finish'] = True
            self.judge_list = []
            self.need_download = True
            logger_sim.info(f"DONE judge")
        
        # 执行总结任务
        if len(self.summary_list) >= self.config['summary_batch_size'] or (self.summary_list and not self.task_stack):
            logger_sim.info(f"TO summary - {len(self.summary_list)} items")
            await self.summary()
            self.task_stack.extend(self.summary_list)
            self.summary_list = []
            self.need_download = True
            logger_sim.info(f"DONE summary")

    async def comment(self):
        """异步执行评论任务"""
        tasks = []
        for i, item in enumerate(self.comment_list):
            if i < len(self.fend_model.sim_units):
                unit = self.fend_model.sim_units[i]
                unit.fetch_item(item)
                if self.upload_unit(unit):
                    tasks.append(unit.schedule.comment(
                        unit.comment_agent_activate(self.config['max_comment_agent'])
                    ))
        
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    logger_sim.error(f"Comment task failed: {result}")

    async def summary(self):
        """异步执行总结任务"""
        tasks = []
        for i, item in enumerate(self.summary_list):
            if i < len(self.fend_model.sim_units):
                unit = self.fend_model.sim_units[i]
                unit.fetch_item(item)
                if self.upload_unit(unit):
                    tasks.append(unit.schedule.summary())
        
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    logger_sim.error(f"Summary task failed: {result}")

    async def judge(self):
        """异步执行判断任务"""
        if not self.config['judge_each_epoch']:
            tasks = []
            for i, item in enumerate(self.judge_list):
                if i < len(self.fend_model.sim_units):
                    unit = self.fend_model.sim_units[i]
                    unit.fetch_item(item)
                    if self.upload_unit(unit):
                        tasks.append(unit.schedule.judge())
            
            if tasks:
                results = await asyncio.gather(*tasks, return_exceptions=True)
                for result in results:
                    if isinstance(result, Exception):
                        logger_sim.error(f"Judge task failed: {result}")

    async def update(self):
        """异步执行更新任务"""
        tasks = []
        for i, item in enumerate(self.update_list):
            if i < len(self.fend_model.sim_units):
                unit = self.fend_model.sim_units[i]
                unit.fetch_item(item)
                if self.upload_unit(unit):
                    tasks.append(unit.schedule.update())
        
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    logger_sim.error(f"Update task failed: {result}")

if __name__ == '__main__':
    
    agent_number = 17
    logger_sim.info('####################' * 5)
    api_key = 'sk-5PUl7sDNgBKzUUj41PfsuT0TtCPP4FrIbiYSnN7EYSHxfGxd'
    # client = openai.OpenAI(api_key=api_key, base_url='https://yunwu.ai/v1')
    
    async_client = openai.AsyncOpenAI(api_key=api_key, base_url='https://yunwu.ai/v1')
    config = {
        # 'result_path': f'result/testing_{agent_number}/result.json', 
        'result_path': f'result/testing_{agent_number}/result.json', 
        # 'client': client, 
        'async_client': async_client, 
        'profile_path': f'profiles/profiles_{agent_number}.csv', 
        'comment_path_template': f'result/testing_{agent_number}/comments/' + 'item_{item_id}.json', 
        'mf_text_path_template': f'result/testing_{agent_number}/mf_text/' + 'item_{item_id}.json', 
        'mf_math_path_template': f'result/testing_{agent_number}/mf_math/' + 'item_{item_id}.npy', 
        'comment_model': 'gemini-2.5-flash-all', 
        'summary_model': 'gemini-2.5-flash-all', 
        'judge_model': 'gemini-2.5-flash-all', 
        'comment_batch_size': 5, 
        'summary_batch_size': 100, 
        'judge_batch_size': 100, 
        'base_wait_time': 0.04, 
        'activate_type': 'first', 
        'max_comment_agent': 500, 
        'max_tokens': 1024, 
        'temperature': 1.0, 
        'max_epoch': 1, 
        # 'max_workers': 16, 
        # 'default_pred': None, 
        'seed': 42, 
        'to_summary': False, 
        'judge_each_epoch': True
    }
    os.makedirs(os.path.dirname(config['result_path']), exist_ok=True)
    os.makedirs(os.path.dirname(config['comment_path_template']), exist_ok=True)
    os.makedirs(os.path.dirname(config['mf_text_path_template']), exist_ok=True)
    # os.makedirs(os.path.dirname(config['mf_math_path_template']), exist_ok=True)
    random.seed(config['seed'])
    
    import tracemalloc
    tracemalloc.start()

    model = SimFEND(config)
    asyncio.run(model.task_scheduler.run())

    # 可选：打印内存统计
    snapshot = tracemalloc.take_snapshot()
    top_stats = snapshot.statistics('lineno')
    print("[内存使用前10]")
    for stat in top_stats[:10]:
        print(stat)