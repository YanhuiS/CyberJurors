import json
import asyncio
import os
import openai
import sys
import random
_file = os.path.abspath(__file__)
for _ in range(2):
    _file = os.path.dirname(_file)
if _file not in sys.path:
    sys.path.insert(0, _file)
from utils.sim_unit import SimUnit
from utils.normal_utils import safe_dump, get_temp_filename, MaxAttempt
from utils.logger import logger_sim
from utils import settings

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
    def __init__(self, fend_model: SimFEND):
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
        self.task_stack = [item for item in self.fend_model.result_data if item['case_id'] in item_ids]
        # for item in self.task_stack:
        #     self.item_preprocess(item)
        while self.task_stack:
            self.need_download = False
            self.assign_task()
            await self.execute_batch_task()
            if self.need_download:
                self.fend_model.download()
    
    def item_preprocess(self, item):
        # 主要用于测试，即写即用
        item['epoch'] = 0
        item['stage'] = 0
        item['sim_finish'] = False
    
    def assign_task(self):
        """异步分配和执行任务"""
        if not self.task_stack:
            logger_sim.warning(f'no task to assign')
            return
        
        # 分类任务
        item = self.task_stack.pop()
        item_epoch = item['epoch']
        item_stage = item['stage']
        if item_epoch >= self.config['max_epoch']:
            logger_sim.warning(f"item {item['case_id']} epoch >= max_epoch")
            self.fend_model.sim_units[0].fetch_item(item)
            self.fend_model.sim_units[0].reset_item()
            self.task_stack.append(item)
            return
        
        if item_stage == 0:
            self.comment_list.append(item)
            logger_sim.debug(f"item {item['case_id']} assigned to comment")
        elif item_stage == 1:
            if self.config['to_summary']:
                self.summary_list.append(item)
                logger_sim.debug(f"item {item['case_id']} assigned to summary")
            else:
                item['stage'] = 2
                self.task_stack.append(item)
                logger_sim.debug(f"item {item['case_id']} skip summary")
        elif item_stage == 2:
            if self.config['to_judge'] and (self.config['judge_each_epoch'] or item_epoch == self.config['max_epoch'] - 1):
                self.judge_list.append(item)
                logger_sim.debug(f"item {item['case_id']} assigned to judge")
            else:
                item['stage'] = 3
                self.task_stack.append(item)
                logger_sim.debug(f"item {item['case_id']} skip judge")
        elif item_stage == 3:
            self.update_list.append(item)
            logger_sim.debug(f"item {item['case_id']} assigned to update")

    async def execute_batch_task(self):
        """批量执行各类任务"""
        # 执行评论任务
        if len(self.comment_list) >= self.config['comment_batch_size'] or (self.comment_list and not self.task_stack):
            logger_sim.info(f"TO comment - {len(self.comment_list)} items")
            await self.comment()
            for item in self.comment_list:
                item['stage'] = 1
            self.task_stack.extend(self.comment_list)
            self.comment_list = []
            self.need_download = True
            logger_sim.info(f"DONE comment")

        # 执行总结任务
        if len(self.summary_list) >= self.config['summary_batch_size'] or (self.summary_list and not self.task_stack):
            logger_sim.info(f"TO summary - {len(self.summary_list)} items")
            await self.summary()
            for item in self.summary_list:
                item['stage'] = 2
            self.task_stack.extend(self.summary_list)
            self.summary_list = []
            self.need_download = True
            logger_sim.info(f"DONE summary")

        # 执行判断任务
        if len(self.judge_list) >= self.config['judge_batch_size'] or (self.judge_list and not self.task_stack):
            logger_sim.info(f"TO judge - {len(self.judge_list)} items")
            await self.judge()
            for item in self.judge_list:
                item['stage'] = 3
            self.task_stack.extend(self.judge_list)
            self.judge_list = []
            self.need_download = True
            logger_sim.info(f"DONE judge")
            
        # 执行更新任务
        if len(self.update_list) >= self.config['judge_batch_size'] or (self.update_list and not self.task_stack):
            logger_sim.info(f"TO update - {len(self.update_list)} items")
            await self.update()
            for item in self.update_list:
                item['stage'] = 0
                item['epoch'] += 1
                if item['epoch'] >= self.config['max_epoch']:
                    item['sim_finish'] = True
                    self.update_list.remove(item)
            self.task_stack.extend(self.update_list)
            self.update_list = []
            self.need_download = True
            logger_sim.info(f"DONE update")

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
            skip_list = []
            for idx, result in enumerate(results):
                if isinstance(result, MaxAttempt):
                    skip_list.append(idx)
                if isinstance(result, Exception):
                    logger_sim.error(f"Comment task failed: {result}")
            skip_list.reverse()
            for idx in skip_list:
                logger_sim.warning(f"item {self.comment_list[idx]['case_id']} skip")
                del self.comment_list[idx]           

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
    logger_sim.info('####################'*5)
    api_key = settings.OPENAI_API_KEY
    client = openai.OpenAI(api_key=api_key, base_url='https://yunwu.ai/v1')
    async_client = openai.AsyncOpenAI(api_key=api_key, base_url='https://yunwu.ai/v1')
    config = {
        'result_path': 'result/testing_17/result.json', 
        # 'client': client, 
        'async_client': async_client, 
        'profile_path': 'profiles/profiles_17.csv', 
        'comment_path_template': 'result/testing_17/comments/item_{item_id}.json', 
        'mf_text_path_template': 'result/testing_17/mf_text/item_{item_id}.json', 
        'mf_math_path_template': 'result/testing_17/mf_math/item_{item_id}.npy', 
        'comment_model': 'gemini-2.0-flash', 
        'summary_model': 'gemini-2.0-flash', 
        'judge_model': 'gemini-2.0-flash', 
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