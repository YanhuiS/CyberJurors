import time
import re
import json
import sys
import os
import asyncio
import random
_file = os.path.abspath(__file__)
for _ in range(2):
    _file = os.path.dirname(_file)
if _file not in sys.path:
    sys.path.insert(0, _file)
from utils import prompt
from utils.logger import logger_sim
from utils.normal_utils import build_image_url

class CommentAgent():
    def __init__(self, model, profile):
        super().__init__()
        self.model = model
        self.profile = profile
        self.config = model.config
        self.client = model.async_client  # 使用异步客户端
        self.agent_id = int(profile['id'])
        self.model_name = self._get_model_name()
        default_answer = getattr(prompt, 'COMMENT_DEFAULT_ANSWER')
        self.default_result = {"agent_id": self.agent_id, **default_answer}

    async def comment(self):
        content = self.build_prompt()
        default_result = self.default_result
        
        for attempt in range(self.config.get('attempt_times', 3)):
            try:
                time.sleep(self.config['base_wait_time'] * (attempt+1))
                resp = await self.client.chat.completions.create(
                    model=self.config['comment_model'],
                    messages=[{"role": "user", "content": content}],
                    max_tokens=self.config['max_tokens'],
                    temperature=self.config['temperature'],
                    timeout=60.0
                )
                
                choice = resp.choices[0]
                answer = choice.message.content.strip()
                
                if not answer:
                    logger_sim.error(f"agent {self.agent_id} fail to comment item {self.model.item['id']}, finish reason: {choice.finish_reason}. attempt: {attempt + 1}")
                    continue
                    
                result = self.answer2standard_result(answer)
                if result == self.default_result:
                    logger_sim.warning(f"agent {self.agent_id} comment on item {self.model.item['id']} fail to standard, original answer: {answer}. attempt: {attempt + 1}")
                    continue
                    
                return result
                
            except Exception as e:
                logger_sim.warning(f"agent {self.agent_id} fail to comment item {self.model.item['id']}, reason: {type(e).__name__} -> {e}. attempt: {attempt + 1}")
                await asyncio.sleep(2 ** attempt)
                
        logger_sim.warning(f"agent {self.agent_id} fail to comment item {self.model.item['id']}, return default_result")
        return default_result
    
    def build_prompt(self):
        self_comment = ''
        prompt_following_comments = ''
        for comment in self.model.current_comment_result:
            if comment['agent_id'] == self.agent_id:
                self_comment = comment
            if comment['agent_id'] in self.model.following_network.get(str(self.agent_id), []):
                prompt_following_comments += getattr(prompt, 'comment_prompt_following_comment_template').substitute(comment)
        content_dict = {'profile': self.profile['role_description'], 
                        'content': self.model.content_text_prompt, ## 来自 SimUnit.fetch_item()
                        'mf_text': getattr(self.model, 'mf_text', [''])[-1] if self.model.item['epoch'] > 0 and self.config['to_summary'] else '', 
                        'self_comment': self_comment, 
                        'following_comments': prompt_following_comments}
        if self.model.item['epoch'] == 0:
            prompt_text = getattr(prompt, 'comment_prompt_task_content_only_template').substitute(content_dict)
        else:
            prompt_text = getattr(prompt, 'comment_prompt_task_content_mf_template').substitute(content_dict)
        
        content_text = [{'type': 'text', 'text': prompt_text}]
        content = content_text + self.model.content_images ## 来自 SimUnit.fetch_item()
        if self.agent_id == 0:
            logger_sim.debug(f"item {self.model.item['id']} epoch {self.model.item['epoch']} comment agent 0 prompt: {prompt_text}")
        return content
    
    def answer2standard_result(self, answer):
        if not answer:
            return self.default_result
        if not isinstance(answer, str):
            return self.default_result
        answer_match = re.search(r'\{.*\}', answer, flags=re.S)
        if not answer_match:
            return self.default_result
        try:
            raw = answer_match.group()
            raw = re.sub(r'[\r\n\t]+', ' ', raw)
            answer_dict = json.loads(raw)
            standard_result = {"agent_id": self.agent_id, **answer_dict}
            return standard_result
        except Exception as e:
            logger_sim.warning(f"agent {self.agent_id} fail to parse answer to json, reason: {type(e).__name__} -> {e}")
            return self.default_result

    def _get_model_name(self):
        comment_model = self.config.get('comment_model', None)
        if isinstance(comment_model, str):
            return comment_model
        if isinstance(comment_model, list):
            return comment_model[self.agent_id]
        if isinstance(comment_model, dict):
            return comment_model[str(self.agent_id)]
        raise Exception("invalid config['comment_model']")

class SummaryAgent():
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.config = model.config
        self.client = model.async_client

    async def summary(self):
        item_epoch = self.model.item['epoch']
        self.old_report = getattr(self.model, 'mf_text', [''])[-1] if self.model.item['epoch'] > 0 and self.config['to_summary'] else ''
        default_result = self.old_report
        content = self.build_prompt()
        
        for attempt in range(self.config.get('attempt_times', 3)):
            try:
                time.sleep(self.config['base_wait_time'] * (attempt+1))
                resp = await self.client.chat.completions.create(
                    model=self.config['summary_model'],
                    messages=[{"role": "user", "content": content}],
                    max_tokens=self.config['max_tokens'],
                    temperature=self.config['temperature'],
                    timeout=60.0
                )
                
                choice = resp.choices[0]
                answer = choice.message.content.strip()
                
                if not answer:
                    logger_sim.error(f"summary agent fail to answer item {self.model.item['id']}, finish reason: {choice.finish_reason}. attempt: {attempt + 1}")
                    continue
                    
                result = self.answer2standard_result(answer)
                if result == default_result:
                    logger_sim.warning(f"item {self.model.item['id']} epoch {item_epoch} summary is default: {answer}. attempt: {attempt + 1}")
                    continue
                    
                return result
                
            except Exception as e:
                logger_sim.warning(f"summary agent fail to answer, reason: {type(e).__name__} -> {e}. attempt: {attempt + 1}")
                await asyncio.sleep(2 ** attempt)
                
        logger_sim.warning(f"summary agent fail to answer, return default_result")
        return default_result
    
    def build_prompt(self):
        prompt_comment = ''
        for comment in self.model.current_comment_result:
            prompt_comment += getattr(prompt, 'summary_prompt_comment_template').substitute(comment)
        content_dict = {'content': self.model.content_text_prompt, 
                        'comment': prompt_comment, 
                        'mf_text': getattr(self.model, 'mf_text', [''])[-1] if self.model.item['epoch'] > 0 and self.config['to_summary'] else ''}
        prompt_text = getattr(prompt, 'summary_prompt_template').substitute(content_dict)
        content_text = [{'type': 'text', 'text': prompt_text}]
        content = content_text + self.model.content_images
        logger_sim.debug(f"item {self.model.item['id']} epoch {self.model.item['epoch']} summary prompt: {prompt_text}")
        return content
    
    def answer2standard_result(self, answer):
        return answer

class JudgeAgent():
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.config = model.config
        self.client = model.async_client  # 改为异步客户端

    async def judge(self):
        if self.config['judge_each_epoch']:
            default_result_str = getattr(prompt, 'JUDGE_DEFAULT_RESULT_EPOCH')
            self.default_result = json.loads(default_result_str.format(epoch=self.model.item['epoch']))
        else:
            self.default_result = getattr(prompt, 'JUDGE_DEFAULT_RESULT')

        content = self.build_prompt()
        
        for attempt in range(self.config.get('attempt_times', 3)):
            try:
                time.sleep(self.config['base_wait_time'] * (attempt+1))
                resp = await self.client.chat.completions.create(
                    model=self.config['judge_model'],
                    messages=[{"role": "user", "content": content}],
                    max_tokens=self.config['max_tokens'],
                    temperature=self.config['temperature'],
                    timeout=60.0
                )
                choice = resp.choices[0]
                answer = choice.message.content.strip()
                
                if not answer:
                    logger_sim.error(f"judge agent fail to answer item {self.model.item['id']}, finish reason: {choice.finish_reason}. attempt: {attempt + 1}")
                    continue
                    
                result = self.answer2standard_result(answer)
                if result == self.default_result:
                    logger_sim.warning(f"item {self.model.item['id']} judge is default: {answer}. attempt: {attempt + 1}")
                    continue
                    
                return result
            
            except Exception as e:
                logger_sim.warning(f"judge agent fail to answer, reason: {type(e).__name__} -> {e}. attempt: {attempt + 1}")
                await asyncio.sleep(2 ** attempt)
                
        logger_sim.warning(f"judge agent fail to answer, return default_result")
        return self.default_result
    
    def build_prompt(self):
        prompt_comment = ''
        for comment in self.model.current_comment_result:
            prompt_comment += getattr(prompt, 'judge_prompt_comment_template').substitute(comment)
        content_dict = {'content': self.model.content_text_prompt, 
                        'comment': prompt_comment, 
                        'mf_text': getattr(self.model, 'mf_text', [''])[-1] if self.config['to_summary'] else ''}
        if self.config['to_summary']:
            prompt_text = getattr(prompt, 'judge_prompt_task_mf_template').substitute(content_dict)
        else:
            prompt_text = getattr(prompt, 'judge_prompt_task_template').substitute(content_dict)
        content_text = [{'type': 'text', 'text': prompt_text}]
        content = content_text + self.model.content_images
        logger_sim.debug(f"item {self.model.item['id']} epoch {self.model.item['epoch']} judge prompt: {prompt_text}")
        return content
    
    def answer2standard_result(self, answer):
        if not answer:
            return self.default_result
        if not isinstance(answer, str):
            return self.default_result
        answer_match = re.search(r'\{.*\}', answer, flags=re.S)
        if not answer_match:
            return self.default_result
        try:
            raw = answer_match.group()
            raw = re.sub(r'[\r\n\t]+', ' ', raw)
            answer_dict = json.loads(raw)
            standard_result = {}
            epoch = self.model.item['epoch']
            for k, v in answer_dict.items():
                if self.config['judge_each_epoch']:
                    k += f'_{epoch}'
                standard_result[k] = v
            return standard_result
        except Exception as e:
            logger_sim.warning(f"judge agent fail to parse answer to json, reason: {type(e).__name__} -> {e}")
            return self.default_result