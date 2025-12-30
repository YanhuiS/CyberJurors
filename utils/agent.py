import time
import re
import json
import sys
import os
import asyncio
from typing import Dict, List
_file = os.path.abspath(__file__)
for _ in range(2):
    _file = os.path.dirname(_file)
if _file not in sys.path:
    sys.path.insert(0, _file)
from utils import prompt
from utils.logger import logger_sim, logger_cot
from utils.normal_utils import parse_json_response, crop_image, crop_video_frame, MaxAttempt
from utils.multimodal_models import AsyncModel
from Social_Consensus import retrieve_consensus_for_case

class CommentAgent():
    def __init__(self, sim_unit, profile):
        super().__init__()
        self.sim_unit = sim_unit
        self.profile = profile
        self.config = sim_unit.config
        self.client = sim_unit.async_client  # 使用异步客户端
        self.agent_id = int(profile['id'])
        self.model_name = self._get_model_name()
        self.model = AsyncModel(self.model_name, self.client, **self.config)
        default_answer = getattr(prompt, 'COMMENT_DEFAULT_ANSWER')
        self.default_result = {"agent_id": self.agent_id, **default_answer}
        # 思维链配置
        cot_config = self.config.get('chain_of_thought', {})
        self.max_iterations_buyer = cot_config.get('max_iterations_buyer', 5)
        self.max_iterations_seller = cot_config.get('max_iterations_seller', 5)
        self.output_format = cot_config.get('output_format', 'json')

    async def comment(self):
        try:
            result = await self.decide(self.sim_unit.item)
            return result
        except Exception:
            raise
    
    async def step1_understand_case(self, case_data: Dict) -> Dict:
        """
        步骤1: 理解案件文本
        
        Args:
            case_data: 案件数据
            
        Returns:
            案件理解结果（JSON格式）
        """
        # 构建买卖双方的详细描述
        buyer_desc = "\n".join(case_data.get('buyer_descriptions', [])) if case_data.get('buyer_descriptions') else "无"
        seller_desc = "\n".join(case_data.get('seller_descriptions', [])) if case_data.get('seller_descriptions') else "无"
        
        # 获取商品信息
        product_info = case_data.get('product_info', {})
        product_info_text = product_info.get('text', '无') if product_info else '无'
        
        prompt = f"""根据案件文本，理解买卖双方的诉求和纠纷原因。

案件信息：
- 案件编号：{case_data.get('case_id', 'N/A')}
- 商品：{case_data.get('product', 'N/A')}
- 争议点：{case_data.get('dispute', 'N/A')}
- 买家主张：{case_data.get('buyer_claim', 'N/A')}
- 卖家主张：{case_data.get('seller_claim', 'N/A')}

商品信息（卖家发布的商品描述）：
{product_info_text}

买家详细描述：
{buyer_desc}

卖家详细描述：
{seller_desc}

                    请分析：
                    1. 买家的核心诉求是什么？
                    2. 卖家的核心诉求是什么？
                    3. 双方争议的焦点是什么？

                    请以JSON格式输出：
                    {{
                    "buyer_core_claim": "买家核心诉求",
                    "seller_core_claim": "卖家核心诉求",
                    "dispute_focus": "争议焦点",
                    }}
                """
        
        content = self.model.build_content(prompt)

        for attempt in range(self.config.get('attempt_times', 3)):
            try:
                time.sleep(self.config['base_wait_time'] * (attempt+1))
                answer = await self.model.generate(content)   
                answer_json = parse_json_response(answer)
                return answer_json
            
            except Exception as e:
                logger_cot.warning(f'item {self.sim_unit.item["case_id"]} fail by agent {self.agent_id} in step1: {e}. attempt: {attempt + 1}')

        raise MaxAttempt
    
    async def step2_buyer_perspective(self, step1_output: Dict, buyer_evidence: List[Dict], case_data: Dict) -> List[Dict]:
        """
        步骤2: 买方视角迭代分析（两阶段）
        阶段1: 根据证据文本选择要查看的证据
        阶段2: 分析选中证据的视觉内容，找出对买方有利的部分
        
        Args:
            step1_output: 步骤1的输出
            buyer_evidence: 买家证据列表
            case_data: 案件数据（包含商品信息等）
            
        Returns:
            所有轮次的分析结果列表
        """
        analyzed_evidence = []
        available_evidence_ids = [f"买家证据{i+1}" for i in range(len(buyer_evidence))]
        
        if self.agent_id == 0:
            logger_cot.debug(f"[步骤2] 买家视角分析 (最多{self.max_iterations_buyer}轮)")
        
        for iteration in range(self.max_iterations_buyer):
            # 阶段1: 根据证据文本选择要查看的证据
            selection_prompt = self._build_evidence_selection_prompt(
                step1_output,
                buyer_evidence,
                analyzed_evidence,
                available_evidence_ids,
                "买家"
            )
            
            # 如果没有可用的视觉证据，终止
            if selection_prompt is None:
                if self.agent_id == 0:
                    logger_cot.debug(f"      ✗ 没有可用的视觉证据，终止")
                break
            
            content = self.model.build_content(selection_prompt)
            for attempt in range(self.config.get('attempt_times', 3)):
                try:
                    time.sleep(self.config['base_wait_time'] * (attempt+1))
                    selection_response = await self.model.generate(content)
                    selection_result = parse_json_response(selection_response)
                    break
                except Exception as e:
                    logger_cot.warning(f'item {self.sim_unit.item["case_id"]} fail by agent {self.agent_id} in step2 selection: {e}. attempt: {attempt + 1}')
                    if attempt + 1 >= self.config.get('attempt_times', 3):
                        raise MaxAttempt
            
            selected_id = selection_result.get('selected_evidence_id')
            if not selected_id or selected_id not in available_evidence_ids:
                if self.agent_id == 0:
                    logger_cot.debug(f"      ✗ 没有选择有效证据，终止")
                break
            
            # 获取选中的证据
            evidence_idx = int(selected_id.replace('买家证据', '')) - 1
            selected_evidence = buyer_evidence[evidence_idx]
            
            if self.agent_id == 0:
                logger_cot.debug(f"      → 选择了: {selected_id}")
            
            # 阶段2: 分析选中证据的视觉内容
            images = selected_evidence.get('image_paths', [])
            videos = selected_evidence.get('video_paths', [])
            
            if self.agent_id == 0:
                logger_cot.debug(f"      阶段2: 分析视觉证据（{len(images)}张图片, {len(videos)}个视频）...")
            




            # 收集前面所有轮次的裁剪区域 base64（按时间顺序）并传入下一次分析
            prev_crops = []
            for past in analyzed_evidence:
                for r in past.get('cropped_regions', []):
                    if isinstance(r, dict) and r.get('base64'):
                        prev_crops.append(r.get('base64'))

            prev_product_desc = ''
            try:
                prev_product_desc = case_data.get('product_info', {}).get('text', '')
            except Exception:
                prev_product_desc = ''

            analysis_prompt = self._build_visual_analysis_prompt(
                step1_output,
                selected_evidence,
                selected_id,
                "买家",
                case_data,
                previous_crops=prev_crops,
                previous_product_desc=prev_product_desc
            )
            
            # 传入图片和视频进行视觉分析
            content = self.model.build_content(analysis_prompt, images=images, videos=videos)
            for attempt in range(self.config.get('attempt_times', 3)):
                try:
                    time.sleep(self.config['base_wait_time'] * (attempt+1))
                    analysis_response = await self.model.generate(content)
                    analysis_result = parse_json_response(analysis_response)
                    break

                except Exception as e:
                    logger_cot.warning(f'item {self.sim_unit.item["case_id"]} fail by agent {self.agent_id} in step2: {e}. attempt: {attempt + 1}')
                    if attempt + 1 >= self.config.get('attempt_times', 3):
                        raise MaxAttempt
            
            
            # 裁剪关键区域
            cropped_regions = []
            visual_findings = analysis_result.get('visual_findings', [])
            
            for finding in visual_findings:
                media_type = finding.get('media_type', 'image')
                media_index = finding.get('media_index', 0)
                bbox = finding.get('bounding_box', [])
                
                if not bbox or len(bbox) != 4:
                    continue
                
                if media_type == 'image' and media_index < len(images):
                    cropped_base64 = crop_image(images[media_index], bbox)
                    if cropped_base64:
                        cropped_regions.append({
                            'type': 'image',
                            'base64': cropped_base64,
                            'description': finding.get('description', ''),
                            'importance': finding.get('importance', '未知')
                        })
                        if self.agent_id == 0:
                            logger_cot.debug(f"         ✓ 裁剪图片{media_index+1}区域{bbox}")
                
                elif media_type == 'video' and media_index < len(videos):
                    timestamp = finding.get('timestamp', '0')
                    cropped_base64 = crop_video_frame(videos[media_index], timestamp, bbox)
                    if cropped_base64:
                        cropped_regions.append({
                            'type': 'video_frame',
                            'base64': cropped_base64,
                            'timestamp': timestamp,
                            'description': finding.get('description', ''),
                            'importance': finding.get('importance', '未知')
                        })
                        if self.agent_id == 0:
                            logger_cot.debug(f"         ✓ 裁剪视频{media_index+1}@{timestamp}区域{bbox}")
            
            
            # 合并结果（包含原始证据数据和裁剪后的区域）
            result = {
                'iteration': iteration + 1,
                'selected_evidence_id': selected_id,
                'selection_reason': selection_result.get('reason', ''),
                'evidence_data': selected_evidence,  # 保存原始证据数据
                'cropped_regions': cropped_regions,  # 保存裁剪后的区域
                **analysis_result
            }
            
            analyzed_evidence.append(result)
            available_evidence_ids.remove(selected_id)
            
            # 检查终止条件
            if result.get('is_sufficient', False):
                if self.agent_id == 0:
                    logger_cot.debug(f"    ✓ 证据已充分，提前终止")
                break
            
            if not available_evidence_ids:
                if self.agent_id == 0:
                    logger_cot.debug(f"    ✓ 所有证据已分析完")
                break
        
        return analyzed_evidence
    
    async def step3_seller_perspective(self, step1_output: Dict, seller_evidence: List[Dict], case_data: Dict) -> List[Dict]:
        """
        步骤3: 卖方视角迭代分析（两阶段）
        阶段1: 根据证据文本选择要查看的证据
        阶段2: 分析选中证据的视觉内容，找出对卖方有利的部分
        
        Args:
            step1_output: 步骤1的输出
            seller_evidence: 卖家证据列表
            case_data: 案件数据（包含商品信息等）
            
        Returns:
            所有轮次的分析结果列表
        """
        analyzed_evidence = []
        available_evidence_ids = [f"卖家证据{i+1}" for i in range(len(seller_evidence))]
        
        if self.agent_id == 0:
            logger_cot.debug(f"[步骤3] 卖方视角分析 (最多{self.max_iterations_seller}轮)")
        
        for iteration in range(self.max_iterations_seller):
            
            # 阶段1: 根据证据文本选择要查看的证据
            selection_prompt = self._build_evidence_selection_prompt(
                step1_output,
                seller_evidence,
                analyzed_evidence,
                available_evidence_ids,
                "卖家"
            )
            
            # 如果没有可用的视觉证据，终止
            if selection_prompt is None:
                if self.agent_id == 0:
                    logger_cot.debug(f"      ✗ 没有可用的视觉证据，终止")
                break
            
            content = self.model.build_content(selection_prompt)
            for attempt in range(self.config.get('attempt_times', 3)):
                try:
                    time.sleep(self.config['base_wait_time'] * (attempt+1))
                    selection_response = await self.model.generate(content)
                    selection_result = parse_json_response(selection_response)
                    break
                except Exception as e:
                    logger_cot.warning(f'item {self.sim_unit.item["case_id"]} fail by agent {self.agent_id} in step2 selection: {e}. attempt: {attempt + 1}')
                    if attempt + 1 >= self.config.get('attempt_times', 3):
                        raise MaxAttempt
            
            selected_id = selection_result.get('selected_evidence_id')
            if not selected_id or selected_id not in available_evidence_ids:
                break
            
            # 获取选中的证据
            evidence_idx = int(selected_id.replace('卖家证据', '')) - 1
            selected_evidence = seller_evidence[evidence_idx]
            
            # 阶段2: 分析选中证据的视觉内容
            images = selected_evidence.get('image_paths', [])
            videos = selected_evidence.get('video_paths', [])
            
            # 收集前面所有轮次的裁剪区域 base64（按时间顺序）并传入下一次分析
            prev_crops = []
            for past in analyzed_evidence:
                for r in past.get('cropped_regions', []):
                    if isinstance(r, dict) and r.get('base64'):
                        prev_crops.append(r.get('base64'))

            prev_product_desc = ''
            try:
                prev_product_desc = case_data.get('product_info', {}).get('text', '')
            except Exception:
                prev_product_desc = ''

            analysis_prompt = self._build_visual_analysis_prompt(
                step1_output,
                selected_evidence,
                selected_id,
                "卖家",
                case_data,
                previous_crops=prev_crops,
                previous_product_desc=prev_product_desc
            )
            
            # 传入图片和视频进行视觉分析
            content = self.model.build_content(analysis_prompt, images=images, videos=videos)
            for attempt in range(self.config.get('attempt_times', 3)):
                try:
                    time.sleep(self.config['base_wait_time'] * (attempt+1))
                    analysis_response = await self.model.generate(content)
                    analysis_result = parse_json_response(analysis_response)
                    break
                except Exception as e:
                    logger_cot.warning(f'item {self.sim_unit.item["case_id"]} fail by agent {self.agent_id} in step2 selection: {e}. attempt: {attempt + 1}')
                    if attempt + 1 >= self.config.get('attempt_times', 3):
                        raise MaxAttempt
            
            # 裁剪关键区域
            cropped_regions = []
            visual_findings = analysis_result.get('visual_findings', [])
            
            for finding in visual_findings:
                media_type = finding.get('media_type', 'image')
                media_index = finding.get('media_index', 0)
                bbox = finding.get('bounding_box', [])
                
                if not bbox or len(bbox) != 4:
                    continue
                
                if media_type == 'image' and media_index < len(images):
                    cropped_base64 = crop_image(images[media_index], bbox)
                    if cropped_base64:
                        cropped_regions.append({
                            'type': 'image',
                            'base64': cropped_base64,
                            'description': finding.get('description', ''),
                            'importance': finding.get('importance', '未知')
                        })
                
                elif media_type == 'video' and media_index < len(videos):
                    timestamp = finding.get('timestamp', '0')
                    cropped_base64 = crop_video_frame(videos[media_index], timestamp, bbox)
                    if cropped_base64:
                        cropped_regions.append({
                            'type': 'video_frame',
                            'base64': cropped_base64,
                            'timestamp': timestamp,
                            'description': finding.get('description', ''),
                            'importance': finding.get('importance', '未知')
                        })
            
            # 合并结果（包含原始证据数据和裁剪后的区域）
            result = {
                'iteration': iteration + 1,
                'selected_evidence_id': selected_id,
                'selection_reason': selection_result.get('reason', ''),
                'evidence_data': selected_evidence,  # 保存原始证据数据
                'cropped_regions': cropped_regions,  # 保存裁剪后的区域
                **analysis_result
            }
            
            analyzed_evidence.append(result)
            available_evidence_ids.remove(selected_id)
            
            # 检查终止条件
            if result.get('is_sufficient', False):
                break
            
            if not available_evidence_ids:
                break
        
        return analyzed_evidence
    
    async def step4_deep_analysis(self, step1_output: Dict, step2_output: List[Dict], step3_output: List[Dict]) -> Dict:
        """
        步骤4: 基于双方证据的深度分析
        
        Args:
            step1_output: 步骤1的输出
            step2_output: 步骤2的输出（包含被剪裁的买家证据）
            step3_output: 步骤3的输出（包含被剪裁的卖家证据）
            
        Returns:
            深度分析结果（JSON格式）
        """
        if self.agent_id == 0:
            logger_cot.debug(f"[步骤4] 深度分析")
        
        # 收集所有裁剪后的图片（base64格式）
        cropped_images_base64 = []
        buyer_cropped_info = []
        seller_cropped_info = []
        
        # 从买家证据中收集裁剪后的图片
        for analysis in step2_output:
            evidence_id = analysis.get('selected_evidence_id', '未知')
            evidence_summary = analysis.get('evidence_summary', '')
            cropped_regions = analysis.get('cropped_regions', [])
            
            info = {
                'evidence_id': evidence_id,
                'summary': evidence_summary,
                'regions_count': len(cropped_regions),
                'regions': []
            }
            
            for region in cropped_regions:
                # 收集裁剪后的图片
                cropped_images_base64.append(region['base64'])
                
                # 记录区域信息（不包含base64，避免JSON过大）
                info['regions'].append({
                    'type': region['type'],
                    'description': region['description'],
                    'importance': region['importance'],
                    'image_index': len(cropped_images_base64) - 1  # 在cropped_images_base64中的索引
                })
            
            buyer_cropped_info.append(info)
        
        # 从卖家证据中收集裁剪后的图片
        for analysis in step3_output:
            evidence_id = analysis.get('selected_evidence_id', '未知')
            evidence_summary = analysis.get('evidence_summary', '')
            cropped_regions = analysis.get('cropped_regions', [])
            
            info = {
                'evidence_id': evidence_id,
                'summary': evidence_summary,
                'regions_count': len(cropped_regions),
                'regions': []
            }
            
            for region in cropped_regions:
                # 收集裁剪后的图片
                cropped_images_base64.append(region['base64'])
                
                # 记录区域信息
                info['regions'].append({
                    'type': region['type'],
                    'description': region['description'],
                    'importance': region['importance'],
                    'image_index': len(cropped_images_base64) - 1
                })
            
            seller_cropped_info.append(info)
        
        total_buyer_regions = sum(info['regions_count'] for info in buyer_cropped_info)
        total_seller_regions = sum(info['regions_count'] for info in seller_cropped_info)

        if self.agent_id == 0:
            logger_cot.debug(f"→ 买家证据：{len(buyer_cropped_info)}个证据，{total_buyer_regions}个裁剪区域")
            logger_cot.debug(f"→ 卖家证据：{len(seller_cropped_info)}个证据，{total_seller_regions}个裁剪区域")
            logger_cot.debug(f"→ 共{len(cropped_images_base64)}张裁剪后的图片将传递给模型")
        
        prompt = f"""基于双方被剪裁的视觉证据（关键区域），进行深度逻辑分析。

【重要】我已经为你提供了{len(cropped_images_base64)}张裁剪后的关键区域图片，这些图片按顺序对应下面的区域信息。

案件理解：
{json.dumps(step1_output, ensure_ascii=False, indent=2)}

买方被剪裁的证据（共{len(buyer_cropped_info)}个证据）：
{json.dumps(buyer_cropped_info, ensure_ascii=False, indent=2)}

卖方被剪裁的证据（共{len(seller_cropped_info)}个证据）：
{json.dumps(seller_cropped_info, ensure_ascii=False, indent=2)}

【说明】
- 每个区域都有一个image_index，表示它在提供的图片列表中的位置
- 例如：image_index=0表示第1张图片，image_index=1表示第2张图片
- 这些图片都是从原始证据中裁剪出的关键区域

请仔细查看这些裁剪后的图片，并分析：
1. 商品发货前的状态（基于卖家证据的关键区域）
2. 商品运输过程中可能发生的情况
3. 商品收货后的状态（基于买家证据的关键区域）
4. 时间线是否合理？
5. 双方证据的关键区域是否存在逻辑矛盾？
6. 需要补充哪些信息才能完整还原事实？

请以JSON格式输出：
{{
  "pre_shipping_state": "发货前状态分析（基于卖家证据的关键区域）",
  "shipping_process": "运输过程分析",
  "post_receiving_state": "收货后状态分析（基于买家证据的关键区域）",
  "timeline_reasonable": true/false,
  "timeline_analysis": "时间线分析",
  "logical_contradictions": ["矛盾点1（引用具体的image_index）", "矛盾点2"],
  "missing_information": ["需补充信息1", "需补充信息2"],
  "key_evidence_comparison": "对比买卖双方关键区域的异同（引用具体的image_index）",
  "conclusion": "综合分析结论"
}}
"""
        
        # 将裁剪后的图片转换为模型可接受的格式
        cropped_images_for_model = []
        for base64_str in cropped_images_base64:
            cropped_images_for_model.append(f"data:image/jpeg;base64,{base64_str}")
        
        # 传入裁剪后的图片
        content = self.model.build_content(prompt, images=cropped_images_for_model)

        for attempt in range(self.config.get('attempt_times', 3)):
            try:
                time.sleep(self.config['base_wait_time'] * (attempt+1))
                answer = await self.model.generate(content)
                answer_json = parse_json_response(answer)
                return answer_json
            
            except Exception as e:
                logger_cot.warning(f'item {self.sim_unit.item["case_id"]} fail by agent {self.agent_id} in step1: {e}. attempt: {attempt + 1}')

        raise MaxAttempt
    
    async def step5_final_verdict(self, all_previous_outputs: Dict, case_data: Dict = None) -> Dict:
        """
        步骤5: 基于社会共识库的最终裁决
        
        Args:
            all_previous_outputs: 前面所有步骤的输出
            
        Returns:
            最终裁决结果（JSON格式）
        """
        if self.agent_id == 0:
            logger_cot.debug(f"[步骤5] 最终裁决")

        # 最小改动：从社会共识库检索 top-3 相关反思并拼入提示（若模块可用）
        consensus_text = ""

        if retrieve_consensus_for_case is not None:
            hits = retrieve_consensus_for_case(case_data, k=3)
            if hits:
                parts = ["【社会共识库检索到的相关反思（Top-3）】："]
                for h in hits:
                    cid = h.get('case_id')
                    score = h.get('score')
                    refl = h.get('reflection_result') or ''
                    parts.append(f"- case_id={cid} (score={score:.3f}):\n{refl}\n")
                consensus_text = "\n".join(parts)
        self_comment = ''
        prompt_following_comments = ''
        for comment in self.sim_unit.current_comment_result:
            if comment['agent_id'] == self.agent_id:
                self_comment = comment
            if comment['agent_id'] in self.sim_unit.following_network.get(str(self.agent_id), []):
                prompt_following_comments += getattr(prompt, 'comment_prompt_following_comment_template').substitute(comment)
        mf_text = getattr(self.sim_unit, 'mf_text', [''])[-1] if self.sim_unit.item['epoch'] > 0 and self.config['to_summary'] else ''
        prompt = f"""
{self_comment}
{prompt_following_comments}
{mf_text}

基于前面的所有分析，结合社会共识库（常识、交易规则、法律法规），做出最终裁决。

{consensus_text}

案件理解：
{json.dumps(all_previous_outputs['step1'], ensure_ascii=False, indent=2)}

买方证据分析：
{json.dumps(all_previous_outputs['step2'], ensure_ascii=False, indent=2)}

卖方证据分析：
{json.dumps(all_previous_outputs['step3'], ensure_ascii=False, indent=2)}

深度分析：
{json.dumps(all_previous_outputs['step4'], ensure_ascii=False, indent=2)}

请考虑：
1. 根据电商交易惯例，责任应该如何划分？
2. 根据证据规则，哪方的举证更充分？
3. 根据公平原则，如何平衡双方利益？
4. 是否存在欺诈、隐瞒等不诚信行为？
5. 类似案例通常如何裁决？

请以JSON格式输出：
{{
  "verdict": "buyer/seller/both/undecided",
  "responsibility_ratio": {{
    "buyer": x,
    "seller": 1 - x
  }},
  "solution": "具体的解决方案",
  "reasoning": [
    "理由1",
    "理由2",
    "理由3"
  ],
  "confidence": [0.0-1.0]
  "key_factors": [
    "关键因素1",
    "关键因素2"
  ]
}}
"""
        content = self.model.build_content(prompt)

        for attempt in range(self.config.get('attempt_times', 3)):
            try:
                time.sleep(self.config['base_wait_time'] * (attempt+1))
                answer = await self.model.generate(content)   
                answer_json = parse_json_response(answer)
                return answer_json
            
            except Exception as e:
                logger_cot.warning(f'item {self.sim_unit.item["case_id"]} fail by agent {self.agent_id} in step1: {e}. attempt: {attempt + 1}')

        raise MaxAttempt
    
    async def decide(self, case_data: Dict) -> Dict:
        """
        完整的决策流程
        
        Args:
            case_data: 案件数据
            
        Returns:
            完整的决策结果，包含所有步骤的输出
        """
        # 步骤1: 理解案件文本
        step1_output = await self.step1_understand_case(case_data)
        
        # 步骤2: 买方视角迭代分析
        step2_output = await self.step2_buyer_perspective(
            step1_output,
            case_data.get('buyer_evidence', []),
            case_data
        )
        
        # 步骤3: 卖方视角迭代分析
        step3_output = await self.step3_seller_perspective(
            step1_output,
            case_data.get('seller_evidence', []),
            case_data
        )
        
        # 步骤4: 深度分析
        step4_output = await self.step4_deep_analysis(
            step1_output,
            step2_output,
            step3_output
        )
        
        # 步骤5: 最终裁决（传入 all_previous_outputs 和 case_data）
        step5_output = await self.step5_final_verdict({
            'step1': step1_output,
            'step2': step2_output,
            'step3': step3_output,
            'step4': step4_output
        }, case_data)

        output = {
            'agent_id': self.agent_id,
            'step1_understanding': step1_output,
            'step2_buyer_analysis': step2_output,
            'step3_seller_analysis': step3_output,
            'step4_deep_analysis': step4_output,
            'step5_final_verdict': step5_output,
            'summary': {
                **step5_output, 
                'buyer_iterations': len(step2_output),
                'seller_iterations': len(step3_output)
            }
        }
        return output
    
    # ==================== 辅助方法 ====================
    
    def _build_evidence_selection_prompt(self, step1_output: Dict, evidence_list: List[Dict],
                                        analyzed_evidence: List[Dict], available_ids: List[str],
                                        perspective: str) -> str:
        """
        构建证据选择提示词（阶段1）
        根据证据文本选择要查看的证据（只选择有视觉证据的）
        """
        # 构建证据文本列表（只包含有视觉证据的）
        evidence_texts = []
        for i, ev in enumerate(evidence_list, 1):
            ev_id = f"{perspective}证据{i}"
            if ev_id in available_ids:
                # 统计视觉证据数量
                num_images = len(ev.get('image_paths', []))
                num_videos = len(ev.get('video_paths', []))
                
                # 只包含有视觉证据的
                if num_images > 0 or num_videos > 0:
                    text = ev.get('text', '无文本描述')
                    visual_info = []
                    if num_images > 0:
                        visual_info.append(f"{num_images}张图片")
                    if num_videos > 0:
                        visual_info.append(f"{num_videos}个视频")
                    visual_desc = "、".join(visual_info)
                    
                    evidence_texts.append(
                        f"{ev_id}: {text[:200]}... [包含: {visual_desc}]"
                    )
        
        if not evidence_texts:
            return None  # 没有可用的视觉证据
        
        # 构建已分析证据的摘要
        analyzed_summary = []
        for analyzed in analyzed_evidence:
            ev_id = analyzed.get('selected_evidence_id', '未知')
            summary = analyzed.get('evidence_summary', '无摘要')
            analyzed_summary.append(f"  - {ev_id}: {summary[:100]}...")
        
        analyzed_text = "\n".join(analyzed_summary) if analyzed_summary else "  （尚未分析任何证据）"
        
        prompt = f"""你正在从【{perspective}】视角分析案件。现在需要根据证据的文本描述，选择一个最值得查看视觉内容的证据。

案件理解：
{json.dumps(step1_output, ensure_ascii=False, indent=2)}

已分析过的证据（不要再选择这些）：
{analyzed_text}

可用证据的文本描述（每个证据都包含视觉内容）：
{chr(10).join(evidence_texts)}

请根据文本描述和视觉内容类型，选择一个最可能包含关键视觉信息的证据进行深入分析。
注意：不要选择已经分析过的证据。

请以JSON格式输出：
{{
  "selected_evidence_id": "{perspective}证据X",
  "reason": "选择该证据的理由（为什么这个证据的视觉内容可能很重要）"
}}
"""
        return prompt
    
    def _build_visual_analysis_prompt(self, step1_output: Dict, selected_evidence: Dict,
                                     evidence_id: str, perspective: str, case_data: Dict,
                                     previous_crops: List[str]=None, previous_product_desc: str=None) -> str:
        """
        构建视觉分析提示词（阶段2）
        分析选中证据的视觉内容（图片或视频）
        """
        target = "买家" if perspective == "买家" else "卖家"
        
        # 获取商品信息
        product_info = case_data.get('product_info', {})
        product_info_text = product_info.get('text', '无') if product_info else '无'
        
        # 获取图片和视频信息
        image_paths = selected_evidence.get('image_paths', [])
        video_paths = selected_evidence.get('video_paths', [])
        num_images = len(image_paths)
        num_videos = len(video_paths)
        
        # 构建视觉内容说明
        visual_info = []
        if num_images > 0:
            visual_info.append(f"{num_images}张图片")
        if num_videos > 0:
            visual_info.append(f"{num_videos}个视频（每个视频已提取8帧关键帧）")
        visual_desc = "、".join(visual_info)
        
        # 视频说明
        video_note = ""
        if num_videos > 0:
            video_note = f"""
【视频说明】
- 如果你能直接看到完整视频，请分析整个视频内容
- 如果你看到的是视频关键帧（8帧），请分析这些帧
- 如果发现关键信息，请指出是第几个视频（或第几帧）的哪个位置
"""
        
        prev_crops_note = ""
        if previous_crops:
            prev_crops_note = "\n上一轮及之前裁剪出的关键区域（裁剪的图片和描述一一对应）：\n"
            for i, b64 in enumerate(previous_crops):
                prev_crops_note += f"- crop_{i+1}: {b64[:80]}...\n"

        # product_override_note = ""
        # if previous_product_desc:
        #     product_override_note = f"\n已知商品描述（供参考）：\n{previous_product_desc}\n"

        prompt = f"""你正在从【{perspective}】视角分析证据的视觉内容。

案件理解：
{json.dumps(step1_output, ensure_ascii=False, indent=2)}

商品信息（卖家发布的商品描述）：
{product_info_text}

当前分析的证据：{evidence_id}
证据文本描述：{selected_evidence.get('text', '无')}
视觉内容：{visual_desc}

【重要】我已经为你提供了该证据的视觉内容，请仔细查看。
{prev_crops_note}

{video_note}

现在请分析这些视觉内容，找出对【{target}】有利的证据：
1. 仔细观察图片/视频帧中的关键细节
2. 使用检测框 [x1, y1, x2, y2] 标注关键位置（坐标范围0-1000）
3. 描述该区域为什么对{target}有利
4. 评估该证据的支持力度

请以JSON格式输出：
{{
  "visual_findings": [
    {{
      "media_type": "image/video",
      "media_index": 0,
      "timestamp": "00:05",
      "bounding_box": [x1, y1, x2, y2],
      "description": "该区域的详细描述（描述你看到了什么）",
      "benefit_analysis": "为什么这对{target}有利",
      "importance": "高/中/低"
    }}
  ],
  "evidence_summary": "该证据的整体评估（基于你看到的视觉内容）",
  "support_strength": "强/中/弱",
  "is_sufficient": true/false,
  "sufficiency_reason": "当前证据链是否充分的判断理由"
}}

注意：
- media_type: "image" 表示图片，"video" 表示视频
- media_index: 图片或视频的索引（从0开始）
- timestamp: 如果是视频，指定时间点（如"00:05"表示5秒处）；如果是图片，设为"0"
- bounding_box: 关键位置的检测框坐标
"""
        return prompt
    
    def build_prompt(self):
        self_comment = ''
        prompt_following_comments = ''
        for comment in self.sim_unit.current_comment_result:
            if comment['agent_id'] == self.agent_id:
                self_comment = comment
            if comment['agent_id'] in self.sim_unit.following_network.get(str(self.agent_id), []):
                prompt_following_comments += getattr(prompt, 'comment_prompt_following_comment_template').substitute(comment)
        content_dict = {'profile': self.profile['role_description'], 
                        'content': self.sim_unit.content_text_prompt, ## 来自 SimUnit.fetch_item()
                        'mf_text': getattr(self.sim_unit, 'mf_text', [''])[-1] if self.sim_unit.item['epoch'] > 0 and self.config['to_summary'] else '', 
                        'self_comment': self_comment, 
                        'following_comments': prompt_following_comments}
        if self.sim_unit.item['epoch'] == 0:
            prompt_text = getattr(prompt, 'comment_prompt_task_content_only_template').substitute(content_dict)
        else:
            prompt_text = getattr(prompt, 'comment_prompt_task_content_mf_template').substitute(content_dict)
        
        content_text = [{'type': 'text', 'text': prompt_text}]
        content = content_text + self.sim_unit.content_images ## 来自 SimUnit.fetch_item()
        if self.agent_id == 0:
            logger_sim.debug(f"item {self.sim_unit.item['case_id']} epoch {self.sim_unit.item['epoch']} comment agent 0 prompt: {prompt_text}")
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
    def __init__(self, sim_unit):
        super().__init__()
        self.sim_unit = sim_unit
        self.config = sim_unit.config
        self.client = sim_unit.async_client
        self.model = AsyncModel(self.config['summary_model'], self.client, **self.config)

    async def summary(self):
        item_epoch = self.sim_unit.item['epoch']
        self.old_report = getattr(self.sim_unit, 'mf_text', [''])[-1] if self.sim_unit.item['epoch'] > 0 and self.config['to_summary'] else ''
        default_result = self.old_report
        content = self.build_prompt()
        
        for attempt in range(self.config.get('attempt_times', 3)):
            try:
                time.sleep(self.config['base_wait_time'] * (attempt+1))
                resp = await self.model.generate(content)
                
                choice = resp.choices[0]
                answer = choice.message.content.strip()
                
                if not answer:
                    logger_sim.error(f"summary agent fail to answer item {self.sim_unit.item['case_id']}, finish reason: {choice.finish_reason}. attempt: {attempt + 1}")
                    continue
                    
                result = self.answer2standard_result(answer)
                if result == default_result:
                    logger_sim.warning(f"item {self.sim_unit.item['case_id']} epoch {item_epoch} summary is default: {answer}. attempt: {attempt + 1}")
                    continue
                    
                return result
                
            except Exception as e:
                logger_sim.warning(f"summary agent fail to answer, reason: {type(e).__name__} -> {e}. attempt: {attempt + 1}")
                await asyncio.sleep(2 ** attempt)
                
        logger_sim.warning(f"summary agent fail to answer, return default_result")
        return default_result
    
    def build_prompt(self):
        prompt_comment = ''
        for comment in self.sim_unit.current_comment_result:
            comment_data = comment['step5_final_verdict']
            prompt_comment += getattr(prompt, 'summary_prompt_comment_template').substitute(comment_data)
        content_dict = {'content': self.sim_unit.content_text_prompt, 
                        'comment': prompt_comment, 
                        'mf_text': getattr(self.sim_unit, 'mf_text', [''])[-1] if self.sim_unit.item['epoch'] > 0 and self.config['to_summary'] else ''}
        prompt_text = getattr(prompt, 'summary_prompt_template').substitute(content_dict)
        content = self.model.build_content(prompt_text)
        logger_sim.debug(f"item {self.sim_unit.item['case_id']} epoch {self.sim_unit.item['epoch']} summary prompt: {prompt_text}")
        return content
    
    def answer2standard_result(self, answer):
        return answer

class JudgeAgent():
    def __init__(self, sim_unit):
        super().__init__()
        self.sim_unit = sim_unit
        self.config = sim_unit.config
        self.client = sim_unit.async_client
        self.model = AsyncModel(self.config['summary_model'], self.client, **self.config)

    async def judge(self):
        if self.config['judge_each_epoch']:
            default_result_str = getattr(prompt, 'JUDGE_DEFAULT_RESULT_EPOCH')
            self.default_result = json.loads(default_result_str.format(epoch=self.sim_unit.item['epoch']))
        else:
            self.default_result = getattr(prompt, 'JUDGE_DEFAULT_RESULT')

        content = self.build_prompt()
        
        for attempt in range(self.config.get('attempt_times', 3)):
            try:
                time.sleep(self.config['base_wait_time'] * (attempt+1))
                resp = await self.model.generate(content)
                choice = resp.choices[0]
                answer = choice.message.content.strip()
                
                if not answer:
                    logger_sim.error(f"judge agent fail to answer item {self.sim_unit.item['case_id']}, finish reason: {choice.finish_reason}. attempt: {attempt + 1}")
                    continue
                    
                result = self.answer2standard_result(answer)
                if result == self.default_result:
                    logger_sim.warning(f"item {self.sim_unit.item['case_id']} judge is default: {answer}. attempt: {attempt + 1}")
                    continue
                    
                return result
            
            except Exception as e:
                logger_sim.warning(f"judge agent fail to answer, reason: {type(e).__name__} -> {e}. attempt: {attempt + 1}")
                await asyncio.sleep(2 ** attempt)
                
        logger_sim.warning(f"judge agent fail to answer, return default_result")
        return self.default_result
    
    def build_prompt(self):
        prompt_comment = ''
        for comment in self.sim_unit.current_comment_result:
            comment_data = comment['step5_final_verdict']
            prompt_comment += getattr(prompt, 'judge_prompt_comment_template').substitute(comment_data)
        content_dict = {'content': self.sim_unit.content_text_prompt, 
                        'comment': prompt_comment, 
                        'mf_text': getattr(self.sim_unit, 'mf_text', [''])[-1] if self.config['to_summary'] else ''}
        if self.config['to_summary']:
            prompt_text = getattr(prompt, 'judge_prompt_task_mf_template').substitute(content_dict)
        else:
            prompt_text = getattr(prompt, 'judge_prompt_task_template').substitute(content_dict)
        content_text = [{'type': 'text', 'text': prompt_text}]
        content = content_text + self.sim_unit.content_images
        logger_sim.debug(f"item {self.sim_unit.item['case_id']} epoch {self.sim_unit.item['epoch']} judge prompt: {prompt_text}")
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
            epoch = self.sim_unit.item['epoch']
            for k, v in answer_dict.items():
                if self.config['judge_each_epoch']:
                    k += f'_{epoch}'
                standard_result[k] = v
            return standard_result
        except Exception as e:
            logger_sim.warning(f"judge agent fail to parse answer to json, reason: {type(e).__name__} -> {e}")
            return self.default_result