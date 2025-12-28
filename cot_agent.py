"""
思维链智能体实现
Chain-of-Thought Agent Implementation
"""

import json
import os
import base64
from io import BytesIO
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass, asdict
from pathlib import Path
from PIL import Image
import cv2
import numpy as np

from Social_Consensus import retrieve_consensus_for_case


@dataclass
class BoundingBox:
    """检测框"""
    x1: int
    y1: int
    x2: int
    y2: int
    description: str
    confidence: float = 1.0


@dataclass
class EvidenceAnalysis:
    """证据分析结果"""
    evidence_id: str
    bounding_boxes: List[Dict]
    summary: str
    support_strength: str  # 强/中/弱
    is_sufficient: bool
    reason: str
    next_focus: Optional[str] = None


class CoTAgent:
    """
    基于思维链的智能体
    
    决策流程分为5个步骤，每步独立调用模型：
    1. 理解案件文本
    2. 买方视角迭代分析（多轮）
    3. 卖方视角迭代分析（多轮）
    4. 深度分析
    5. 最终裁决
    """
    
    def __init__(self, model, config: Dict):
        """
        初始化智能体
        
        Args:
            model: 多模态大模型实例
            config: 配置字典
        """
        self.model = model
        self.config = config
        self.agent_name = config.get('name', 'Agent')


        # debug 配置：是否把裁剪出的图片保存到磁盘以便查看
        self.debug_save_crops = config.get('debug_save_crops', True)
        self.debug_crops_dir = Path(config.get('debug_crops_dir', Path.cwd() / '.debug_crops'))
        self._debug_crop_counter = 0
        if self.debug_save_crops:
            try:
                self.debug_crops_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
        
        # 思维链配置
        cot_config = config.get('chain_of_thought', {})
        self.max_iterations_buyer = cot_config.get('max_iterations_buyer', 5)
        self.max_iterations_seller = cot_config.get('max_iterations_seller', 5)
        self.output_format = cot_config.get('output_format', 'json')
        
    
    def step1_understand_case(self, case_data: Dict) -> Dict:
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
        
        response = self.model.generate(prompt)
        return self._parse_json_response(response)
    
    def step2_buyer_perspective(self, step1_output: Dict, buyer_evidence: List[Dict], case_data: Dict) -> List[Dict]:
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
        
        print(f"\n  [步骤2] 买家视角分析 (最多{self.max_iterations_buyer}轮)")
        
        for iteration in range(self.max_iterations_buyer):
            print(f"    轮次 {iteration + 1}/{self.max_iterations_buyer}")
            
            # 阶段1: 根据证据文本选择要查看的证据
            print(f"      阶段1: 选择证据...")
            selection_prompt = self._build_evidence_selection_prompt(
                step1_output,
                buyer_evidence,
                analyzed_evidence,
                available_evidence_ids,
                "买家"
            )
            
            # 如果没有可用的视觉证据，终止
            if selection_prompt is None:
                print(f"      ✗ 没有可用的视觉证据，终止")
                break
            
            selection_response = self.model.generate(selection_prompt)
            selection_result = self._parse_json_response(selection_response)
            
            selected_id = selection_result.get('selected_evidence_id')
            if not selected_id or selected_id not in available_evidence_ids:
                print(f"      ✗ 没有选择有效证据，终止")
                break
            
            # 获取选中的证据
            evidence_idx = int(selected_id.replace('买家证据', '')) - 1
            selected_evidence = buyer_evidence[evidence_idx]
            
            print(f"      → 选择了: {selected_id}")
            
            # 阶段2: 分析选中证据的视觉内容
            images = selected_evidence.get('image_paths', [])
            videos = selected_evidence.get('video_paths', [])
            
            total_visual = len(images) + len(videos)
            print(f"      阶段2: 分析视觉证据（{len(images)}张图片, {len(videos)}个视频）...")
            
            if images:
                for idx, img in enumerate(images):
                    img_name = img.split('/')[-1] if '/' in img else img
                    print(f"         图片{idx+1}: {img_name}")
            
            if videos:
                for idx, vid in enumerate(videos):
                    vid_name = vid.split('/')[-1] if '/' in vid else vid
                    print(f"         视频{idx+1}: {vid_name}")
            
            # 将上一次循环的裁剪区域 base64 与商品描述传入下一次视觉分析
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
            analysis_response = self.model.generate(analysis_prompt, images=images, videos=videos)
            analysis_result = self._parse_json_response(analysis_response)
            
            # 裁剪关键区域
            print(f"      → 裁剪关键区域...")
            cropped_regions = []
            visual_findings = analysis_result.get('visual_findings', [])
            
            for finding in visual_findings:
                media_type = finding.get('media_type', 'image')
                media_index = finding.get('media_index', 0)
                bbox = finding.get('bounding_box', [])
                
                if not bbox or len(bbox) != 4:
                    continue
                
                if media_type == 'image' and media_index < len(images):
                    cropped_base64 = self._crop_image(images[media_index], bbox)
                    if cropped_base64:
                        cropped_regions.append({
                            'type': 'image',
                            'base64': cropped_base64,
                            'description': finding.get('description', ''),
                            'importance': finding.get('importance', '未知')
                        })
                        print(f"         ✓ 裁剪图片{media_index+1}区域{bbox}")
                        
                
                elif media_type == 'video' and media_index < len(videos):
                    timestamp = finding.get('timestamp', '0')
                    cropped_base64 = self._crop_video_frame(videos[media_index], timestamp, bbox)
                    if cropped_base64:
                        cropped_regions.append({
                            'type': 'video_frame',
                            'base64': cropped_base64,
                            'timestamp': timestamp,
                            'description': finding.get('description', ''),
                            'importance': finding.get('importance', '未知')
                        })
                        print(f"         ✓ 裁剪视频{media_index+1}@{timestamp}区域{bbox}")

                print(f"         → 描述: {finding.get('description', '')}")
            
            print(f"      → 共裁剪{len(cropped_regions)}个关键区域")
            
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
                print(f"    ✓ 证据已充分，提前终止")
                break
            
            if not available_evidence_ids:
                print(f"    ✓ 所有证据已分析完")
                break
        
        return analyzed_evidence
    
    def    step3_seller_perspective(self, step1_output: Dict, seller_evidence: List[Dict], case_data: Dict) -> List[Dict]:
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
        
        print(f"\n  [步骤3] 卖方视角分析 (最多{self.max_iterations_seller}轮)")
        
        for iteration in range(self.max_iterations_seller):
            print(f"    轮次 {iteration + 1}/{self.max_iterations_seller}")
            
            # 阶段1: 根据证据文本选择要查看的证据
            print(f"      阶段1: 选择证据...")
            selection_prompt = self._build_evidence_selection_prompt(
                step1_output,
                seller_evidence,
                analyzed_evidence,
                available_evidence_ids,
                "卖家"
            )
            
            # 如果没有可用的视觉证据，终止
            if selection_prompt is None:
                print(f"      ✗ 没有可用的视觉证据，终止")
                break
            
            selection_response = self.model.generate(selection_prompt)
            selection_result = self._parse_json_response(selection_response)
            
            selected_id = selection_result.get('selected_evidence_id')
            if not selected_id or selected_id not in available_evidence_ids:
                print(f"      ✗ 没有选择有效证据，终止")
                break
            
            # 获取选中的证据
            evidence_idx = int(selected_id.replace('卖家证据', '')) - 1
            selected_evidence = seller_evidence[evidence_idx]
            
            print(f"      → 选择了: {selected_id}")
            
            # 阶段2: 分析选中证据的视觉内容
            images = selected_evidence.get('image_paths', [])
            videos = selected_evidence.get('video_paths', [])
            
            total_visual = len(images) + len(videos)
            print(f"      阶段2: 分析视觉证据（{len(images)}张图片, {len(videos)}个视频）...")
            
            if images:
                for idx, img in enumerate(images):
                    img_name = img.split('/')[-1] if '/' in img else img
                    print(f"         图片{idx+1}: {img_name}")
            
            if videos:
                for idx, vid in enumerate(videos):
                    vid_name = vid.split('/')[-1] if '/' in vid else vid
                    print(f"         视频{idx+1}: {vid_name}")
            
            # 将上一次循环的裁剪区域 base64 与商品描述传入下一次视觉分析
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
            analysis_response = self.model.generate(analysis_prompt, images=images, videos=videos)
            analysis_result = self._parse_json_response(analysis_response)
            
            # 裁剪关键区域
            print(f"      → 裁剪关键区域...")
            cropped_regions = []
            visual_findings = analysis_result.get('visual_findings', [])
            
            for finding in visual_findings:
                media_type = finding.get('media_type', 'image')
                media_index = finding.get('media_index', 0)
                bbox = finding.get('bounding_box', [])
                
                if not bbox or len(bbox) != 4:
                    continue
                
                if media_type == 'image' and media_index < len(images):
                    cropped_base64 = self._crop_image(images[media_index], bbox)
                    if cropped_base64:
                        cropped_regions.append({
                            'type': 'image',
                            'base64': cropped_base64,
                            'description': finding.get('description', ''),
                            'importance': finding.get('importance', '未知')
                        })
                        print(f"         ✓ 裁剪图片{media_index+1}区域{bbox}")
                
                elif media_type == 'video' and media_index < len(videos):
                    timestamp = finding.get('timestamp', '0')
                    cropped_base64 = self._crop_video_frame(videos[media_index], timestamp, bbox)
                    if cropped_base64:
                        cropped_regions.append({
                            'type': 'video_frame',
                            'base64': cropped_base64,
                            'timestamp': timestamp,
                            'description': finding.get('description', ''),
                            'importance': finding.get('importance', '未知')
                        })
                        print(f"         ✓ 裁剪视频{media_index+1}@{timestamp}区域{bbox}")

                        #输出description
                print(f"         → 描述: {finding.get('description', '')}")
            
            print(f"      → 共裁剪{len(cropped_regions)}个关键区域")
            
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
                print(f"    ✓ 证据已充分，提前终止")
                break
            
            if not available_evidence_ids:
                print(f"    ✓ 所有证据已分析完")
                break
        
        return analyzed_evidence
    
    def step4_deep_analysis(self, step1_output: Dict, step2_output: List[Dict], step3_output: List[Dict]) -> Dict:
        """
        步骤4: 基于双方证据的深度分析
        
        Args:
            step1_output: 步骤1的输出
            step2_output: 步骤2的输出（包含被剪裁的买家证据）
            step3_output: 步骤3的输出（包含被剪裁的卖家证据）
            
        Returns:
            深度分析结果（JSON格式）
        """
        print(f"\n  [步骤4] 深度分析")
        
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
        
        print(f"    → 买家证据：{len(buyer_cropped_info)}个证据，{total_buyer_regions}个裁剪区域")
        print(f"    → 卖家证据：{len(seller_cropped_info)}个证据，{total_seller_regions}个裁剪区域")
        print(f"    → 共{len(cropped_images_base64)}张裁剪后的图片将传递给模型")
        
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
        response = self.model.generate(prompt, images=cropped_images_for_model)
        return self._parse_json_response(response)
    
    def step5_final_verdict(self, all_previous_outputs: Dict, case_data: Dict = None) -> Dict:
        """
        步骤5: 基于社会共识库的最终裁决
        
        Args:
            all_previous_outputs: 前面所有步骤的输出
            
        Returns:
            最终裁决结果（JSON格式）
        """
        print(f"\n  [步骤5] 最终裁决")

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


        prompt = f"""基于前面的所有分析，结合社会共识库（常识、交易规则、法律法规），做出最终裁决。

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
    "buyer": 0.2,
    "seller": 0.8
  }},
  "solution": "具体的解决方案",
  "reasoning": [
    "理由1",
    "理由2",
    "理由3"
  ],
  "confidence": 0.75,
  "key_factors": [
    "关键因素1",
    "关键因素2"
  ]
}}
"""
        
        response = self.model.generate(prompt)
        return self._parse_json_response(response)
    
    def decide(self, case_data: Dict) -> Dict:
        """
        完整的决策流程
        
        Args:
            case_data: 案件数据
            
        Returns:
            完整的决策结果，包含所有步骤的输出
        """
        print(f"\n🤖 {self.agent_name} 开始决策")
        print("="*60)
        
        # 步骤1: 理解案件文本
        print(f"  [步骤1] 理解案件文本")
        step1_output = self.step1_understand_case(case_data)
        
        # 步骤2: 买方视角迭代分析
        step2_output = self.step2_buyer_perspective(
            step1_output,
            case_data.get('buyer_evidence', []),
            case_data
        )
        
        # 步骤3: 卖方视角迭代分析
        step3_output = self.step3_seller_perspective(
            step1_output,
            case_data.get('seller_evidence', []),
            case_data
        )
        
        # 步骤4: 深度分析
        step4_output = self.step4_deep_analysis(
            step1_output,
            step2_output,
            step3_output
        )
        
        # 步骤5: 最终裁决（传入 all_previous_outputs 和 case_data）
        step5_output = self.step5_final_verdict({
            'step1': step1_output,
            'step2': step2_output,
            'step3': step3_output,
            'step4': step4_output
        }, case_data)
        
        print("="*60)
        print(f"✓ {self.agent_name} 决策完成\n")
        
        return {
            'agent_name': self.agent_name,
            'step1_understanding': step1_output,
            'step2_buyer_analysis': step2_output,
            'step3_seller_analysis': step3_output,
            'step4_deep_analysis': step4_output,
            'step5_final_verdict': step5_output,
            'summary': {
                'verdict': step5_output.get('verdict'),
                'responsibility_ratio': step5_output.get('responsibility_ratio'),
                'confidence': step5_output.get('confidence'),
                'buyer_iterations': len(step2_output),
                'seller_iterations': len(step3_output)
            }
        }
    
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
            prev_crops_note = "\n上一轮视觉分析裁剪出的关键区域）:\n"
            for i, b64 in enumerate(previous_crops):
                prev_crops_note += f"- crop_{i+1}: {b64[:80]}...\n"

        # product_override_note = ""
        # if previous_product_desc:
        #     product_override_note = f"\n该区域的内容描述:\n{previous_product_desc}\n"

        prompt = f"""你正在从【{perspective}】视角分析证据的视觉内容。

案件理解：
{json.dumps(step1_output, ensure_ascii=False, indent=2)}

商品信息（卖家发布的商品描述）：
{product_info_text}

{prev_crops_note}

当前分析的证据：{evidence_id}
证据文本描述：{selected_evidence.get('text', '无')}
视觉内容：{visual_desc}

【重要】我已经为你提供了该证据的视觉内容，这些证据中可能包含与商品有关的视觉内容、聊天记录等内容，请仔细查看。
{video_note}

现在请分析这些视觉内容，找出对【{target}】有利的证据：
1. 仔细观察图片/视频帧中的关键细节，如商品外观中的细节、聊天记录中的关键信息、视觉中的文本内容等，找出可能支持{target}主张的视觉线索
2. 使用检测框 [x1, y1, x2, y2] 标注你找到的关键位置（坐标范围0-1000）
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
    
    def _parse_json_response(self, response: str) -> Dict:
        """解析JSON格式的响应"""
        try:
            # 尝试直接解析
            result = json.loads(response)
            return result
        except json.JSONDecodeError as e:
            # 如果失败，尝试提取JSON部分
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                try:
                    result = json.loads(json_match.group())
                    return result
                except Exception as e2:
                    print(f"    ⚠️  JSON提取失败: {e2}")
            
            # 如果仍然失败，返回默认结构
            print(f"    ⚠️  JSON解析失败: {e}")
            print(f"    原始响应: {response[:200]}")
            return {
                "error": "JSON parsing failed",
                "raw_response": response[:500]  # 只保留前500字符
            }
    
    def _crop_image(self, image_path: str, bbox: List[int]) -> str:
        """
        裁剪图片
        
        Args:
            image_path: 图片路径（本地路径或URL）
            bbox: [x1, y1, x2, y2] 裁剪区域
            
        Returns:
            裁剪后的图片base64编码
        """

        # 如果是URL，需要先下载
        if image_path.startswith('http'):
            import requests
            response = requests.get(image_path)
            img = Image.open(BytesIO(response.content))
        else:
            img = Image.open(image_path)
        
        # 裁剪
        x1, y1, x2, y2 = bbox

        # 如果模型返回的坐标是 0-1000 的规范化坐标，按图片尺寸缩放到像素坐标
        try:
            max_coord = max(x1, y1, x2, y2)
        except Exception:
            max_coord = 0

        width, height = img.size
        if max_coord <= 1000:
            # 缩放系数（防止0除）
            sx = width / 1000.0
            sy = height / 1000.0
            x1 = int(x1 * sx)
            x2 = int(x2 * sx)
            y1 = int(y1 * sy)
            y2 = int(y2 * sy)

        # 边界裁剪并确保有效坐标
        x1 = max(0, min(int(x1), width - 1))
        x2 = max(0, min(int(x2), width))
        y1 = max(0, min(int(y1), height - 1))
        y2 = max(0, min(int(y2), height))

        # 如果坐标不合法，则调整为整个图片
        if x2 <= x1 or y2 <= y1:
            x1, y1, x2, y2 = 0, 0, width, height

        cropped = img.crop((x1, y1, x2, y2))


        
        # optionally save cropped image for debugging
        if self.debug_save_crops:
            try:
                fname = f"crop_img_{self._debug_crop_counter:06d}.jpg"
                out_path = self.debug_crops_dir / fname
                cropped.save(out_path, format="JPEG")
                print(f"    [debug] saved cropped image to: {out_path}")
                self._debug_crop_counter += 1
            except Exception as e:
                print(f"    [debug] failed to save cropped image: {e}")

        # 转换为base64
        buffered = BytesIO()
        cropped.save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()

        return img_base64

    
    def _crop_video_frame(self, video_path: str, timestamp: str, bbox: List[int]) -> str:
        """
        从视频中提取并裁剪指定帧
        
        Args:
            video_path: 视频路径
            timestamp: 时间戳（如"00:05"或"frame_3"）
            bbox: [x1, y1, x2, y2] 裁剪区域
            
        Returns:
            裁剪后的帧base64编码
        """
        try:
            cap = cv2.VideoCapture(video_path)
            
            # 解析时间戳
            if timestamp.startswith('frame_'):
                frame_idx = int(timestamp.split('_')[1])
            else:
                # 解析时间格式 "MM:SS" 或 "HH:MM:SS"
                parts = timestamp.split(':')
                if len(parts) == 2:
                    seconds = int(parts[0]) * 60 + int(parts[1])
                else:
                    seconds = int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
                fps = cap.get(cv2.CAP_PROP_FPS)
                frame_idx = int(seconds * fps)
            
            # 定位到指定帧
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                return None
            
            # 裁剪（支持 0-1000 坐标系或像素坐标）
            x1, y1, x2, y2 = bbox
            try:
                max_coord = max(x1, y1, x2, y2)
            except Exception:
                max_coord = 0

            h, w = frame.shape[:2]
            if max_coord <= 1000:
                sx = w / 1000.0
                sy = h / 1000.0
                x1 = int(x1 * sx)
                x2 = int(x2 * sx)
                y1 = int(y1 * sy)
                y2 = int(y2 * sy)

            # 边界裁剪
            x1 = max(0, min(int(x1), w - 1))
            x2 = max(0, min(int(x2), w))
            y1 = max(0, min(int(y1), h - 1))
            y2 = max(0, min(int(y2), h))

            if x2 <= x1 or y2 <= y1:
                x1, y1, x2, y2 = 0, 0, w, h

            cropped = frame[y1:y2, x1:x2]
            
            # 转换为base64
            _, buffer = cv2.imencode('.jpg', cropped)
            img_base64 = base64.b64encode(buffer).decode()


            # optionally save cropped video frame for debugging
            if self.debug_save_crops:
                try:
                    fname = f"crop_vid_{self._debug_crop_counter:06d}.jpg"
                    out_path = self.debug_crops_dir / fname
                    cv2.imwrite(str(out_path), cropped)
                    print(f"    [debug] saved cropped video frame to: {out_path}")
                    self._debug_crop_counter += 1
                except Exception as e:
                    print(f"    [debug] failed to save cropped video frame: {e}")

            return img_base64
        except Exception as e:
            print(f"    ⚠️  视频帧裁剪失败: {e}")
            return None        