import json
from pathlib import Path
import os
import sys
from typing import Dict
_file = os.path.abspath(__file__)
for _ in range(2):
    _file = os.path.dirname(_file)
if _file not in sys.path:
    sys.path.insert(0, _file)
from utils.network import save_following_network

def parse_case_to_standard_format(raw_case: Dict) -> Dict:
    """
    将 summary_old.json 的案件格式转换为标准格式
    
    Args:
        raw_case: 原始案件数据
    
    Returns:
        标准格式的案件数据
    """
    case_id = f"CASE_{raw_case['id']:06d}"
    
    # 从 title 和 evidences 中提取商品信息
    title = raw_case.get('title', '')
    product = title.split('是否')[0] if '是否' in title else '商品'
    
    # 提取争议点
    dispute = raw_case.get('title', '').replace('是否存在', '').replace('的情况？期待你来揭示真相！', '')
    
    # 买卖双方主张
    buyer_claim = raw_case.get('buyer_claim', '')
    seller_claim = raw_case.get('seller_claim', '')
    
    # 提取证据和案例文本描述
    buyer_evidence = []
    seller_evidence = []
    buyer_descriptions = []  # 买家的详细文本描述
    seller_descriptions = []  # 卖家的详细文本描述
    product_info = None  # 商品信息（第一条证据）
    
    evidences = raw_case.get('case_details', {}).get('evidences', [])
    for idx, ev in enumerate(evidences):
        identity = ev.get('identity', '')
        content = ev.get('content', {})
        text = content.get('text', '')
        
        evidence_item = {
            "text": text,
            "image_paths": content.get('image_paths', []) or [],
            "video_paths": content.get('video_paths', []) or []
        }
        
        # 第一条证据通常是商品信息
        if idx == 0 and identity == '买家':
            product_info = evidence_item
        
        if identity == '买家':
            buyer_evidence.append(evidence_item)
            if text:  # 收集买家的文本描述
                buyer_descriptions.append(text)
        elif identity == '卖家':
            seller_evidence.append(evidence_item)
            if text:  # 收集卖家的文本描述
                seller_descriptions.append(text)
    
    # 裁决结果（ground truth）
    whowins = raw_case.get('whowins', -1)  # 0=买家, 1=卖家
    court_support = raw_case.get('court_support', -1)  # 0=买家, 1=卖家
    
    # 评审意见
    reviewer4buyer = raw_case.get('reviewer4buyer_views', [])
    reviewer4seller = raw_case.get('reviewer4seller_views', [])
    
    return {
        "case_id": case_id,
        "original_id": raw_case['id'],
        "title": title,
        "product": product,
        "dispute": dispute,
        "buyer_claim": buyer_claim,
        "seller_claim": seller_claim,
        "buyer_evidence": buyer_evidence,
        "seller_evidence": seller_evidence,
        # 新增：买卖双方的详细文本描述
        "buyer_descriptions": buyer_descriptions,
        "seller_descriptions": seller_descriptions,
        # 新增：商品信息（第一条证据）
        "product_info": product_info,
        "ground_truth": {
            "whowins": whowins,  # 用户投票结果
            "court_support": court_support,  # 法庭裁决
            "votes": raw_case.get('votes', []),  # [买家票数, 卖家票数]
            "reviewer4buyer_views": reviewer4buyer,
            "reviewer4seller_views": reviewer4seller
        }
    }

def result_preprocess(result_path, src_path, src_dir='./'):
    with open(src_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    new_data = []
    for case in data:
        item = {}
        item['sim_finish'] = False
        item['epoch'] = 0
        item['stage'] = 0
        for evidence in case['case_details']['evidences']:
            if evidence['identity'] == '买家' or evidence['identity'] == '卖家':
                if evidence['content']['video_paths'] is not None:
                    for video_id, video_path in enumerate(evidence['content']['video_paths']):
                        if not video_path.startswith('http'):
                            evidence['content']['video_paths'][video_id] = str(Path(src_dir) / Path(video_path))
                if evidence['content']['image_paths'] is not None:
                    for image_id, image_path in enumerate(evidence['content']['image_paths']):
                        if not image_path.startswith('http'):
                            evidence['content']['image_paths'][image_id] = str(Path(src_dir) / Path(image_path))
        item.update(parse_case_to_standard_format(case))
        new_data.append(item)
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(new_data, f, ensure_ascii=False, indent=2)

if __name__ == '__main__':
    dir = Path('result/17_test_12_27/')
    result_file = Path('result.json')
    following_file = Path('following.json')

    result_path = dir / result_file
    following_path = dir / following_file
    result_preprocess(result_path, 'dataset/summary.json', './')
    save_following_network(following_path)