import json
from pathlib import Path
import os


def data_preprocess(result_path, src_path, src_dir='./'):
    with open(src_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    for item in data:
        item['sim_finish'] = False
        item['epoch'] = 0
        item['stage'] = 0
        for evidence in item['case_details']['evidences']:
            if evidence['identity'] == '买家' or evidence['identity'] == '卖家':
                if evidence['content']['video_paths'] is not None:
                    for video_id, video_path in enumerate(evidence['content']['video_paths']):
                        evidence['content']['video_paths'][video_id] = str(Path(src_dir) / Path(video_path))
                if evidence['content']['image_paths'] is not None:
                    for image_id, image_path in enumerate(evidence['content']['image_paths']):
                        evidence['content']['image_paths'][image_id] = str(Path(src_dir) / Path(image_path))
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

if __name__ == '__main__':
    result_path = 'result/17_test_12_20/result.json'
    data_preprocess(result_path, 'dataset/summary.json', './')