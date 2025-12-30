import os
import shutil
import json
import base64
from PIL import Image
import io, requests
import sys
import cv2
from typing import Dict, List
from io import BytesIO
import re

_file = os.path.abspath(__file__)
for _ in range(2):
    _file = os.path.dirname(_file)
from pathlib import Path
from datetime import datetime
import uuid
if _file not in sys.path:
    sys.path.insert(0, _file)
from utils.logger import logger_sim

class MaxAttempt(Exception):
    pass

def atomic_move(src, dst):
    # 1. 目标若存在且可能被占用，先强制删掉
    if os.path.exists(dst):
        try:
            os.remove(dst)          # 文件
        except PermissionError:
            # 目录就删目录
            shutil.rmtree(dst, ignore_errors=True)
    # 2. 再移动
    shutil.move(src, dst)

def safe_dump(obj, path, indent=2, ensure_ascii=False):
    """原子写 json：中间先写临时文件，再一次性替换"""
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=ensure_ascii, indent=indent)
        f.flush()
    atomic_move(tmp, path)

def get_temp_filename(path, id=None):
    # 分离文件名和扩展名
    file_name, file_extension = os.path.splitext(os.path.basename(path))
    # 构造新的文件名
    temp_name = '_temp' if not id else f'_temp{id}'
    new_file_name = f"{file_name}{temp_name}{file_extension}"
    # 获取原始路径的目录部分
    directory = os.path.dirname(path)
    # 构造新的完整路径
    new_path = os.path.join(directory, new_file_name)
    return new_path

def encode_image_simple(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')
    
def encode_image(path, long_side=512, quality=85):
    with Image.open(path) as im:
        # im = im.convert("RGB")                # 统一 RGB，免得失真
        # im.thumbnail((long_side, long_side), Image.LANCZOS)  # 等比压缩
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        return base64.b64encode(buf.getvalue()).decode('utf-8')
        
def get_file_format(file_path):
        """获取文件格式"""
        extension = file_path.lower().split('.')[-1]
        if extension in ['png', 'jpg', 'jpeg']:
            return extension if extension != 'jpg' else 'jpeg'
        return 'jpeg'  # 默认格式

def build_image_url(image_path):
    if isinstance(image_path, str) and image_path.startswith('http'):
        # URL图片
        image_path = image_path.replace('https:\\', 'https://')
        image_path = image_path.replace('\\', '/')
        base64_image = to_jpeg_url(image_path)
    else:
        # 本地图片
        base64_image = encode_image(image_path)
    image_format = get_file_format(image_path)
    return f"data:image/{image_format};base64,{base64_image}"

def to_jpeg_url(webp_url):
    """把任意 webp 外链转成 jpeg data URI"""
    print(f'下载图片：{webp_url}')
    resp = requests.get(webp_url, timeout=10)
    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=95)
    b64 = base64.b64encode(out.getvalue()).decode('utf-8')
    return b64

def parse_json_response(response: str) -> Dict:
    
    """解析JSON格式的响应"""
    json_match = re.search(r'\{.*\}', response, re.DOTALL)

    if json_match:
        try:
            result = json.loads(json_match.group())
            return result
        except Exception:
            raise
    raise Exception(f'json fail match, string: {response}')

def crop_image(image_path: str, bbox: List[int]) -> str:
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

     # 保存裁剪图片以便调试（不影响返回值）
    try:
        debug_dir = Path(os.getenv('DEBUG_CROPS_DIR', '')) if os.getenv('DEBUG_CROPS_DIR') else (Path.cwd() / '.debug_crops')
        debug_dir.mkdir(parents=True, exist_ok=True)
        fname = f"crop_img_{datetime.utcnow().strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}.jpg"
        out_path = debug_dir / fname
        cropped.save(out_path, format="JPEG")
        print(f"[debug] saved cropped image to: {out_path}")
    except Exception:
        pass

    
    # 转换为base64
    buffered = BytesIO()
    cropped.save(buffered, format="JPEG")
    img_base64 = base64.b64encode(buffered.getvalue()).decode()
    
    return img_base64

def crop_video_frame(video_path: str, timestamp: str, bbox: List[int]) -> str:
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

        # 保存裁剪视频帧以便调试（不影响返回值）
        try:
            debug_dir = Path(os.getenv('DEBUG_CROPS_DIR', '')) if os.getenv('DEBUG_CROPS_DIR') else (Path.cwd() / '.debug_crops')
            debug_dir.mkdir(parents=True, exist_ok=True)
            fname = f"crop_vid_{datetime.utcnow().strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}.jpg"
            out_path = debug_dir / fname
            cv2.imwrite(str(out_path), cropped)
            print(f"[debug] saved cropped video frame to: {out_path}")
        except Exception:
            pass
        
        
        # 转换为base64
        _, buffer = cv2.imencode('.jpg', cropped)
        img_base64 = base64.b64encode(buffer).decode()
        
        return img_base64
    except Exception as e:
        print(f"    ⚠️  视频帧裁剪失败: {e}")
        return None

def get_content_prompt(item):
    prompt_text = f"买家申诉：{{{item['buyer_claim']}}}\n"
    prompt_text += f"卖家申诉：{{{item['seller_claim']}}}\n"
    prompt_text += "以下是买卖双方提供的证据：\n"
    image_index = 1
    video_index = 1
    content_images = []
    for evidence in item['case_details']['evidences']:
        if evidence["identity"] not in ['买家', '卖家']:
            continue
        identity = evidence['identity']
        content = evidence['content']
        prompt_text += f"{{\n证据提供方：{{{identity}}}\n"
        if content.get('text') is not None:
            prompt_text += f"文本内容：{{{content['text']}}}\n"
        if content.get('image_paths') is not None:
            for image_path in content['image_paths']:
                if image_index > 50:
                    break
                image_index += 1
                if os.path.exists(image_path):
                    prompt_text += f"图片：<图{image_index}>\n"
                    base64_image = encode_image(image_path)
                    # image_format = get_file_format(image_path)
                    # content_images.append({"type": "image_url",
                    #                     "image_url": {"url": f"data:image/{image_format};base64,{base64_image}"}})
                    content_images.append({"type": "image_url",
                                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}})
                else:
                    # prompt_text += f"图片：<图{image_index}>\n"
                    # content_images.append({
                    #     "type": "image_url",
                    #     "image_url": {
                    #         "url": f"{image_path}"
                    #     }
                    # })
                    # print(image_path)
                    pass
        prompt_text += '}\n'
    return prompt_text, content_images
