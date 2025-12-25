import os
import shutil
import json
import base64
from PIL import Image
import io, requests
import sys

_file = os.path.abspath(__file__)
for _ in range(2):
    _file = os.path.dirname(_file)
if _file not in sys.path:
    sys.path.insert(0, _file)
from utils.logger import logger_sim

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

def encode_image1(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()
    
def encode_image(path, long_side=512, quality=85):
    """
    压缩 + 转 base64，返回 data URI 用的纯字符串
    long_side : 最长边不超过多少像素
    quality   : JPEG 质量 1-100
    """
    with Image.open(path) as im:
        im = im.convert("RGB")                # 统一 RGB，免得失真
        im.thumbnail((long_side, long_side), Image.LANCZOS)  # 等比压缩
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        return base64.b64encode(buf.getvalue()).decode()

def get_file_format(file_path):
        """获取文件格式"""
        extension = file_path.lower().split('.')[-1]
        if extension in ['png', 'jpg', 'jpeg']:
            return extension if extension != 'jpg' else 'jpeg'
        return 'jpeg'  # 默认格式

def build_image_url(image_path):
    base64_image = encode_image(image_path)
    image_format = get_file_format(image_path)
    return f"data:image/{image_format};base64,{base64_image}"

def to_jpeg_url(webp_url):
    """把任意 webp 外链转成 jpeg data URI"""
    resp = requests.get(webp_url, timeout=10)
    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=95)
    b64 = base64.b64encode(out.getvalue()).decode()
    return b64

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