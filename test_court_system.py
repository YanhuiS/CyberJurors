"""
测试脚本：快速验证多模型系统
"""

import yaml
import json
from pathlib import Path

def create_test_case():
    """创建测试案件"""
    case = {
        "case_id": "TEST001",
        "product": "二手 AirPods Pro 2代",
        "dispute": "耳机盒有裂纹",
        "buyer_claim": "收到的耳机充电盒右下角有明显裂纹，影响使用",
        "seller_defense": "发货时完好无损，有照片为证，可能是快递暴力分拣导致",
        "buyer_evidence": [
            {
                "type": "image",
                "path": "./data/court_cases/images/test_buyer1.jpg",
                "desc": "收货后拍摄的裂纹照片"
            },
            {
                "type": "image",
                "path": "./data/court_cases/images/test_buyer2.jpg",
                "desc": "裂纹特写"
            }
        ],
        "seller_evidence": [
            {
                "type": "image",
                "path": "./data/court_cases/images/test_seller1.jpg",
                "desc": "发货前完好照片"
            }
        ]
    }
    
    # 保存测试案件
    output_dir = Path("./data/court_cases")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / "test_case.json", 'w', encoding='utf-8') as f:
        json.dump(case, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 测试案件已创建: {output_dir / 'test_case.json'}")
    return case


def verify_config():
    """验证配置文件"""
    config_path = "./config/court_models_config.yaml"
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        print(f"✅ 配置文件加载成功: {config_path}")
        print(f"\n📋 配置摘要:")
        print(f"  - 启用的模型数: {sum(1 for m in config['models'].values() if m.get('enabled', True))}")
        print(f"  - 分析流程数: {len(config['analysis_pipeline'])}")
        print(f"  - 输出目录: {config['global']['output_dir']}")
        
        print(f"\n🤖 模型列表:")
        for key, model in config['models'].items():
            status = "✓" if model.get('enabled', True) else "✗"
            print(f"  {status} {key}: {model['name']} ({model['role']})")
        
        print(f"\n🔄 分析流程:")
        for key, pipeline in config['analysis_pipeline'].items():
            status = "✓" if pipeline.get('enabled', True) else "✗"
            steps = len(pipeline['steps'])
            print(f"  {status} {key}: {pipeline['name']} ({steps} 步骤)")
        
        return config
        
    except Exception as e:
        print(f"❌ 配置文件加载失败: {e}")
        return None


def simulate_model_output(role: str, case: dict) -> dict:
    """模拟模型输出（用于测试）"""
    
    outputs = {
        "buyer_advocate": {
            "raw_output": f"""## 问题识别
证据1（买家） - <box>[[320,450,380,520]]</box> - 充电盒右下角明显裂纹 - 严重

裂纹长度约2cm，深度可见内部结构，已影响盒盖闭合。

## 卖家证据质疑
卖家提供的发货前照片拍摄角度不佳，未能清晰展示右下角区域，存在规避问题的嫌疑。

## 买家权益主张
1. 商品描述为"完好无损"，实际收到有严重裂纹，属于严重不符
2. 买家收货后立即拍照，时间线合理
3. 裂纹位置明确，不可能是正常使用造成

## 裁决建议
- 责任方：卖家
- 处理方案：全额退款退货
- 理由：商品与描述严重不符，卖家未如实告知
- 置信度：85%""",
            "verdict": "seller",
            "confidence": 0.85
        },
        
        "seller_advocate": {
            "raw_output": f"""## 商品完好证明
证据1（卖家） - <box>[[200,300,500,600]]</box> - 发货前充电盒完好无损

照片清晰显示充电盒表面光滑，无任何裂纹或损伤。

## 买家证据质疑
1. 买家照片拍摄时间无法验证，可能是使用后拍摄
2. 裂纹形态像是跌落造成，不是制造缺陷
3. 快递单显示有"轻微碰撞"记录

## 替代解释
根据裂纹形态和位置，极有可能是：
1. 快递暴力分拣导致
2. 买家签收后不慎跌落
3. 包装不当导致运输损坏（买家责任）

## 裁决建议
- 责任方：快递公司或买家
- 处理方案：驳回投诉，或联系快递理赔
- 理由：发货时完好，损坏发生在运输或使用环节
- 置信度：75%""",
            "verdict": "buyer",
            "confidence": 0.75
        },
        
        "neutral_judge": {
            "raw_output": f"""## 1. 证据审查

### 证据1（买家-收货照片）
- 真实性：可信
- 关联性：强
- 证明力：高
- 分析：照片清晰显示裂纹 <box>[[320,450,380,520]]</box>，拍摄时间与收货时间接近

### 证据2（买家-裂纹特写）
- 真实性：可信
- 关联性：强
- 证明力：高
- 分析：裂纹细节清晰 <box>[[340,470,360,500]]</box>，深度较深，非表面划痕

### 证据3（卖家-发货前照片）
- 真实性：可信
- 关联性：中
- 证明力：中
- 分析：照片角度未完全覆盖裂纹区域 <box>[[250,350,450,550]]</box>，存在盲区

## 2. 事实认定
- 事实1：买家收到的商品确实存在裂纹（证据1、2支持）
- 事实2：卖家发货前拍摄了照片，但未能完整展示所有角度（证据3）
- 事实3：裂纹形态符合外力冲击特征

## 3. 争议焦点
- 焦点1：裂纹是发货前就存在，还是运输/使用中产生？
- 焦点2：卖家是否尽到如实告知义务？

## 4. 责任分析
- 卖家责任：60%（发货前照片不完整，可能存在隐瞒）
- 快递责任：30%（运输环节可能造成损坏）
- 买家责任：10%（无明确证据表明买家过错）

## 5. 裁决结果
- 责任判定：主要责任在卖家
- 处理方案：卖家承担60%损失，退款60%货款或协商维修
- 裁决理由：
  1. 卖家发货前照片存在盲区，未能完整证明商品完好
  2. 买家及时拍照，时间线合理
  3. 考虑运输因素，责任适当分担
- 置信度：72%

## 6. 补充说明
建议卖家提供：
1. 更多角度的发货前照片
2. 包装过程的照片或视频
3. 快递公司的验货记录""",
            "verdict": "seller",
            "confidence": 0.72
        },
        
        "technical_expert": {
            "raw_output": f"""## 1. 瑕疵识别与定位

### 瑕疵1 - 充电盒裂纹
- 位置：<box>[[320,450,380,520]]</box>
- 类型：裂纹
- 尺寸：长约20mm，宽约0.5mm，深度约1-2mm
- 形态特征：线性，从边角向内延伸，呈放射状
- 颜色/光泽变化：裂纹处发白，周围有轻微凹陷

## 2. 成因分析

### 裂纹成因
- 可能原因：外力冲击（跌落、碰撞）
- 形成时间：较新鲜（裂纹边缘锐利，无磨损痕迹）
- 判断依据：
  1. 裂纹起点位于边角，符合跌落冲击点特征
  2. 呈放射状，典型的应力集中导致的脆性断裂
  3. 无氧化变色，形成时间不超过1周
  4. 周围无其他磨损，排除长期使用造成

### 时间推断
根据裂纹新鲜程度，形成时间在收货前后3天内，无法精确判断是发货前、运输中还是收货后。

## 3. 严重程度评估
- 功能影响：轻微（不影响充电，但盒盖闭合受影响）
- 外观影响：明显（裂纹清晰可见）
- 价值损失：30-40%（影响二手转售价值）

## 4. 技术结论
1. 裂纹确实存在，非伪造
2. 成因为外力冲击，非制造缺陷
3. 形成时间无法精确判定，需结合其他证据
4. 建议检查包装完整性和快递记录""",
            "verdict": None,
            "confidence": None
        }
    }
    
    return outputs.get(role, outputs["neutral_judge"])


def test_analysis_flow():
    """测试分析流程"""
    print("\n" + "="*60)
    print("🧪 测试多模型分析流程")
    print("="*60)
    
    # 创建测试案件
    case = create_test_case()
    
    # 验证配置
    config = verify_config()
    if not config:
        return
    
    print("\n" + "="*60)
    print("🔄 模拟分析流程")
    print("="*60)
    
    # 模拟各模型分析
    results = {}
    for model_key, model_config in config['models'].items():
        if not model_config.get('enabled', True):
            continue
        
        role = model_config['role']
        print(f"\n🤖 {model_config['name']} ({role}) 分析中...")
        
        # 模拟输出
        output = simulate_model_output(role, case)
        results[model_key] = output
        
        print(f"  ✓ 裁决: {output.get('verdict', '无')}")
        print(f"  ✓ 置信度: {output.get('confidence', 'N/A')}")
        print(f"  ✓ 输出长度: {len(output['raw_output'])} 字符")
    
    # 汇总结果
    print("\n" + "="*60)
    print("📊 结果汇总")
    print("="*60)
    
    verdicts = [r.get('verdict') for r in results.values() if r.get('verdict')]
    verdict_counts = {}
    for v in verdicts:
        verdict_counts[v] = verdict_counts.get(v, 0) + 1
    
    print(f"\n裁决统计:")
    for verdict, count in verdict_counts.items():
        print(f"  - {verdict}: {count} 票")
    
    confidences = [r.get('confidence') for r in results.values() if r.get('confidence')]
    if confidences:
        avg_conf = sum(confidences) / len(confidences)
        print(f"\n平均置信度: {avg_conf*100:.1f}%")
    
    # 判断共识
    if verdicts:
        most_common = max(verdict_counts, key=verdict_counts.get)
        if verdict_counts[most_common] > len(verdicts) / 2:
            print(f"\n✅ 达成共识: 责任方为 {most_common}")
        else:
            print(f"\n⚠️  未达成共识，需要进一步审查")
    
    print("\n" + "="*60)
    print("✅ 测试完成！")
    print("="*60)
    print("\n💡 下一步:")
    print("  1. 准备真实的图像数据")
    print("  2. 下载并加载实际模型")
    print("  3. 运行: python court_analysis.py")


if __name__ == "__main__":
    test_analysis_flow()

