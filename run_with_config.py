"""
使用配置文件运行多智能体系统
从 court_models_config.yaml 读取配置，包括API Key和智能体设置
"""

from cot_agent import CoTAgent
from utils.multimodal_models import create_model
from utils_syh import load_real_cases, parse_case_to_standard_format, save_results, load_config


def run_with_config(num_cases: int = 1):
    """
    使用配置文件运行多智能体分析
    
    Args:
        num_cases: 要分析的案件数量
    """
    print("\n" + "="*70)
    print("🤖 多智能体系统 - 基于配置文件")
    print("="*70)
    
    # 1. 加载配置
    print("\n📋 加载配置文件...")
    config = load_config()
    if not config:
        print("❌ 配置加载失败")
        return
    
    # 2. 加载案件
    print(f"\n📥 加载 {num_cases} 个案件...")
    raw_cases = load_real_cases(limit=num_cases)
    if not raw_cases:
        print("❌ 无法加载案件数据")
        return
    
    # 3. 获取启用的智能体配置
    agents_config = config.get('agents', {})
    enabled_agents = {k: v for k, v in agents_config.items() if v.get('enabled', True)}
    
    print(f"\n✅ 找到 {len(enabled_agents)} 个启用的智能体:")
    for agent_id, agent_cfg in enabled_agents.items():
        print(f"  - {agent_cfg['name']} (模型: {agent_cfg['model_name']})")
    
    # 4. 处理每个案件
    all_results = []
    
    for case_idx, raw_case in enumerate(raw_cases, 1):
        case = parse_case_to_standard_format(raw_case)
        
        print(f"\n{'='*70}")
        print(f"📊 案件 {case_idx}/{num_cases}: {case['case_id']}")
        print(f"{'='*70}")
        print(f"标题: {case['title']}")
        
        case_results = []
        
        # 5. 每个智能体独立决策
        for agent_id, agent_cfg in enabled_agents.items():
            print(f"\n🤖 {agent_cfg['name']} 开始分析...")
            
            try:
                # 创建模型
                model = create_model(
                    model_name=agent_cfg['model_name'],
                    max_tokens=agent_cfg['generation_config'].get('max_tokens', 4096),
                    temperature=agent_cfg['generation_config'].get('temperature', 0.7)
                )
                
                # 创建智能体
                agent_config = {
                    'name': agent_cfg['name'],
                    'chain_of_thought': {
                        'max_iterations_buyer': 3,
                        'max_iterations_seller': 3
                    }
                }
                agent = CoTAgent(model, agent_config)
                
                # 执行决策
                result = agent.decide(case)
                
                # 保存结果
                case_results.append({
                    'agent_id': agent_id,
                    'agent_name': agent_cfg['name'],
                    'model_name': agent_cfg['model_name'],
                    'result': result
                })
                
                # 显示结果
                summary = result.get('summary', {})
                print(f"  ✅ 裁决: {summary.get('verdict', 'N/A')}")
                print(f"     置信度: {summary.get('confidence', 0)*100:.0f}%")
                
            except Exception as e:
                print(f"  ❌ 分析失败: {e}")
                import traceback
                traceback.print_exc()
        
        # 6. 对比分析
        if len(case_results) > 1:
            print(f"\n{'='*70}")
            print("📊 多智能体决策对比")
            print(f"{'='*70}")
            
            for item in case_results:
                summary = item['result'].get('summary', {})
                print(f"\n{item['agent_name']}:")
                print(f"  - 裁决: {summary.get('verdict', 'N/A')}")
                ratio = summary.get('responsibility_ratio')
                if ratio:
                    print(f"  - 卖家责任: {ratio.get('seller', 0)*100:.0f}%")
                print(f"  - 置信度: {summary.get('confidence', 0)*100:.0f}%")
            
            # Ground Truth
            gt = case['ground_truth']
            actual_verdict = 'buyer' if gt['whowins'] == 0 else 'seller'
            print(f"\nGround Truth: {actual_verdict}")
            print(f"  用户投票: 买家{gt['votes'][0]}票 vs 卖家{gt['votes'][1]}票")
        
        all_results.append({
            'case_id': case['case_id'],
            'case_title': case['title'],
            'agents_results': case_results,
            'ground_truth': case['ground_truth']
        })
    
    # 7. 保存所有结果
    output_path = f'./result/multi_agent_results_{num_cases}cases.json'
    save_results(all_results, output_path)
    
    print(f"\n{'='*70}")
    print("✅ 所有案件分析完成")
    print(f"{'='*70}")
    print(f"总案件数: {len(all_results)}")
    print(f"智能体数: {len(enabled_agents)}")
    print(f"结果已保存到: {output_path}")


if __name__ == "__main__":
    import sys
    
    # 获取要分析的案件数量
    num_cases = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    
    print(f"""
╔════════════════════════════════════════════════════════════════════╗
║          多智能体决策系统 - 基于配置文件                            ║
╚════════════════════════════════════════════════════════════════════╝

配置文件: court_models_config.yaml
案件数量: {num_cases}

💡 配置文件包含:
  - API Key (云雾API)
  - 多个智能体配置
  - 不同模型设置
  - 生成参数

""")
    
    run_with_config(num_cases)

