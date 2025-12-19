import json
import os

def filter_summary_by_case_id(input_path, output_path, min_id=3500, max_id=4000):
    """
    筛选 summary.json 中 case_id 在指定范围内的数据
    
    Args:
        input_path: 输入文件路径
        output_path: 输出文件路径
        min_id: 最小 case_id (不包含)
        max_id: 最大 case_id (包含)
    """
    print(f"正在读取 {input_path}...")
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"原始数据总数: {len(data)}")
    
    # 筛选数据
    filtered_data = []
    for value in data:
        case_id = value.get('id')
        if case_id is not None and min_id < case_id <= max_id:
            filtered_data.append(value)
    
    print(f"筛选后数据数量: {len(filtered_data)}")
    print(f"case_id 范围: {min_id} < case_id <= {max_id}")
    
    # 保存筛选后的数据
    print(f"正在保存到 {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(filtered_data, f, ensure_ascii=False, indent=2)
    
    print("完成！")
    
    # 显示一些统计信息
    if filtered_data:
        case_ids = [v['id'] for v in filtered_data]
        print(f"\n统计信息:")
        print(f"  最小 case_id: {min(case_ids)}")
        print(f"  最大 case_id: {max(case_ids)}")
        print(f"  总条目数: {len(case_ids)}")

if __name__ == '__main__':
    # 配置路径
    input_file = 'dataset/summary_old.json'
    output_file = 'dataset/summary_filtered_old.json'
    
    # 执行筛选
    filter_summary_by_case_id(
        input_path=input_file,
        output_path=output_file,    
        min_id=3500,
        max_id=4000
    )

