# 思维链多智能体决策系统

基于思维链（Chain-of-Thought）的多智能体决策系统，用于闲鱼小法庭案件分析。

**通过云雾API调用多种多模态大模型。**

## 更新-2025/12/28 chuly04

### 重要修改
- 一键运行 `scripts\inference.py` 来实现各种模拟实验——通过配置 `scripts\config\base_sim.yaml`
- cot 相关功能现在封装在 `utils\agent.py` 中的 `CommentAgent.comment()` 中，后续修改请尽量在这个文件中完成
- 在 YunwuModel 的基础上写了 AsyncModel，使用示例可参考 CommentAgent 相关写法。注意 YunwuModel.generate(arg) 在 AsyncModel 中被分为 AsyncModel.build_content(arg) 和 AsyncModel.generate(content) 两步
- 现在 cot 日志可以同步输出到控制台，你可以修改 `utils\logger.py` 让 sim 日志也输出到控制台，或者取消 cot 的控制台输出

### 待做事项
- 第 2 轮开始，cot 需要输入上一轮的信息，现在没做
- SummaryAgent 和 JudgeAgent 现在只接受文本输入，需要修改提示词，加入多模态信息
- 完整流程未测试，等 cot 稳定后测试

## 特点

- ✅ **思维链推理**: 5步骤渐进式决策流程
- ✅ **多轮迭代**: 买卖双方视角自适应迭代分析
- ✅ **检测框标注**: 自动标注视觉证据的关键位置
- ✅ **云雾API**: 统一接口调用多种模型
- ✅ **真实数据**: 4,139个闲鱼小法庭真实案件

## 支持的模型

通过云雾API支持以下模型：

| 模型 | 别名 | 完整名称 |
|------|------|----------|
| GPT-4V | `gpt4v` | `gpt-4-vision-preview` |
| GPT-4 Turbo | `gpt4-turbo` | `gpt-4-turbo` |
| Claude 3 Opus | `claude` | `claude-3-opus-20240229` |
| Claude 3 Sonnet | `claude-sonnet` | `claude-3-sonnet-20240229` |
| Gemini Pro | `gemini` | `gemini-pro-vision` |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 设置API Key

```bash
export YUNWU_API_KEY="your_yunwu_api_key"
```

### 3. 运行测试

```bash
# 使用GPT-4V
python run_with_real_models.py single gpt4v

# 使用Claude
python run_with_real_models.py single claude

# 使用Gemini
python run_with_real_models.py single gemini

# 多模型对比
python run_with_real_models.py compare

# 批量评估10个案件
python run_with_real_models.py batch gpt4v 10
```

## 文件结构

```
baseline_diversity_agents/
├── cot_agent.py              # 思维链智能体核心实现
├── multimodal_models.py      # 云雾API接口
├── utils.py                  # 工具函数（数据加载等）
├── run_with_real_models.py   # 运行脚本
├── test_cot_agent.py         # 测试脚本（使用Mock模型）
├── court_models_config.yaml  # 配置文件
├── requirements.txt          # Python依赖
├── README.md                 # 本文档
├── YUNWU_GUIDE.md           # 云雾API详细指南
└── dataset/
    └── summary_old.json      # 4,139个真实案件数据
```

## 思维链流程

```
步骤1: 理解案件文本
   ↓
步骤2: 买方视角迭代分析 (1-5轮)
   每轮: 选择证据 → 检测框标注 → 判断充分性
   ↓
步骤3: 卖方视角迭代分析 (1-5轮)
   每轮: 选择证据 → 检测框标注 → 判断充分性
   ↓
步骤4: 深度分析
   ↓
步骤5: 最终裁决
```

## 使用示例

### Python代码

```python
from cot_agent import CoTAgent
from multimodal_models import create_model
from utils import load_real_cases, parse_case_to_standard_format

# 1. 加载案件
raw_cases = load_real_cases(limit=1)
case = parse_case_to_standard_format(raw_cases[0])

# 2. 创建模型 - 使用GPT-4V
model = create_model('gpt-4-vision-preview')

# 或使用别名
# model = create_model('gpt4v')
# model = create_model('claude')
# model = create_model('gemini')

# 3. 创建智能体
config = {
    'name': '智能体1',
    'chain_of_thought': {
        'max_iterations_buyer': 3,
        'max_iterations_seller': 3
    }
}
agent = CoTAgent(model, config)

# 4. 执行决策
result = agent.decide(case)

# 5. 查看结果
print(result['summary'])
```

### 命令行

```bash
# 使用GPT-4V分析单个案件
python run_with_real_models.py single gpt4v

# 使用Claude分析
python run_with_real_models.py single claude

# 使用Gemini分析
python run_with_real_models.py single gemini

# 对比多个模型
python run_with_real_models.py compare

# 批量评估100个案件
python run_with_real_models.py batch gpt4v 100
```

## 输出示例

```
🤖 使用云雾API - gpt-4-vision-preview
============================================================
  [步骤1] 理解案件文本
  
  [步骤2] 买方视角分析 (最多3轮)
    轮次 1/3
    ✓ 证据已充分，提前终止
  
  [步骤3] 卖方视角分析 (最多3轮)
    轮次 1/3
    轮次 2/3
    ✓ 所有证据已分析完
  
  [步骤4] 深度分析
  
  [步骤5] 最终裁决
============================================================
✓ 智能体决策完成

📊 决策结果:
  - 裁决: seller
  - 责任比例: 买家20% / 卖家80%
  - 置信度: 75%
  - 买方迭代: 1轮
  - 卖方迭代: 2轮
```

## 配置说明

编辑 `court_models_config.yaml` 来配置API Key和智能体：

```yaml
# API配置
api:
  yunwu:
    api_key: "your_yunwu_api_key"  # 云雾API密钥
    base_url: "https://yunwu.ai/v1"

# 智能体配置
agents:
  agent_1:
    name: "智能体1 (GPT-4V)"
    model_name: "gpt-4-vision-preview"
    enabled: true
    
    generation_config:
      max_tokens: 4096
      temperature: 0.7
```

### 使用配置文件运行

```bash
# 使用配置文件中的设置（包括API Key）
python run_with_config.py 1    # 分析1个案件
python run_with_config.py 10   # 分析10个案件
```

## 多智能体配置

使用不同模型创建多个智能体：

```yaml
agents:
  agent_1:
    name: "智能体1 (GPT-4V)"
    model_name: "gpt-4-vision-preview"
    
  agent_2:
    name: "智能体2 (Claude)"
    model_name: "claude-3-opus-20240229"
    
  agent_3:
    name: "智能体3 (Gemini)"
    model_name: "gemini-pro-vision"
```

## 数据集

- **来源**: 闲鱼小法庭真实案件
- **数量**: 4,139个案件
- **内容**: 买卖双方主张、证据图片、用户投票、法庭裁决
- **格式**: JSON

## 评估指标

- **准确率**: 预测裁决与ground truth的一致性
- **决策多样性**: 不同模型的决策差异
- **置信度**: 模型对自己决策的信心
- **迭代轮数**: 达到充分证据所需的轮数

## 云雾API优势

- ✅ **国内访问**: 快速稳定，无需代理
- ✅ **统一接口**: 一个API Key访问多种模型
- ✅ **价格优惠**: 比官方API更优惠
- ✅ **OpenAI兼容**: 使用标准OpenAI SDK

## 常见问题

### 1. 如何获取云雾API Key？

访问 https://yunwu.ai 注册并获取API Key

### 2. 如何切换不同模型？

```python
# 使用GPT-4V
model = create_model('gpt4v')

# 切换到Claude
model = create_model('claude')

# 切换到Gemini
model = create_model('gemini')
```

### 3. API调用失败怎么办？

```bash
# 检查API Key
echo $YUNWU_API_KEY

# 确保已设置
export YUNWU_API_KEY='your_key'
```

### 4. 成本控制

```bash
# 先测试少量案件
python run_with_real_models.py batch gpt4v 5

# 确认无误后再批量评估
python run_with_real_models.py batch gpt4v 100
```

## 开发文档

- `YUNWU_GUIDE.md` - 云雾API详细使用指南
- `COT_IMPLEMENTATION_SUMMARY.md` - 实现总结

## License

MIT

## 联系方式

如有问题，请提交Issue。
