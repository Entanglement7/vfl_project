# VFL Attack Project

垂直联邦学习（VFL）攻击项目，实现了被动标签推理攻击、主动攻击以及MixMatch算法集成，用于研究和分析联邦学习中的隐私泄露问题。

## 项目结构

```
vfl_project/
├── vfl_framework.py    # VFL核心框架实现
├── vfl_demo.py         # VFL模型拆分演示
├── data_preprocessing.py        # 数据预处理（CIFAR-10、BHI）
├── data_preprocessing_bcw.py    # BCW数据集处理
├── data_preprocessing_demo.py   # 合成数据生成与处理
├── passive_label_inference.py   # 被动标签推理攻击
├── passive_label_inference_advanced.py  # 高级被动标签推理攻击
├── active_attack.py             # 主动攻击（恶意优化器）
├── mixmatch_integration.py      # MixMatch算法集成
├── performance_metrics.py       # 性能指标计算
├── cifar10_attack.py            # CIFAR-10数据集攻击
├── cifar10_attack_simple.py     # 简化版CIFAR-10攻击
├── aux_data_experiment.py       # 辅助数据量梯度实验
├── visualization.py             # 结果可视化
├── attack_visualizer.py         # 交互式攻击可视化工具
├── requirements.txt             # 依赖项
└── README.md                    # 项目说明
```

## 功能特性

1. **VFL模型拆分**
   - 实现了垂直联邦学习中的模型拆分
   - 支持数据垂直切分
   - 提供完整的训练和推理流程

2. **被动标签推理攻击**
   - 基于部分特征推断完整标签
   - 支持不同攻击强度的配置
   - 提供基础版和高级版实现

3. **主动攻击**
   - 实现恶意本地优化器
   - 对比被动攻击与主动攻击性能差异

4. **MixMatch集成**
   - 实现半监督学习算法
   - 利用无标签数据增强攻击效果

5. **性能评估**
   - 计算Top-1/Top-5准确率
   - 计算F1 Score
   - 提供详细的性能分析

6. **实验分析**
   - 辅助数据量对攻击效果的影响
   - CIFAR-10数据集上的攻击实验
   - 可视化结果分析

7. **交互式工具**
   - 图形化界面操作
   - 实时训练进度显示
   - 直观的结果可视化

## 安装要求

- Python 3.7+
- PyTorch 1.7+
- NumPy
- Matplotlib
- scikit-learn
- tkinter（用于可视化工具）

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. VFL模型拆分演示

```bash
python vfl_demo.py
```

### 2. 数据预处理

```bash
# 生成合成数据并进行垂直切分
python data_preprocessing_demo.py
```

### 3. 被动标签推理攻击

```bash
# 基础版
python passive_label_inference.py

# 高级版
python passive_label_inference_advanced.py
```

### 4. 主动攻击

```bash
python active_attack.py
```

### 5. MixMatch集成

```bash
python mixmatch_integration.py
```

### 6. CIFAR-10攻击实验

```bash
python cifar10_attack_simple.py
```

### 7. 辅助数据量实验

```bash
python aux_data_experiment.py
```

### 8. 交互式可视化工具

```bash
python attack_visualizer.py
```

## 实验结果

### 1. 被动标签推理攻击

- **合成数据**：Top-1准确率 100%
- **CIFAR-10**：Top-1准确率 36.00%，Top-5准确率 87.50%

### 2. 主动攻击 vs 被动攻击

- **主动攻击**：测试准确率 50.50%
- **被动攻击**：测试准确率 45.00%

### 3. 辅助数据量影响

- **最优辅助数据比例**：50%
- **最高测试准确率**：50.50%

### 4. MixMatch增强

- **仅20%标签数据**：Top-1准确率 100%

## 安全启示

1. **隐私风险**：垂直联邦学习中存在严重的标签推理攻击风险
2. **半监督增强**：MixMatch等半监督学习技术可以显著增强攻击效果
3. **数据依赖性**：攻击效果与辅助数据量和质量密切相关
4. **防御需求**：需要开发更有效的防御机制来保护标签隐私

## 研究价值

- **攻击技术**：提供了完整的标签推理攻击实现
- **评估框架**：建立了攻击效果的评估体系
- **实验分析**：分析了不同因素对攻击效果的影响
- **可视化工具**：提供了直观的实验结果展示

## 免责声明

本项目仅用于学术研究和教育目的，旨在提高对联邦学习中隐私保护问题的认识。请勿将本项目用于任何恶意用途。

## 许可证

MIT License

## 贡献

欢迎提交Issue和Pull Request来改进本项目。
