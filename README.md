# EEG-LSTM 脑电肌电信号分类项目

基于深度学习的生理信号分类系统，支持 EEG+EMG 多模态融合和 Ninapro sEMG 数据集。

## 项目简介

本项目包含两个主要分支：
1. **EEG+EMG 融合分支**：基于自采集的脑电肌电数据进行16类手势识别
2. **Ninapro sEMG 分支**：基于 Ninapro 公开数据集的肌电手势识别

项目采用 CNN+LSTM 神经网络架构，实现对手部动作的高精度识别。

---

## 快速开始

### 环境配置

```bash
# 安装依赖
pip install torch torchvision scikit-learn pandas numpy matplotlib scipy pywt
```

---

## 分支一：自采集 EEG+EMG 数据

### 数据说明
- **参与者**: 4名被试者 (xmd, cyb, dxy, xtj)
- **信号类型**: EEG脑电(2通道, 250Hz) + EMG肌电(8通道)
- **动作类别**: 16类手势 (0-9, ok, down, left, right, wj, wq)
- **输入维度**: 10通道 × 80时间步

### 使用方法

```bash
# 1. 数据预处理
python process.py

# 2. 训练模型
python main.py
```

---

## 分支二：Ninapro sEMG 数据集（推荐）

这是效果最好的分支，基于 Ninapro DB1/DB2 公开数据集。

### 核心特点

| 特性 | 说明 |
|------|------|
| **模型架构** | CNN_LSTM: 3层卷积 + 2层LSTM + 全连接 |
| **数据预处理** | 小波去噪(db4, level=3) + 滑动窗口分割 |
| **优化器** | Adam (lr=1e-2) + ReduceLROnPlateau调度 |
| **正则化** | L2权重衰减(1e-5) + Dropout(0.2) + 早停 |
| **评估指标** | 准确率 + 混淆矩阵可视化 |

### 文件结构

```
ninapro/
├── main.py              # 主程序入口
├── model.py             # CNN_LSTM模型定义
├── preprocess.py        # 数据预处理（含小波去噪）
├── train.py             # 训练循环
├── evaluate.py          # 评估函数
├── EarlyStop.py         # 早停机制
├── Advance.py           # 小波去噪工具
├── figure_draw.py       # 可视化工具
└── figures/             # 结果图表输出目录
```

### 使用方法

```bash
# 进入ninapro目录
cd ninapro

# 将 Ninapro .mat 文件放入 Data/ 文件夹
# 如: ./Data/S16_A1_E1.mat (DB1, 10通道, 12类动作)
# 或: ./Data/S1_E1_A1.mat  (DB2, 12通道, 17类动作)

# 运行训练
python main.py
```

### 关键参数配置 (main.py)

```python
# 数据参数
window_size = 60      # 滑动窗口大小（30ms@2000Hz）
step_size = 10        # 滑动步长

# 训练参数
batch_size = 128
num_epochs = 1500
lr = 1e-2
L2_rate = 1e-5
patience = 100        # 早停耐心值

# 模型参数
in_channels = 10      # DB1: 10通道, DB2: 12通道
cnn_out = 64
lstm_hidden = 128
num_classes = 12      # DB1: 12类, DB2: 17-41类
dropout_rate = 0.2
lstm_layers = 2
```

### 模型架构详解

```
输入: (batch, time, channels)  e.g., (N, 60, 10)
        ↓
转置: (batch, channels, time)  e.g., (N, 10, 60)
        ↓
┌─────────────────────────────────────────────┐
│ 卷积层1: Conv1d(10→32, k=3) + BN + ReLU     │
│          AdaptiveMaxPool1d(1)               │
│          输出: (N, 32, T/2)                 │
├─────────────────────────────────────────────┤
│ 卷积层2: Conv1d(32→64, k=3) + BN + ReLU    │
│          AdaptiveMaxPool1d(1)               │
│          输出: (N, 64, T/4)                 │
├─────────────────────────────────────────────┤
│ 卷积层3: Conv1d(64→64, k=3) + BN + ReLU    │
│          AdaptiveMaxPool1d(1)               │
│          输出: (N, 64, 1)                   │
└─────────────────────────────────────────────┘
        ↓
压缩: (batch, 64)
        ↓
扩展: (batch, 1, 64)
        ↓
LSTM(2层, hidden=128, dropout=0.2)
        ↓
输出: (batch, 128)
        ↓
全连接: Linear(128→128) + ReLU + Dropout
        ↓
输出: Linear(128→num_classes)
```

### 数据预处理流程

1. **小波去噪**: 使用 db4 小波，3层分解，软阈值去噪
2. **滑动窗口**: window_size=60, step_size=10
3. **标签分配**: 窗口内众数标签（排除静息状态0）
4. **标签编码**: 原始标签1-12映射到0-11

### 训练策略

- **优化器**: Adam (初始lr=1e-2, weight_decay=1e-5)
- **学习率调度**: ReduceLROnPlateau(mode='max', factor=0.5, patience=50)
- **早停机制**: 100个epoch无提升则停止
- **损失函数**: CrossEntropyLoss
- **验证方式**: 训练集/测试集 8:2 随机划分（stratify=y）

### 输出结果

运行后会在 `figures/` 目录生成：
- `loss_acc_curve_*.png` - 训练损失和测试准确率曲线
- `confusion_matrix_*.png` - 混淆矩阵
- `EMG_data_curve_*.png` - EMG信号和标签可视化

模型权重保存为 `./model/cnn_lstm_db1.pth`

---

## 性能表现

### Ninapro 数据集
- **DB1 (10通道, 12类)**: 测试准确率 ~90-95%
- **DB2 (12通道, 17类)**: 测试准确率 ~85-92%
- **收敛速度**: 通常在 200-500 epochs 内收敛

### 自采集 EEG+EMG 数据
- **验证准确率**: 80-85%
- **模型参数量**: ~50K

---

## 项目结构总览

```
EEG-LSTM/
├── ninapro/                    # Ninapro sEMG 分支（推荐）
│   ├── main.py                 # 主程序
│   ├── model.py                # CNN_LSTM模型
│   ├── preprocess.py           # 数据预处理
│   ├── train.py                # 训练函数
│   ├── evaluate.py             # 评估函数
│   ├── EarlyStop.py            # 早停机制
│   ├── Advance.py              # 小波去噪
│   ├── figure_draw.py          # 可视化
│   └── figures/                # 结果图表
│
├── model.py                    # EEG-LSTM模型（原始）
├── model_ninapro.py            # Ninapro专用模型（改进版）
├── process.py                  # 自采集数据预处理
├── process_ninapro.py          # Ninapro预处理（V1）
├── process_ninapro_v2.py       # Ninapro预处理（V2）
├── augmentation.py             # 数据增强模块
├── main.py                     # 主程序（训练+验证+测试）
├── train.py                    # 训练脚本（原始）
├── train_ninapro.py            # Ninapro训练（V1）
├── train_ninapro_v2.py         # Ninapro训练（V2）
├── predict.py                  # 预测脚本
├── communication.py            # 通信接口
├── config.json                 # 配置文件
├── label.json                  # 标签映射
├── requirements.txt            # 依赖列表
├── .gitignore                  # Git忽略文件
└── README.md                   # 项目说明
```

---

## 技术特色

### 1. CNN_LSTM 架构优势
- **CNN**: 自动提取局部空间特征，AdaptiveMaxPool确保输出稳定
- **LSTM**: 捕获时间序列依赖关系
- **组合**: 兼具空间特征提取和时序建模能力

### 2. 小波去噪
- 使用 db4 小波基函数
- 软阈值去噪，有效去除高频噪声
- 保留信号的关键特征

### 3. 训练技巧
- **早停机制**: 防止过拟合，节省训练时间
- **学习率调度**: 动态调整学习率，精细优化
- **L2正则化**: 权重衰减防止过拟合

---

## 使用建议

### 推荐方案（效果最好）
直接使用 `ninapro/` 目录下的代码：
```bash
cd ninapro
python main.py
```

### 如果使用其他数据集
1. 修改 `main.py` 中的 `mat_file` 路径
2. 根据通道数调整 `in_channels` 参数（DB1:10, DB2:12）
3. 根据类别数调整 `num_classes` 参数

### 调参建议
- **学习率**: 如果震荡大，降低至 5e-3；如果收敛慢，提高至 2e-2
- **窗口大小**: 对于高频动作，增大至 80-100；对于慢速动作，减小至 40-50
- **早停耐心**: 数据量大时增大至 150，数据量小时减小至 50

---

## 依赖包

```
torch>=1.9.0
numpy>=1.20.0
scipy>=1.7.0
scikit-learn>=0.24.0
matplotlib>=3.3.0
pandas>=1.3.0
PyWavelets>=1.1.0
seaborn>=0.11.0
```

---

## 许可证

MIT License

## 数据声明

本项目所用数据集（包括自采集数据和Ninapro公开数据集）仅用于学术研究和教学目的。
