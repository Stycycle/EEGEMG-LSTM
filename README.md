# EEG-LSTM 脑电肌电信号分类项目

## 项目简介

本项目是一个基于深度学习的脑电图(EEG)和肌电图(EMG)信号分类系统，用于识别16种不同的手势动作。项目采用LSTM神经网络架构，实现对多模态生理信号的智能分析和分类。

## 数据集说明

### 数据来源
- **参与者**: 4名被试者 (xmd, cyb, dxy, xtj)
- **信号类型**: 
  - EEG脑电信号 (2通道，250Hz采样)
  - EMG肌电信号 (8通道，80个时间点)
- **动作类别**: 16类手势动作
  - 数字手势: 0-9 (10类)
  - 方向手势: ok, down, left, right (4类)  
  - 其他手势: wj, wq (2类)

### 数据特征
- **输入维度**: 10通道 × 80时间步
- **数据预处理**: 带通滤波、标准化、滑窗分割、多模态融合
- **滑窗参数**: 窗口大小40，步长10

## 项目结构

```
EEG-LSTM/
├── cyb/                    # 参与者cyb数据 (30个会话)
│   ├── EEGcyb/            # EEG脑电数据
│   │   ├── cyb-1/         # 第1次会话
│   │   ├── cyb-2/         # 第2次会话
│   │   └── ...            # 其他会话
│   └── EMGcyb/            # EMG肌电数据
│       ├── saved_files_cyb_1/
│       ├── saved_files_cyb_2/
│       └── ...
├── dxy/                    # 参与者dxy数据 (30个会话)
│   ├── EEGdxy/            # EEG脑电数据
│   └── EMGdxy/            # EMG肌电数据
├── xmd/                    # 参与者xmd数据 (21个会话)
│   ├── EEGxmd/            # EEG脑电数据
│   └── EMGxmd/            # EMG肌电数据
├── xtj/                    # 参与者xtj数据
│   ├── EEGxtj/            # EEG脑电数据
│   └── EMGxtj/            # EMG肌电数据
├── xcy-1/                  # 参与者xcy数据 (16个手势样本)
│   ├── 0/                 # 数字手势0
│   │   ├── featureData.csv
│   │   └── rawData.csv
│   ├── 1/                 # 数字手势1
│   ├── .../               # 其他数字手势
│   ├── ok/                # OK手势
│   ├── down/              # 向下手势
│   ├── left/              # 向左手势
│   ├── right/             # 向右手势
│   ├── wj/                # 特殊手势wj
│   └── wq/                # 特殊手势wq
├── model.py                # LSTM神经网络模型定义
├── process.py              # 数据预处理脚本
├── train.py                # 模型训练脚本
├── predict.py              # 预测和评估脚本
├── communication.py        # 通信接口
├── config.json             # 配置文件
├── label.json              # 标签映射
├── requirements.txt        # 依赖包列表
├── preprocessed_data.npz   # 预处理后的数据
├── best_model.pth          # 最佳模型权重
├── EEGLSTM.pth            # 最终模型权重
├── training_loss_curve.png # 训练损失曲线
└── README.md               # 项目说明
```

## 模型架构

### EEGLSTM模型
- **卷积层**：10→32→64，2层
- **LSTM层**: 128隐藏单元，2层
- **Dropout**: LSTM设置0.4的dropout率防止过拟合
- **分类器**: 
  - 全连接层 (128→64)
  - 批归一化层
  - Tanh激活函数
  - Dropout层 (0.5)
  - 输出层 (64→16类)
- **特征聚合**: 时间维度平均池化

## 核心技术

### 数据预处理流程
```python
# 1. 带通滤波 (1-40Hz)
eeg_data = bandpass_filter(eeg_data, fs=250, low=1, high=40)

# 2. 标准化处理
scaler = StandardScaler()
eeg_data = scaler.fit_transform(eeg_data.T).T
emg_data = scaler.fit_transform(emg_data.T).T

# 3. 多模态信号融合
eeg_resampled = resample(eeg_data, emg_data.shape[1], axis=1)
data = np.concatenate((emg_data, eeg_resampled), axis=0)  # (10, 80)

# 4. 滑窗分割
for start in range(0, data.shape[1] - WINDOW_SIZE + 1, STEP_SIZE):
    segment = data[:, start:start + WINDOW_SIZE]  # (10, 40)
```

### 训练优化策略
- **AdamW优化器**: 学习率1e-3，权重衰减1e-2
- **学习率调度**: ReduceLROnPlateau自适应调整
- **早停机制**: 耐心值20轮，防止过拟合
- **标签平滑**: 0.1的平滑系数提升泛化能力
- **梯度裁剪**: 最大范数1.0，稳定训练

## 使用方法

### 1. 环境配置
```bash
# 使用requirements.txt安装所有依赖
pip install -r requirements.txt

# 或者手动安装主要依赖
pip install torch torchvision
pip install scikit-learn pandas numpy
pip install matplotlib scipy
```

### 2. 数据预处理
```bash
python process.py
```
生成预处理后的数据文件 `preprocessed_data.npz`，包含训练集和验证集。

### 3. 模型训练
```bash
python train.py
```
训练过程包括：
- 500轮最大训练轮次
- 实时监控训练和验证损失
- 自动保存最佳模型权重
- 生成训练损失曲线图

### 4. 模型评估
```bash
python predict.py
```
输出验证集上的准确率和详细的错误分析。

## 性能表现

### 模型性能
- **验证准确率**: 80-85%
- **模型参数量**: ~50K
- **训练收敛**: 通常在100-200轮内收敛

### 分类性能分析
- **数字手势 (0-9)**: 识别率较高，特征明显
- **方向手势 (ok, down, left, right)**: 识别率中等，存在一定混淆
- **特殊手势 (wj, wq)**: 识别率相对较低，样本数量较少

## 技术特色

### 1. 多模态信号融合
- **EEG脑电信号**: 捕获大脑运动意图和认知状态
- **EMG肌电信号**: 直接反映肌肉活动和动作执行
- **时间同步**: 通过重采样实现两种信号的时间对齐
- **特征互补**: 意图识别与动作执行的完美结合

### 2. 深度学习优化
- **LSTM**: 同时利用过去和未来的时序信息
- **时间池化**: 平均池化相比最后时间步更稳定
- **正则化组合**: Dropout + BatchNorm + LayerNorm + L2正则化
- **自适应学习**: 动态调整学习率和早停机制

### 3. 数据处理创新
- **带通滤波**: 去除工频干扰和高频噪声
- **滑窗技术**: 增加样本数量，提升模型泛化能力
- **标准化**: 消除不同通道间的幅度差异
- **可视化分析**: 生成原始和处理后的信号对比图

## 配置参数

主要参数在 `config.json` 中配置：

### 模型参数
- `input_channels`: 10 (8个EMG + 2个EEG)
- `hidden_size`: 128
- `num_layers`: 2
- `num_classes`: 16

### 训练参数
- `learning_rate`: 0.001
- `batch_size`: 32
- `weight_decay`: 0.01
- `max_epochs`: 500
- `patience`: 20

### 数据参数
- `window_size`: 40
- `step_size`: 10
- `test_size`: 0.2

## 文件说明

### 核心文件
- **model.py**: 定义EEGLSTM神经网络架构
- **process.py**: 多被试数据预处理和特征提取
- **train.py**: 模型训练主程序，包含完整的训练循环
- **predict.py**: 模型评估和预测，输出详细性能分析

### 数据文件
- **label.json**: 16个手势类别的标签映射
- **preprocessed_data.npz**: 预处理后的训练和验证数据
- **best_model.pth**: 验证性能最佳的模型权重
- **training_loss_curve.png**: 训练过程可视化

## 应用场景

- **脑机接口**: 辅助残疾人士控制外部设备
- **康复医学**: 评估和训练运动功能恢复
- **人机交互**: 自然手势控制智能设备
- **虚拟现实**: 沉浸式手势交互体验
- **医疗诊断**: 神经肌肉疾病的辅助诊断

## 未来改进方向

1. **数据增强**: 实现噪声注入、时间扭曲等数据增强技术
2. **实时系统**: 优化模型结构用于在线实时识别
3. **跨用户泛化**: 提升模型对不同用户的适应性
4. **更多手势**: 扩展到更复杂和更多类别的动作识别
5. **模型压缩**: 减少参数量用于移动端部署

## 贡献与支持

本项目用于学术研究和教学目的，欢迎提出改进建议和技术交流。

## 数据声明

本项目所用数据集为实验采集数据，仅用于学术研究和教学目的。由于采集条件、样本数量等限制，**数据集的准确性和完整性尚无法完全保证**，相关实验结果仅供参考。如需在实际应用或进一步研究中使用，请自行评估数据质量和适用性。

## 许可证

MIT License
