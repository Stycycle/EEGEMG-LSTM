import os
import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter, resample
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import json
import matplotlib.pyplot as plt

# PERSON = "xtj"  # 参与者编号
# WINDOW_SIZE = 40      # 滑窗长度（时间点）
# STEP_SIZE = 10        # 滑窗步长
# # DATA_ROOT = "C:\\Users\\肖长屹Charlie\\Desktop\\EEG\\xcy-1"   # 原始数据所在路径（16个动作文件夹）
# DATA_ROOT_PRE = f"D:\\desktop\\Mini-Semester\\EEGECG\\EEG-LSTM\\{PERSON}"   # 原始数据所在路径（16个动作文件夹）
# OUTPUT_PATH = "preprocessed_data.npz"

# with open("label.json") as f:
#     label_map = json.load(f)

# def bandpass_filter(data, fs=250, low=1, high=40):
#     b, a = butter(4, [low/fs*2, high/fs*2], btype='band')
#     return lfilter(b, a, data)

# X, y = [], []
# for idx in range(25):
#     # 脑电数据
#     EEG_DATA_ROOT = os.path.join(DATA_ROOT_PRE,f"EEG{PERSON}",f"{PERSON}-{idx+1}")
#     for label_name in os.listdir(EEG_DATA_ROOT):
#         folder = os.path.join(EEG_DATA_ROOT, label_name)
#         raw_file = os.path.join(folder, "rawData.csv")
#         if not os.path.exists(raw_file): continue
#         df = pd.read_csv(raw_file)
#         if df.shape[1] != 2: continue

#         eeg_data = df.to_numpy().T  # shape: (2, 2145)
#         # eeg_data = bandpass_filter(eeg_data)
#         scaler = StandardScaler()
#         # scaler = MinMaxScaler()
#         eeg_data = scaler.fit_transform(eeg_data.T).T

#         # 肌电数据
#         EMG_DATA_ROOT = os.path.join(DATA_ROOT_PRE,f"EMG{PERSON}",f"saved_files_{PERSON}_{idx+1}")
#         emg_file = os.path.join(EMG_DATA_ROOT, f"{PERSON}_{idx+1}_{label_name}.csv")
#         if not os.path.exists(emg_file) or os.path.getsize(emg_file) == 0:
#             continue
#         df = pd.read_csv(emg_file, header=None)
#         if df.shape[0] != 8: continue
#         emg_data = df.to_numpy() # shape: (8, 80)
#         # emg_data = bandpass_filter(emg_data)
#         scaler = StandardScaler()
#         # scaler = MinMaxScaler()
#         emg_data = scaler.fit_transform(emg_data.T).T

#         # 合并脑电和肌电数据
#         # emg_resampled = resample(emg_data, eeg_data.shape[1], axis=1) # 肌电重采样
#         eeg_resampled = resample(eeg_data, emg_data.shape[1], axis=1) # 肌电重采样
#         data = np.concatenate((emg_data, eeg_resampled), axis=0) # shape: (10, 80)
#         # data = np.vstack((eeg_data, emg_resampled))

#         # 滑窗处理
#         # for start in range(0, data.shape[1] - WINDOW_SIZE + 1, STEP_SIZE):
#         #     segment = data[:, start:start + WINDOW_SIZE]
#         #     X.append(segment)
#         #     y.append(label_map[label_name])
#         for start in range(0, data.shape[1] - WINDOW_SIZE + 1, STEP_SIZE):
#             segment = data[:, start:start + WINDOW_SIZE]
#             X.append(segment)
#             y.append(label_map[label_name])
#         # X.append(eeg_resampled)
#         # y.append(label_map[label_name])
#         # X.append(emg_data)
#         # y.append(label_map[label_name])
    
PERSON = "xmd"  # 参与者编号
WINDOW_SIZE = 40      # 滑窗长度（时间点）
STEP_SIZE = 10        # 滑窗步长
# DATA_ROOT = "C:\\Users\\肖长屹Charlie\\Desktop\\EEG\\xcy-1"   # 原始数据所在路径（16个动作文件夹）
DATA_ROOT_PRE = f"D:\\desktop\\Mini-Semester\\EEGECG\\EEG-LSTM\\{PERSON}"   # 原始数据所在路径（16个动作文件夹）
OUTPUT_PATH = "preprocessed_data.npz"

with open("label.json") as f:
    label_map = json.load(f)

def bandpass_filter(data, fs=250, low=1, high=40):
    b, a = butter(4, [low/fs/2, high/fs/2], btype='band')
    return lfilter(b, a, data)

def clean_eeg(data):
    """简单清洗除NaN、异常值(如绝对值大于阈值)"""
    data = np.nan_to_num(data)  # 替换NaN为0
    data[np.abs(data) > 500] = 0  # 绝对值大于500的点置0（可根据实际情况调整）
    return data 

X, y = [], []
# 在主循环前定义标志，避免重复画图
raw_eeg_plotted = False
raw_emg_plotted = False
for idx in range(21):
    # 脑电数据
    EEG_DATA_ROOT = os.path.join(DATA_ROOT_PRE,f"EEG{PERSON}",f"{PERSON}-{idx+1}")
    for label_name in os.listdir(EEG_DATA_ROOT):
        if label_name not in label_map: continue
        folder = os.path.join(EEG_DATA_ROOT, label_name)
        raw_file = os.path.join(folder, "rawData.csv")
        if not os.path.exists(raw_file): continue
        df = pd.read_csv(raw_file)
        if df.shape[1] != 2: continue

        eeg_data = df.to_numpy().T  # shape: (2, 2145)
        eeg_data = bandpass_filter(eeg_data)
        scaler = StandardScaler()
        # scaler = MinMaxScaler()
        eeg_data = scaler.fit_transform(eeg_data.T).T
        if raw_eeg_plotted and not os.path.exists('norm_eeg_channel1.png'):
            # 画标准化后EEG
            plt.figure(figsize=(10, 4))
            plt.plot(eeg_data[0], label='Normalized EEG Channel 1')
            plt.title('Normalized EEG Channel 1')
            plt.xlabel('Time')
            plt.ylabel('Amplitude')
            plt.tight_layout()
            plt.savefig('norm_eeg_channel1.png', dpi=300, bbox_inches='tight')
            plt.close()
        if not raw_eeg_plotted:
            # 画原始EEG
            raw_eeg = df.to_numpy().T
            plt.figure(figsize=(10, 4))
            plt.plot(raw_eeg[0], label='Raw EEG Channel 1')
            plt.title('Raw EEG Channel 1')
            plt.xlabel('Time')
            plt.ylabel('Amplitude')
            plt.tight_layout()
            plt.savefig('raw_eeg_channel1.png', dpi=300, bbox_inches='tight')
            plt.close()
            raw_eeg_plotted = True

        # 肌电数据
        EMG_DATA_ROOT = os.path.join(DATA_ROOT_PRE,f"EMG{PERSON}",f"saved_files_{PERSON}_{idx+1}")
        emg_file = os.path.join(EMG_DATA_ROOT, f"{PERSON}_{idx+1}_{label_name}.csv")
        df = pd.read_csv(emg_file, header=None)
        if df.shape[0] != 8: continue
        emg_data = df.to_numpy() # shape: (8, 80)
        # emg_data = bandpass_filter(emg_data)
        scaler = StandardScaler()
        # scaler = MinMaxScaler()
        emg_data = scaler.fit_transform(emg_data.T).T
        if raw_emg_plotted and not os.path.exists('norm_emg_channel1.png'):
            plt.figure(figsize=(10, 4))
            plt.plot(emg_data[0], label='Normalized EMG Channel 1')
            plt.title('Normalized EMG Channel 1')
            plt.xlabel('Time')
            plt.ylabel('Amplitude')
            plt.tight_layout()
            plt.savefig('norm_emg_channel1.png', dpi=300, bbox_inches='tight')
            plt.close()
        if not raw_emg_plotted:
            raw_emg = pd.read_csv(emg_file, header=None).to_numpy()
            plt.figure(figsize=(10, 4))
            plt.plot(raw_emg[0], label='Raw EMG Channel 1')
            plt.title('Raw EMG Channel 1')
            plt.xlabel('Time')
            plt.ylabel('Amplitude')
            plt.tight_layout()
            plt.savefig('raw_emg_channel1.png', dpi=300, bbox_inches='tight')
            plt.close()
            raw_emg_plotted = True

        # 合并脑电和肌电数据
        emg_resampled = resample(emg_data, eeg_data.shape[1], axis=1) # 肌电重采样
        eeg_resampled = resample(eeg_data, emg_data.shape[1], axis=1) # 肌电重采样
        # data = np.concatenate((emg_resampled, eeg_data), axis=0) # shape: (10, 80)
        data = np.concatenate((emg_data, eeg_resampled), axis=0) # shape: (10, 80)
        # data = np.vstack((eeg_data, emg_resampled))

        # 滑窗处理
        # for start in range(0, data.shape[1] - WINDOW_SIZE + 1, STEP_SIZE):
        #     segment = data[:, start:start + WINDOW_SIZE]
        #     X.append(segment)
        #     y.append(label_map[label_name])
        for start in range(0, data.shape[1] - WINDOW_SIZE + 1, STEP_SIZE):
            segment = data[:, start:start + WINDOW_SIZE]
            X.append(segment)
            y.append(label_map[label_name])
        # X.append(eeg_resampled)
        # y.append(label_map[label_name])
        # X.append(emg_data)
        # y.append(label_map[label_name])

PERSON = "cyb"  # 参与者编号
# DATA_ROOT = "C:\\Users\\肖长屹Charlie\\Desktop\\EEG\\xcy-1"   # 原始数据所在路径（16个动作文件夹）
DATA_ROOT_PRE = f"D:\\desktop\\Mini-Semester\\EEGECG\\EEG-LSTM\\{PERSON}"   # 原始数据所在路径（16个动作文件夹）
idx = 0
for idx in range(30):
    # 脑电数据
    EEG_DATA_ROOT = os.path.join(DATA_ROOT_PRE,f"EEG{PERSON}",f"{PERSON}-{idx+1}")
    for label_name in os.listdir(EEG_DATA_ROOT):
        folder = os.path.join(EEG_DATA_ROOT, label_name)
        raw_file = os.path.join(folder, "rawData.csv")
        if not os.path.exists(raw_file): continue
        df = pd.read_csv(raw_file)
        if df.shape[1] != 2: continue

        eeg_data = df.to_numpy().T  # shape: (2, 2145)
        eeg_data = bandpass_filter(eeg_data)
        scaler = StandardScaler()
        # scaler = MinMaxScaler()
        eeg_data = scaler.fit_transform(eeg_data.T).T

        # 肌电数据
        EMG_DATA_ROOT = os.path.join(DATA_ROOT_PRE,f"EMG{PERSON}",f"saved_files_{PERSON}_{idx+1}")
        emg_file = os.path.join(EMG_DATA_ROOT, f"{PERSON}_{idx+1}_{label_name}.csv")
        if not os.path.exists(emg_file) or os.path.getsize(emg_file) == 0: continue
        df = pd.read_csv(emg_file, header=None)
        if df.shape[0] != 8: continue
        emg_data = df.to_numpy() # shape: (8, 80)
        scaler = StandardScaler()
        # scaler = MinMaxScaler()
        emg_data = scaler.fit_transform(emg_data.T).T

        # 合并脑电和肌电数据

        emg_resampled = resample(emg_data, eeg_data.shape[1], axis=1) # 肌电重采样
        eeg_resampled = resample(eeg_data, emg_data.shape[1], axis=1) # 肌电重采样
        # data = np.concatenate((emg_resampled, eeg_data), axis=0) # shape: (10, 80)
        data = np.concatenate((emg_data, eeg_resampled), axis=0) # shape: (10, 80)

        for start in range(0, data.shape[1] - WINDOW_SIZE + 1, STEP_SIZE):
            segment = data[:, start:start + WINDOW_SIZE]
            X.append(segment)
            y.append(label_map[label_name])

        # X.append(emg_data)
        # y.append(label_map[label_name])
    
PERSON = "dxy"  # 参与者编号
DATA_ROOT_PRE = f"D:\\desktop\\Mini-Semester\\EEGECG\\EEG-LSTM\\{PERSON}"   # 原始数据所在路径（16个动作文件夹）
idx = 0
for idx in range(30):
    # 脑电数据
    EEG_DATA_ROOT = os.path.join(DATA_ROOT_PRE,f"EEG{PERSON}",f"{PERSON}-{idx+1}")
    for label_name in os.listdir(EEG_DATA_ROOT):
        folder = os.path.join(EEG_DATA_ROOT, label_name)
        raw_file = os.path.join(folder, "rawData.csv")
        if not os.path.exists(raw_file): continue
        df = pd.read_csv(raw_file)
        if df.shape[1] != 2: continue

        eeg_data = df.to_numpy().T  # shape: (2, 2145)
        eeg_data = bandpass_filter(eeg_data)
        scaler = StandardScaler()
        # scaler = MinMaxScaler()
        eeg_data = scaler.fit_transform(eeg_data.T).T

        # 肌电数据
        EMG_DATA_ROOT = os.path.join(DATA_ROOT_PRE,f"EMG{PERSON}",f"saved_files_{PERSON}_{idx+1}")
        emg_file = os.path.join(EMG_DATA_ROOT, f"{PERSON}_{idx+1}_{label_name}.csv")
        if not os.path.exists(emg_file) or os.path.getsize(emg_file) == 0: continue
        df = pd.read_csv(emg_file, header=None)
        if df.shape[0] != 8: continue
        emg_data = df.to_numpy() # shape: (8, 80)
        scaler = StandardScaler()
        # scaler = MinMaxScaler()
        emg_data = scaler.fit_transform(emg_data.T).T

        emg_resampled = resample(emg_data, eeg_data.shape[1], axis=1) # 肌电重采样
        eeg_resampled = resample(eeg_data, emg_data.shape[1], axis=1) # 脑电重采样
        # data = np.concatenate((emg_resampled, eeg_data), axis=0) # shape: (10, 80)
        data = np.concatenate((emg_data, eeg_resampled), axis=0) # shape: (10, 80)

        for start in range(0, data.shape[1] - WINDOW_SIZE + 1, STEP_SIZE):
            segment = data[:, start:start + WINDOW_SIZE]
            X.append(segment)
            y.append(label_map[label_name])

        # X.append(emg_data)
        # y.append(label_map[label_name])
X, y = np.array(X), np.array(y)
x_train, x_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
# np.savez(OUTPUT_PATH, X=X, y=y)
# print(f"Saved {X.shape[0]} samples to {OUTPUT_PATH}")
# print(f"X shape: {X.shape}")
np.savez(OUTPUT_PATH, x_train=x_train, y_train=y_train, x_val=x_val, y_val=y_val)
print(f"Saved {x_train.shape[0]} train samples to {OUTPUT_PATH}")
print(f"Saved {x_val.shape[0]} evaluate samples to {OUTPUT_PATH}")

# 类别分布统计
unique, counts = np.unique(y, return_counts=True)
plt.figure(figsize=(8, 4))
plt.bar(unique, counts, tick_label=[str(u) for u in unique])
plt.xlabel('Class Label')
plt.ylabel('Sample Count')
plt.title('Total Class Distribution')
plt.grid(axis='y')
plt.tight_layout()
plt.savefig('total_class_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 训练集和验证集类别分布
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for i, (labels, name) in enumerate(zip([y_train, y_val], ['Train', 'Validation'])):
    uniq, cnt = np.unique(labels, return_counts=True)
    axs[i].bar(uniq, cnt, tick_label=[str(u) for u in uniq])
    axs[i].set_xlabel('Class Label')
    axs[i].set_ylabel('Sample Count')
    axs[i].set_title(f'{name} Set Class Distribution')
    axs[i].grid(axis='y')
plt.tight_layout()
plt.savefig('train_val_class_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 样本形状展示
print(f"x_train shape: {x_train.shape}")
print(f"x_val shape: {x_val.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_val shape: {y_val.shape}")

# 可视化一个样本的信号（如第一个样本的所有通道）
plt.figure(figsize=(10, 6))
for i in range(x_train.shape[1]):
    plt.plot(x_train[0, i], label=f'Channel {i+1}')
plt.title('First Training Sample (All Channels)')
plt.xlabel('Time')
plt.ylabel('Normalized Value')
plt.legend()
plt.tight_layout()
plt.savefig('first_train_sample_channels.png', dpi=300, bbox_inches='tight')
plt.show()