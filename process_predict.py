import os
import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter, resample
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import json

PERSON = "xtj"  # 参与者编号
WINDOW_SIZE = 40      # 滑窗长度（时间点）
STEP_SIZE = 10        # 滑窗步长
# DATA_ROOT = "C:\\Users\\肖长屹Charlie\\Desktop\\EEG\\xcy-1"   # 原始数据所在路径（16个动作文件夹）
DATA_ROOT_PRE = f"D:\\desktop\\Mini-Semester\\EEGECG\\EEG-LSTM\\{PERSON}"   # 原始数据所在路径（16个动作文件夹）
OUTPUT_PATH = "preprocessed_predict_data.npz"

with open("label.json") as f:
    label_map = json.load(f)

def bandpass_filter(data, fs=250, low=1, high=40):
    b, a = butter(4, [low/fs/2, high/fs/2], btype='band')
    return lfilter(b, a, data)

X, y = [], []
for idx in range(25,30):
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
        if not os.path.exists(emg_file) or os.path.getsize(emg_file) == 0:
            continue
        df = pd.read_csv(emg_file, header=None)
        if df.shape[0] != 8: continue
        emg_data = df.to_numpy() # shape: (8, 80)
        # emg_data = bandpass_filter(emg_data)
        scaler = StandardScaler()
        # scaler = MinMaxScaler()
        emg_data = scaler.fit_transform(emg_data.T).T

        # 合并脑电和肌电数据
        emg_resampled = resample(emg_data, eeg_data.shape[1], axis=1) # 肌电重采样
        eeg_resampled = resample(eeg_data, emg_data.shape[1], axis=1) # 肌电重采样
        # data = np.concatenate((emg_resampled, eeg_data), axis=0) # shape: (10, 80)
        data = np.concatenate((emg_data, eeg_resampled), axis=0) # shape: (10, 80)
        # data = np.vstack((eeg_data, emg_resampled))

        # 滑窗处理
        for start in range(0, data.shape[1] - WINDOW_SIZE + 1, STEP_SIZE):
            segment = data[:, start:start + WINDOW_SIZE]
            X.append(segment)
            y.append(label_map[label_name])
        # for start in range(0, emg_resampled.shape[1] - WINDOW_SIZE + 1, STEP_SIZE):
        #     segment = emg_resampled[:, start:start + WINDOW_SIZE]
        #     X.append(segment)
        #     y.append(label_map[label_name])
        # X.append(eeg_resampled)
        # y.append(label_map[label_name])
        # X.append(emg_data)
        # y.append(label_map[label_name])
    

# PERSON = "cyb"  # 参与者编号
# # DATA_ROOT = "C:\\Users\\肖长屹Charlie\\Desktop\\EEG\\xcy-1"   # 原始数据所在路径（16个动作文件夹）
# DATA_ROOT_PRE = f"D:\\desktop\\Mini-Semester\\EEGECG\\EEG-LSTM\\{PERSON}"   # 原始数据所在路径（16个动作文件夹）
# idx = 0
# for idx in range(28,29):
#     # 脑电数据
#     EEG_DATA_ROOT = os.path.join(DATA_ROOT_PRE,f"EEG{PERSON}",f"{PERSON}-{idx+1}")
#     for label_name in os.listdir(EEG_DATA_ROOT):
#         folder = os.path.join(EEG_DATA_ROOT, label_name)
#         raw_file = os.path.join(folder, "rawData.csv")
#         if not os.path.exists(raw_file): continue
#         df = pd.read_csv(raw_file)
#         if df.shape[1] != 2: continue

#         eeg_data = df.to_numpy().T  # shape: (2, 2145)
#         scaler = StandardScaler()
#         # scaler = MinMaxScaler()
#         eeg_data = scaler.fit_transform(eeg_data.T).T

#         # 肌电数据
#         EMG_DATA_ROOT = os.path.join(DATA_ROOT_PRE,f"EMG{PERSON}",f"saved_files_{PERSON}_{idx+1}")
#         emg_file = os.path.join(EMG_DATA_ROOT, f"{PERSON}_{idx+1}_{label_name}.csv")
#         df = pd.read_csv(emg_file, header=None)
#         if df.shape[0] != 8: continue
#         emg_data = df.to_numpy() # shape: (8, 80)
#         scaler = StandardScaler()
#         # scaler = MinMaxScaler()
#         emg_data = scaler.fit_transform(emg_data.T).T

#         # 合并脑电和肌电数据

#         eeg_resampled = resample(eeg_data, emg_data.shape[1], axis=1) # 肌电重采样
#         data = np.concatenate((emg_data, eeg_resampled), axis=0) # shape: (10, 80)

#         for start in range(0, data.shape[1] - WINDOW_SIZE + 1, STEP_SIZE):
#             segment = data[:, start:start + WINDOW_SIZE]
#             X.append(segment)
#             y.append(label_map[label_name])

#         # X.append(emg_data)
#         # y.append(label_map[label_name])
    
# PERSON = "dxy"  # 参与者编号
# DATA_ROOT_PRE = f"D:\\desktop\\Mini-Semester\\EEGECG\\EEG-LSTM\\{PERSON}"   # 原始数据所在路径（16个动作文件夹）
# idx = 0
# for idx in range(29,30):
#     if idx == 5: continue  # dxy的第6组EMG数据缺失
#     # 脑电数据
#     EEG_DATA_ROOT = os.path.join(DATA_ROOT_PRE,f"EEG{PERSON}",f"{PERSON}-{idx+1}")
#     for label_name in os.listdir(EEG_DATA_ROOT):
#         folder = os.path.join(EEG_DATA_ROOT, label_name)
#         raw_file = os.path.join(folder, "rawData.csv")
#         if not os.path.exists(raw_file): continue
#         df = pd.read_csv(raw_file)
#         if df.shape[1] != 2: continue

#         eeg_data = df.to_numpy().T  # shape: (2, 2145)
#         scaler = StandardScaler()
#         # scaler = MinMaxScaler()
#         eeg_data = scaler.fit_transform(eeg_data.T).T

#         # 肌电数据
#         EMG_DATA_ROOT = os.path.join(DATA_ROOT_PRE,f"EMG{PERSON}",f"saved_files_{PERSON}_{idx+1}")
#         emg_file = os.path.join(EMG_DATA_ROOT, f"{PERSON}_{idx+1}_{label_name}.csv")
#         df = pd.read_csv(emg_file, header=None)
#         if df.shape[0] != 8: continue
#         emg_data = df.to_numpy() # shape: (8, 80)
#         scaler = StandardScaler()
#         # scaler = MinMaxScaler()
#         emg_data = scaler.fit_transform(emg_data.T).T

#         eeg_resampled = resample(eeg_data, emg_data.shape[1], axis=1) # 肌电重采样
#         data = np.concatenate((emg_data, eeg_resampled), axis=0) # shape: (10, 80)

#         for start in range(0, data.shape[1] - WINDOW_SIZE + 1, STEP_SIZE):
#             segment = data[:, start:start + WINDOW_SIZE]
#             X.append(segment)
#             y.append(label_map[label_name])

#         # X.append(emg_data)
#         # y.append(label_map[label_name])
X, y = np.array(X), np.array(y)
np.savez(OUTPUT_PATH, X=X, y=y)
print(f"Saved {X.shape[0]} samples to {OUTPUT_PATH}")
print(f"X shape: {X.shape}")