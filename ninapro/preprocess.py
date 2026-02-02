# import numpy as np

# from scipy.io import loadmat

# def loadwindow(path, win_size=400, step=200):
#     mat = loadmat(path)
#     emg = mat['emg']           # shape: (N, 13)
#     labels = mat['restimulus'].squeeze()  # shape: (N,)

#     X, y = [], []
#     for i in range(0, len(emg) - win_size, step):
#         seg = emg[i:i+win_size]
#         label = np.bincount(labels[i:i+win_size]).argmax()
#         if label != 0:  # 忽略静息状态
#             X.append(seg)
#             y.append(label - 1)  # 调整为从0开始

#     return np.array(X), np.array(y)
import numpy as np
from scipy.io import loadmat
from Advance import wavelet_denoise
from figure_draw import FigureDrawer
from scipy.signal import butter, lfilter, resample
import os
import pandas as pd
import json

def bandpass_filter(data, fs=250, low=1, high=40):
    b, a = butter(4, [low/fs/2, high/fs/2], btype='band')
    return lfilter(b, a, data)

def loadwindow_self(window_size, step_size, wavelet = 'db4', level = 0, persons = ["xmd", "cyb", "dxy"], data_dir = "./data/self_data/"):
    for PERSON in persons:

        DATA_ROOT_PRE = os.path.join(data_dir, PERSON) # 原始数据所在路径（16个动作文件夹）
        if not os.path.exists(DATA_ROOT_PRE):
            print(f"Data root {DATA_ROOT_PRE} does not exist. Please check the path.")
            raise FileNotFoundError(f"Data root {DATA_ROOT_PRE} does not exist.")

        with open("label.json") as f:
            label_map = json.load(f)

        X, X_wave, y = [], [], []
        for idx in range(30):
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
                # eeg_data = bandpass_filter(eeg_data)
                # 每通道z-score标准化
                eeg_data = (eeg_data - np.mean(eeg_data, axis=1, keepdims=True)) / (np.std(eeg_data, axis=1, keepdims=True) + 1e-8)

                # 肌电数据
                EMG_DATA_ROOT = os.path.join(DATA_ROOT_PRE,f"EMG{PERSON}",f"saved_files_{PERSON}_{idx+1}")
                emg_file = os.path.join(EMG_DATA_ROOT, f"{PERSON}_{idx+1}_{label_name}.csv")
                if not os.path.exists(emg_file) or os.path.getsize(emg_file) == 0:
                    continue
                df = pd.read_csv(emg_file, header=None)
                if df.shape[0] != 8: continue
                emg_data = df.to_numpy() # shape: (8, 80)
                # emg_data = bandpass_filter(emg_data)
                # 每通道z-score标准化
                emg_data = (emg_data - np.mean(emg_data, axis=1, keepdims=True)) / (np.std(emg_data, axis=1, keepdims=True) + 1e-8)

                # 合并脑电和肌电数据
                emg_resampled = resample(emg_data, eeg_data.shape[1], axis=1) # 肌电重采样
                eeg_resampled = resample(eeg_data, emg_data.shape[1], axis=1) # 肌电重采样
                # data = np.concatenate((emg_resampled, eeg_data), axis=0) # shape: (10, 2000)
                data = np.concatenate((emg_data, eeg_resampled), axis=0) # shape: (10, 80)

                for ch in range(data.shape[0]):
                    data[ch,:] = wavelet_denoise(data[ch, :], wavelet, level)

                # 滑窗处理
                for start in range(0, data.shape[1] - window_size + 1, step_size):
                    window = data[:, start:start + window_size]
                    X.append(window)
                    y.append(label_map[label_name])
                    
    # 样本形状展示
    X, y = np.array(X), np.array(y)
    X = X.transpose(0, 2, 1)           # [B, C, T]
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    return X, y
def loadwindow(mat_file, window_size=40, step_size=20,wavelet='db4', level=3):
    """
    读取DB1的.mat文件，滑动窗口划分样本
    
    参数：
    - mat_file: str, 文件路径
    - window_size: int, 窗口长度（时间点）
    - step_size: int, 窗口步长
    
    返回：
    - X: np.array, 形状 (样本数, 窗口长度, 10)
    - y: np.array, 形状 (样本数,)
    """

    mat = loadmat(mat_file)
    emg = mat['emg']          # (N, 10)
    labels = mat['restimulus'].squeeze()  # (N,)


    for ch in range(emg.shape[1]):
        emg[:, ch] = wavelet_denoise(emg[:, ch], wavelet, level)

    X, y = [], []
    for i in range(0, len(emg) - window_size, step_size):
        window = emg[i:i+window_size]
        label = np.bincount(labels[i:i+window_size]).argmax()
        if label != 0:  # 过滤静息状态
            X.append(window)
            y.append(label - 1)  # 标签从0开始编号

    fig = FigureDrawer()
    fig.visualize_emg_and_labels(np.array(emg), np.array(labels), num_channels=10)
    return np.array(X), np.array(y)
