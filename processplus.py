import os
import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter
from sklearn.preprocessing import StandardScaler
import json

WINDOW_SIZE = 500      # 滑窗长度（时间点）
STEP_SIZE = 250        # 滑窗步长
DATA_ROOT = "C:\\Users\\肖长屹Charlie\\Desktop\\EEG\\xcy-1"
OUTPUT_PATH = "preprocessed_data.npz"

with open("label.json") as f:
    label_map = json.load(f)

def bandpass_filter(data, fs=250, low=1, high=40):
    b, a = butter(4, [low/(fs/2), high/(fs/2)], btype='band')
    return lfilter(b, a, data)

X, y = [], []
for label_name in os.listdir(DATA_ROOT):
    # 从label.json中找到录入名称
    folder = os.path.join(DATA_ROOT, label_name) # folder 为文件夹路径
    
    if not os.path.isdir(folder):
        print("Error: Action information missing")
        continue 
    
    # 找到动作文件
    raw_file = os.path.join(folder, "rawData.csv")
    if not os.path.exists(raw_file):
        print(f"Missing rawData.xlsx in {folder}")
        continue

    print(f"Processing {label_name}...")
    df = pd.read_csv(raw_file)
    if df.shape[1] != 2:
        print(f"Unexpected column count in {raw_file}, skip")
        continue

    data = df.to_numpy().T  # (2, 2145)
    print(f"{label_name} raw data shape: {data.shape}")
    data = bandpass_filter(data)
    scaler = StandardScaler()
    data = scaler.fit_transform(data.T).T

    if data.shape[1] < WINDOW_SIZE:
        print(f"Data length {data.shape[1]} less than WINDOW_SIZE, skip {label_name}")
        continue

    for start in range(0, data.shape[1] - WINDOW_SIZE + 1, STEP_SIZE):
        segment = data[:, start:start + WINDOW_SIZE]
        X.append(segment)
        y.append(label_map[label_name])

print(f"Total samples collected: {len(X)}")
X, y = np.array(X), np.array(y)
np.savez(OUTPUT_PATH, X=X, y=y)
print(f"Saved {X.shape[0]} samples to {OUTPUT_PATH}")
