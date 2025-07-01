import torch
from model import EEGTransformer
import numpy as np
import socket, json

# 加载动作名
label_map = {v: k for k, v in json.load(open("label_map.json")).items()}

model = EEGTransformer()
model.load_state_dict(torch.load("eeg_transformer.pth"))
model.eval()

def send_prediction(label_id, prob):
    msg = json.dumps({
        "decoded": label_map[label_id],
        "confidence": float(prob)
    })
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect(("127.0.0.1", 12345))  # Unity 监听端口
        s.sendall(msg.encode())

# 推理一条样本并发送
data = np.load("preprocessed_data.npz")["X"][0]  # 第1条样本
x = torch.tensor(data[None], dtype=torch.float32)

with torch.no_grad():
    out = model(x)
    prob = torch.softmax(out, dim=1)
    label = prob.argmax().item()
    send_prediction(label, prob[0, label].item())
