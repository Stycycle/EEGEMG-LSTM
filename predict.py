import torch
import model as md
import numpy as np
import socket, json
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from torch import nn

# 加载动作名
label_map = {v: k for k, v in json.load(open("label.json")).items()}

# model = md.EEGTransformer()
model = md.EEGLSTM()
# model.load_state_dict(torch.load("eeg_transformer.pth"))
# model.load_state_dict(torch.load("EEGLSTM.pth"))
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# def send_prediction(label_id, prob):
#     msg = json.dumps({
#         "decoded": label_map[label_id],
#         "confidence": float(prob)
#     })
#     with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
#         s.connect(("127.0.0.1", 12345))  # Unity 监听端口
#         s.sendall(msg.encode())

# # 推理一条样本并发送
# data = np.load("preprocessed_data.npz")["X"][0]  # 第1条样本
# x = torch.tensor(data[None], dtype=torch.float32)

# with torch.no_grad():
#     out = model(x)
#     prob = torch.softmax(out, dim=1)
#     label = prob.argmax().item()
#     send_prediction(label, prob[0, label].item())

# 加载预处理数据
data = np.load("preprocessed_data.npz")
# data = np.load("preprocessed_predict_data.npz")
# X = data["X"]
# y_true = data["y"]
criterion = nn.CrossEntropyLoss()

correct_count = 0
total_count = 0
total_loss = 0

all_preds = []
all_labels = []

# x_train, X, y_train, y_true = train_test_split(data["X"], data["y"], test_size=0.2, random_state=42)
X = data["x_val"]
y_true = data["y_val"]
dataset = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y_true, dtype=torch.long))
loader = DataLoader(dataset, batch_size=64)
with torch.no_grad():
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        out = model(xb)
        loss = criterion(out, yb)
        total_loss += loss.item() * xb.size(0)  # 累加总损失
        prob = torch.softmax(out, dim=1)
        label_pred = prob.argmax(dim=1)  # shape: (batch_size,)
        # 统计准确率
        correct_count += (label_pred == yb).sum().item()
        total_count += xb.size(0)
        all_preds.extend(label_pred.cpu().numpy())
        all_labels.extend(yb.cpu().numpy())
        # 打印错误样本
        for idx in range(xb.size(0)):
            if label_pred[idx] != yb[idx]:
                print(f"Sample {total_count - xb.size(0) + idx + 1}: Predicted - {label_map[label_pred[idx].item()]}, True - {label_map[yb[idx].item()]}")

print(f"Loss = {total_loss/total_count:.4f}")
# 计算准确率
accuracy = correct_count / total_count
print(f"Accuracy: {accuracy * 100:.2f}%")