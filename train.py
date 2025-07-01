import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
# from model import EEGTransformer
import model as md
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
data = np.load("preprocessed_data.npz")
# x_train, x_val, y_train, y_val = train_test_split(data["X"], data["y"], test_size=0.2, random_state=42)
# X, y = torch.tensor(data["X"], dtype=torch.float32).to(device), torch.tensor(data["y"], dtype=torch.long).to(device)
x_train = torch.tensor(data["x_train"], dtype=torch.float32).to(device)
y_train = torch.tensor(data["y_train"], dtype=torch.long).to(device)
x_val = torch.tensor(data["x_val"], dtype=torch.float32).to(device)
y_val = torch.tensor(data["y_val"], dtype=torch.long).to(device)
loader = DataLoader(TensorDataset(x_train, y_train), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=32, shuffle=False)

# model = md.EEGTransformer() 
model = md.EEGLSTM() 
model = model.to(device)  # 将模型移动到设备上

best_val_loss = float('inf')  # 初始化最优验证损失为正无穷
patience = 20  # 提前停止的耐心值
counter = 0

# optimizer = optim.Adam(model.parameters(), lr=1e-3)
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)  # 添加 L2 正则化
# scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.1)  # 学习率调度器
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=10
)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # 使用标签平滑
# criterion = nn.MSELoss()
losses = []
val_losses = []
val_accuracies = []  # 新增：用于记录每个epoch的验证准确率

def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            pred = model(xb)
            loss = criterion(pred, yb)
            total_loss += loss.item()
            _, predicted = torch.max(pred, 1)
            correct += (predicted == yb).sum().item()
            total += yb.size(0)
    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    return avg_loss, accuracy

# 训练轮次设置
for epoch in range(500):
    model.train()
    total_loss = 0
    for xb, yb in loader:
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪
        optimizer.step()
        total_loss += loss.item()
    avg_train_loss = total_loss / len(loader)
    avg_val_loss, val_acc = evaluate(model, val_loader, criterion)
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), 'best_model.pth')
        counter = 0
    else:
        counter += 1
        if counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break
    print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}, Val Acc={val_acc:.2%}")
    scheduler.step(avg_val_loss)
    losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    val_accuracies.append(val_acc)  # 记录准确率

torch.save(model.state_dict(), "EEGLSTM.pth")
print("Model saved.")

plt.figure(figsize=(10, 6))
plt.plot(range(1, len(losses) + 1), losses, label='Train Loss')
plt.plot(range(1, len(val_losses) + 1), val_losses, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training & Validation Loss Curve')
plt.legend()
plt.grid(True)

# 新增：准确率曲线
plt.twinx()  # 共享x轴，右侧y轴
plt.plot(range(1, len(val_accuracies) + 1), [v * 100 for v in val_accuracies], label='Val Accuracy', color='green')
plt.ylabel('Accuracy (%)')
plt.legend(loc='lower right')

plt.savefig('training_loss_curve.png')
plt.show()

# 假设y_true和y_pred是验证集的真实标签和预测标签
y_true = []
y_pred = []
model.eval()
with torch.no_grad():
    for xb, yb in val_loader:
        pred = model(xb)
        y_true.extend(yb.cpu().numpy())
        y_pred.extend(pred.argmax(dim=1).cpu().numpy())

cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap='Blues')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png')
plt.show()
