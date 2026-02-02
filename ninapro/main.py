import torch
import torch.nn as nn 
import numpy as np
import os
from torch.utils.data import DataLoader, TensorDataset
from model import CNN_LSTM
from train import train
from evaluate import evaluate
from preprocess import loadwindow, loadwindow_self
from EarlyStop import EarlyStopping
import matplotlib.pyplot as plt
from figure_draw import FigureDrawer

def main():
    # 配置参数
    # mat_file = "D:\DB2_s1\DB2_s1\S1_E1_A1.mat"  
    mat_file = "./Data/S16_A1_E1.mat"  # 替换为实际的.mat文件路径
    window_size = 60
    step_size = 10
    batch_size = 128
    num_epochs = 1500
    patience = 100
    L2_rate = 1e-5
    lr = 1e-2

    # 1. 加载 + 滑动窗口划窗
    X, y = loadwindow(mat_file, window_size, step_size)
    # X, y = loadwindow_self(window_size, step_size, persons=["xmd", "cyb", "dxy"], data_dir="./data/self_data/")
    print(f"Loaded {X.shape[0]} samples. X shape = {X.shape}, y shape = {y.shape}")

    # 2. 拆分训练测试集（简单随机划分）
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. 构造 Dataset
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                             torch.tensor(y_train, dtype=torch.long))
    test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32),
                            torch.tensor(y_test, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    # 4. 模型训练
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    # num_classes = len(np.unique(y))
    model = CNN_LSTM(num_classes=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=L2_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=50)
    criterion = nn.CrossEntropyLoss()
    
    # 5. 加入早停
    early_stopper = EarlyStopping(patience=patience, delta=0.001)

    losses = []  # 记录每个epoch的loss
    accs = []    # 记录每个epoch的acc

    for epoch in range(1, num_epochs + 1):
        loss = train(model, train_loader, optimizer, criterion, device)
        losses.append(loss)  # 记录loss

        acc, cm = evaluate(model, test_loader, device)
        scheduler.step(acc)
        accs.append(acc)     # 记录acc
        print(f"Epoch {epoch:2d}: Loss = {loss:.4f}, Test Acc = {acc*100:.2f}%")
        
        # 早停检验阶段
        early_stopper.step(acc, model)
        if early_stopper.early_stop:
            print(f"Early stopping at epoch {epoch}. Best Test Acc = {early_stopper.best_acc*100:.2f}%")
            break

    torch.save(model.state_dict(), './model/cnn_lstm_db1.pth')
    print("✅ 模型已保存为 cnn_lstm_db1.pth")

    drawer = FigureDrawer()
    drawer.draw_loss_acc_curve(losses, accs) #绘制loss和acc曲线
    drawer.visualize_confusion_matrix(cm)

if __name__ == "__main__":
    main()