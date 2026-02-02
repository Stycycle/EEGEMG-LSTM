"""
EEG-LSTM 训练、验证和测试主程序
整合训练、验证（早停）和测试评估的完整流程
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import model as md
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from datetime import datetime


def load_config(config_path='config.json'):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_data(data_path='preprocessed_data.npz', test_split=0.1, random_state=42):
    """
    加载数据并划分为训练集、验证集和测试集
    如果已有train/val，则从val中分出一部分作为test
    """
    data = np.load(data_path)
    
    if 'x_train' in data and 'x_val' in data:
        # 已有train/val划分，从val中分出test
        x_train = data['x_train']
        y_train = data['y_train']
        x_val = data['x_val']
        y_val = data['y_val']
        
        # 从val中分出一部分作为test
        x_val, x_test, y_val, y_test = train_test_split(
            x_val, y_val, test_size=test_split, random_state=random_state, stratify=y_val
        )
    else:
        # 整体划分
        X, y = data['X'], data['y']
        x_train, x_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=random_state, stratify=y
        )
        x_val, x_test, y_val, y_test = train_test_split(
            x_temp, y_temp, test_size=0.33, random_state=random_state, stratify=y_temp
        )
    
    print(f"数据集划分:")
    print(f"  训练集: {x_train.shape[0]} 样本")
    print(f"  验证集: {x_val.shape[0]} 样本")
    print(f"  测试集: {x_test.shape[0]} 样本")
    
    return x_train, y_train, x_val, y_val, x_test, y_test


def create_dataloaders(x_train, y_train, x_val, y_val, x_test, y_test, batch_size=32):
    """创建数据加载器"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 转换为tensor并移至设备
    x_train_t = torch.tensor(x_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)
    x_val_t = torch.tensor(x_val, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.long).to(device)
    x_test_t = torch.tensor(x_test, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.long).to(device)
    
    train_loader = DataLoader(TensorDataset(x_train_t, y_train_t), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val_t, y_val_t), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(x_test_t, y_test_t), batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, device


def evaluate(model, loader, criterion, device):
    """评估模型在数据集上的性能"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            total_loss += loss.item() * xb.size(0)
            _, predicted = torch.max(pred, 1)
            correct += (predicted == yb).sum().item()
            total += yb.size(0)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(yb.cpu().numpy())
    
    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy, all_labels, all_preds


def train_epoch(model, train_loader, criterion, optimizer, device, grad_clip_norm=1.0):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)


def train_model(model, train_loader, val_loader, device, config, save_path='best_model.pth'):
    """
    训练模型，包含早停机制
    返回训练历史
    """
    training_cfg = config['training']
    scheduler_cfg = config['scheduler']
    
    # 优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=training_cfg['learning_rate'],
        weight_decay=training_cfg['weight_decay']
    )
    
    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=scheduler_cfg['mode'],
        factor=scheduler_cfg['factor'],
        patience=scheduler_cfg['patience']
    )
    
    # 损失函数
    criterion = nn.CrossEntropyLoss(label_smoothing=training_cfg['label_smoothing'])
    
    # 训练记录
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': [],
        'lr': []
    }
    
    best_val_loss = float('inf')
    patience = training_cfg['patience']
    counter = 0
    
    print("\n" + "="*60)
    print("开始训练")
    print("="*60)
    
    for epoch in range(training_cfg['max_epochs']):
        # 训练
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device,
            grad_clip_norm=training_cfg['grad_clip_norm']
        )
        
        # 验证
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        
        # 学习率调整
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # 记录
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            counter = 0
        else:
            counter += 1
        
        # 打印进度
        if (epoch + 1) % 10 == 0 or epoch < 5 or counter == patience - 1:
            print(f"Epoch {epoch+1:3d}/{training_cfg['max_epochs']}: "
                  f"Train Loss = {train_loss:.4f}, "
                  f"Val Loss = {val_loss:.4f}, "
                  f"Val Acc = {val_acc:.2%}, "
                  f"LR = {current_lr:.6f}")
        
        # 早停
        if counter >= patience:
            print(f"\n早停触发于 Epoch {epoch+1} (连续{patience}轮验证损失未改善)")
            break
    
    print(f"\n训练完成! 最佳验证损失: {best_val_loss:.4f}")
    return history


def test_model(model, test_loader, device, label_map_path='label.json', save_results=True):
    """
    在测试集上评估模型，输出详细报告
    """
    # 加载标签映射
    with open(label_map_path, 'r', encoding='utf-8') as f:
        label_dict = json.load(f)
    label_map = {v: k for k, v in label_dict.items()}
    
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, all_labels, all_preds = evaluate(model, test_loader, criterion, device)
    
    print("\n" + "="*60)
    print("测试结果")
    print("="*60)
    print(f"测试损失: {test_loss:.4f}")
    print(f"测试准确率: {test_acc:.2%}")
    
    # 分类报告
    print("\n分类报告:")
    target_names = [label_map.get(i, str(i)) for i in range(len(label_dict))]
    print(classification_report(all_labels, all_preds, target_names=target_names, digits=4))
    
    # 错误样本分析
    print("\n错误样本分析:")
    errors = []
    for i, (true, pred) in enumerate(zip(all_labels, all_preds)):
        if true != pred:
            errors.append((i, label_map.get(pred, str(pred)), label_map.get(true, str(true))))
    
    if errors:
        print(f"共 {len(errors)} 个错误样本 (显示前10个):")
        for idx, pred_label, true_label in errors[:10]:
            print(f"  样本 {idx}: 预测={pred_label}, 真实={true_label}")
        if len(errors) > 10:
            print(f"  ... 还有 {len(errors)-10} 个错误样本")
    else:
        print("无错误样本!")
    
    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    
    # 可视化混淆矩阵
    fig, ax = plt.subplots(figsize=(12, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    disp.plot(cmap='Blues', ax=ax, xticks_rotation=45)
    plt.title('Test Set Confusion Matrix')
    plt.tight_layout()
    
    if save_results:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        cm_path = f'confusion_matrix_test_{timestamp}.png'
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        print(f"\n混淆矩阵已保存至: {cm_path}")
    
    plt.show()
    
    return test_loss, test_acc, all_labels, all_preds


def plot_training_history(history, save_path='training_history.png'):
    """绘制训练历史曲线"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # 损失曲线
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # 准确率曲线
    axes[1].plot(epochs, [v*100 for v in history['val_acc']], 'g-', label='Val Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    # 学习率曲线
    axes[2].plot(epochs, history['lr'], 'm-', label='Learning Rate')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Learning Rate')
    axes[2].set_title('Learning Rate Schedule')
    axes[2].set_yscale('log')
    axes[2].legend()
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"训练历史曲线已保存至: {save_path}")
    plt.show()


def main():
    """主函数"""
    print("="*60)
    print("EEG-LSTM 训练与测试系统")
    print("="*60)
    
    # 加载配置
    config = load_config()
    
    # 加载数据
    x_train, y_train, x_val, y_val, x_test, y_test = load_data(
        test_split=0.15,  # 从验证集中分出15%作为测试集
        random_state=config['data']['random_state']
    )
    
    # 创建数据加载器
    train_loader, val_loader, test_loader, device = create_dataloaders(
        x_train, y_train, x_val, y_val, x_test, y_test,
        batch_size=config['training']['batch_size']
    )
    
    print(f"\n使用设备: {device}")
    
    # 创建模型
    model_cfg = config['model']['lstm']
    model = md.EEGLSTM(
        input_channels=model_cfg['input_channels'],
        seq_len=model_cfg['seq_len'],
        hidden_size=model_cfg['hidden_size'],
        num_classes=model_cfg['num_classes'],
        num_layers=model_cfg['num_layers']
    )
    model = model.to(device)
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数:")
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数量: {trainable_params:,}")
    
    # 训练模型
    model_save_path = config['paths']['model_save']
    history = train_model(model, train_loader, val_loader, device, config, save_path=model_save_path)
    
    # 绘制训练历史
    plot_training_history(history)
    
    # 测试阶段
    print("\n" + "="*60)
    print("加载最佳模型进行测试...")
    print("="*60)
    
    model.load_state_dict(torch.load(model_save_path))
    model = model.to(device)
    
    test_loss, test_acc, _, _ = test_model(
        model, test_loader, device,
        label_map_path=config['paths']['label_file']
    )
    
    # 保存最终模型
    final_model_path = config['paths']['final_model']
    torch.save(model.state_dict(), final_model_path)
    print(f"\n最终模型已保存至: {final_model_path}")
    
    print("\n" + "="*60)
    print("全部流程完成!")
    print("="*60)


if __name__ == "__main__":
    main()
