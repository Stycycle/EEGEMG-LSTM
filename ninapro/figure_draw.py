import matplotlib.pyplot as plt
import os
import seaborn as sns
import time

class FigureDrawer:
    def __init__(self, save_dir='./figures'):
        self.save_dir = save_dir
        self.timestamp = time.strftime("%Y%m%d_%H%M%S")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
    def draw_loss_acc_curve(self, losses, accs):
        # 绘制loss和acc曲线
        plt.figure(figsize=(10,4))
        plt.subplot(1,2,1)
        plt.plot(losses, label='Train Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss Curve')
        plt.legend()

        plt.subplot(1,2,2)
        plt.plot(accs, label='Test Acc', color='orange')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('Test Accuracy Curve')
        plt.legend()

        plt.tight_layout()
        plt.savefig(f'./figures/loss_acc_curve_{self.timestamp}.png')
        plt.show()
    def visualize_emg_and_labels(self, emg, labels, num_channels=3, num_points=100000):
        plt.figure(figsize=(12, 2*(num_channels + 1)))
        for ch in range(num_channels):
            plt.subplot(num_channels + 1, 1, ch + 1)
            plt.plot(emg[:num_points, ch])
            plt.title(f'EMG Channel {ch+1}')
            plt.ylabel('Amplitude')
        plt.subplot(num_channels + 1, 1, num_channels + 1)
        plt.plot(labels[:num_points], color='orange')
        plt.title('Labels')
        plt.ylabel('Label')
        plt.xlabel('Sample Index')
        plt.tight_layout()
        plt.savefig(f'./figures/EMG_data_curve_{self.timestamp}.png')
        plt.show()
    def visualize_confusion_matrix(self, ConfusionMatrix, class_names=None):
        plt.figure(figsize=(10, 8))
        sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Confusion Matrix')
        plt.savefig(f'./figures/confusion_matrix_{self.timestamp}.png')
        plt.show()