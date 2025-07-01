import torch
import torch.nn as nn

class EEGLSTM(nn.Module):
    def __init__(self, input_channels=10, seq_len=80, hidden_size=128, num_classes=16, num_layers=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        self.lstm = nn.LSTM(64, hidden_size, num_layers, batch_first=True, dropout=0.4)
        self.ln = nn.LayerNorm(hidden_size)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.BatchNorm1d(64),
            # nn.ReLU(),
            nn.Tanh(),
            # nn.GELU(),
            nn.Dropout(0.5), # 添加Dropout层以防止过拟合
            nn.Linear(64, num_classes)
        )

    def forward(self, x):  # x: (B, C, T)
        x = self.conv(x)  # (B, C', T)
        x = x.permute(0, 2, 1)  # (B, T, C)
        out, _ = self.lstm(x)
        out = self.ln(out)
        # out = out[:, -1, :]  # 取最后一个时间步的输出
        out = out.mean(dim=1)
        return self.fc(out)

class EEGTransformer(nn.Module):
    def __init__(self, input_channels=10, seq_len=80, d_model=128, num_classes=16, nhead=8, num_layers=4):
        super().__init__()
        self.embedding = nn.Linear(input_channels, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=256)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):  # x: (B, C, T)
        x = x.permute(0, 2, 1)  # (B, T, C)
        x = self.embedding(x) + self.pos_embedding
        x = self.transformer(x)
        return self.classifier(x.mean(dim=1))
