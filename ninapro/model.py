import torch.nn as nn

class CNN_LSTM(nn.Module):
    def __init__(self, in_channels=10, cnn_out=64, lstm_hidden=128, num_classes=12, dropout_rate=0.2, lstm_layers=2):
        super(CNN_LSTM, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),  # 池化放回卷积后

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),  # 池化放回卷积后

            nn.Conv1d(64, cnn_out, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_out),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1)   # 池化放回卷积后
        )
        self.lstm = nn.LSTM(input_size=cnn_out, hidden_size=lstm_hidden, batch_first=True, num_layers=lstm_layers, dropout=dropout_rate)
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)       # (batch, channels, time)
        x = self.conv(x)             # (batch, cnn_out, 1)
        x = x.squeeze(-1)            # (batch, cnn_out)
        x = x.unsqueeze(1)           # (batch, 1, cnn_out)
        lstm_out, (hn, _) = self.lstm(x)  # lstm_out: (batch, 1, lstm_hidden)
        out = self.fc(lstm_out[:, -1, :]) # (batch, num_classes)
        return out
