# model.py
import torch
import torch.nn as nn

class LinearAR(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.fc = nn.Linear(p, 1)

    def forward(self, x):
        # x shape: (batch, p)
        out = self.fc(x)
        return out.squeeze(-1)

class MLP(nn.Module):
    def __init__(self, p, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(p, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

class SimpleRNN(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=1):
        super().__init__()
        self.rnn = nn.RNN(input_size=input_size, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x expected shape (batch, seq_len, 1)
        out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :])
        return out.squeeze(-1)
