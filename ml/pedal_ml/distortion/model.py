import torch
from torch import nn

#import numpy as np
#import matplotlib.pyplot as plt


class AudioEffectModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, output_size=1):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, state=None, return_state=False):
        # [batch, channels, samples] → [batch, samples, channels]
        x = x.transpose(1, 2)

        lstm_out, state = self.lstm(x, state)
        output = self.fc(lstm_out)

        # Restore [batch, channels, samples].
        output = output.transpose(1, 2)
        return (output, state) if return_state else output
