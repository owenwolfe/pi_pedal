import torch
from scipy.fft import next_fast_len
from torch import nn

from .paths import IR_SAMPLES


class ReverbModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.ir = nn.Parameter(torch.zeros(IR_SAMPLES))

    def forward(self, dry):
        # [batch, channels, samples] in and out, with room for the tail
        samples = dry.shape[-1] + self.ir.numel() - 1
        fft_size = next_fast_len(samples, real=True)
        wet = torch.fft.rfft(dry, n=fft_size) * torch.fft.rfft(self.ir, n=fft_size)
        return torch.fft.irfft(wet, n=fft_size)[..., :samples]
