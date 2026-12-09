from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
import torch

from pedal_ml.dataset import read_audio_pair
from .model import ReverbModel
from .paths import IR_SAMPLES, RATE, TRAIN_DRY, TRAIN_WET, WEIGHTS


def main():
    dry, wet, rate = read_audio_pair(TRAIN_DRY, TRAIN_WET)
    if rate != RATE:
        raise ValueError(f"training pair must be {RATE} hz")
    if len(dry) < IR_SAMPLES or np.any(dry[-(IR_SAMPLES - 1):]):
        raise ValueError("dry training audio needs five seconds of tail padding")

    # the saved dry wav already has silence for the full convolution
    dry = dry[:len(dry) - IR_SAMPLES + 1]
    fft_size = next_fast_len(len(wet), real=True)
    dry_fft = rfft(dry.astype(np.float64), n=fft_size)
    wet_fft = rfft(wet.astype(np.float64), n=fft_size)
    power = np.abs(dry_fft) ** 2
    if not np.any(power):
        raise ValueError("dry training audio is silent")

    # solve for the convolution weights from the pair in one pass
    # the small extra term keeps quiet frequencies from blowing up
    fit = wet_fft * dry_fft.conj() / (power + 1e-8 * power.mean())
    model = ReverbModel()
    with torch.no_grad():
        ir = irfft(fit, n=fft_size)[:IR_SAMPLES].copy()
        model.ir.copy_(torch.from_numpy(ir))

    # save just the weights so live playback can load them without torch
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=WEIGHTS.parent) as directory:
        temporary = Path(directory) / WEIGHTS.name
        np.save(temporary, model.ir.detach().numpy())
        temporary.replace(WEIGHTS)
    print(f"learned {IR_SAMPLES} reverb samples from {len(dry) / rate:.1f}s of audio")
    print(f"saved {WEIGHTS}")


if __name__ == "__main__":
    main()
