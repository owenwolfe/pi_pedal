"""Compare the first 15 seconds of held-out guitar with the Audacity target."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

from model import AudioEffectModel


ROOT = Path(__file__).resolve().parent
SAMPLE_RATE = 48_000
DURATION = 15


def read_excerpt(path):
    frames = SAMPLE_RATE * DURATION
    audio, rate = sf.read(path, frames=frames, dtype="float32")
    if rate != SAMPLE_RATE or audio.shape != (frames,):
        raise ValueError(f"Expected at least {DURATION}s of mono 48 kHz audio in {path}")
    return audio


def predict(dry):
    torch.set_num_threads(1)
    model = AudioEffectModel()
    model.load_state_dict(torch.load(
        ROOT / "models/audio-effect.pt", map_location="cpu", weights_only=True
    ))
    model.eval()

    state = None
    blocks = []
    with torch.inference_mode():
        for block in torch.from_numpy(dry).split(65_536):
            wet, state = model(block.reshape(1, 1, -1), state, return_state=True)
            blocks.append(wet.flatten())
    return torch.cat(blocks).numpy()


def rms(samples, axis=None):
    return np.sqrt(np.mean(np.square(samples), axis=axis))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save the figure to a file instead of opening it")
    args = parser.parse_args()

    dry = read_excerpt(ROOT / "data/DRY-with-markers/test/idmt-gtr4-ib.input.wav")
    target = read_excerpt(ROOT / "data/audacity-distortion/test/idmt-gtr4-ib.target.wav")
    model = predict(dry)

    # Summarize each 20 ms window so peaks are visible at full-clip scale.
    window = SAMPLE_RATE // 50
    time = (np.arange(dry.size // window) + 0.5) * window / SAMPLE_RATE
    fig, (waveform, error) = plt.subplots(
        2, 1, sharex=True, figsize=(11, 6), layout="constrained"
    )
    for label, audio, color in (
        ("Dry guitar", dry, "#526475"),
        ("Audacity target", target, "#d36520"),
        ("Model output", model, "#146b8e"),
    ):
        windows = audio.reshape(-1, window)
        waveform.fill_between(
            time, windows.min(axis=1), windows.max(axis=1),
            color=color, alpha=0.4, label=label,
        )

    errors = []
    for label, audio, color in (
        ("Dry vs. target", dry, "#526475"),
        ("Model vs. target", model, "#146b8e"),
    ):
        level = rms(audio)
        matched = audio * (rms(target) / level) if level else audio
        residual = matched - target
        errors.append(rms(residual))
        error.plot(time, rms(residual.reshape(-1, window), axis=1), color=color, label=label)

    fig.suptitle("Guitar distortion comparison · first 15 seconds", fontsize=15)
    waveform.set(title="Waveform envelopes at original levels", ylabel="Amplitude")
    error.set(title="Error after level matching · lower is closer", ylabel="RMS difference",
              xlabel="Time (seconds)", xlim=(0, DURATION))
    for axis in (waveform, error):
        axis.grid(alpha=0.2)
        axis.legend(loc="upper right")

    print(f"Level-matched RMS error · dry {errors[0]:.4f} · model {errors[1]:.4f}")
    if args.output:
        fig.savefig(args.output, dpi=160)
        print(f"Saved {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
