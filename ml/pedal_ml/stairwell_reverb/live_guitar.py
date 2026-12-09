"""Play guitar and switch between the learned reverb and distortion."""

import numpy as np
from scipy.fft import irfft, rfft
import torch

from pedal_ml.distortion.model import AudioEffectModel
from pedal_ml.distortion.paths import CHECKPOINT
from pedal_ml.live_audio import live_parser, parse_live_args, run_live
from .paths import WEIGHTS


FRAMES = 256


class StreamingReverb:
    def __init__(self, ir, frames):
        self.frames = frames
        self.fft_size = 2 * frames

        # split the learned weights into blocks so each callback stays small
        padded = np.pad(ir, (0, -len(ir) % frames))
        self.filters = rfft(padded.reshape(-1, frames), n=self.fft_size)
        self.history = np.zeros_like(self.filters)
        self.index = 0
        self.tail = np.zeros(frames, dtype=np.float32)

    def __call__(self, dry):
        # keep the last input blocks in a ring, newest first
        self.index = (self.index - 1) % len(self.history)
        self.history[self.index] = rfft(dry, n=self.fft_size)
        split = len(self.history) - self.index
        spectrum = np.einsum("ij,ij->j", self.filters[:split], self.history[self.index:])
        spectrum += np.einsum("ij,ij->j", self.filters[split:], self.history[:self.index])

        # the second half of this block overlaps the next one
        wet = irfft(spectrum, n=self.fft_size)
        output = wet[:self.frames] + self.tail
        self.tail = wet[self.frames:]
        return output


def main():
    parser = live_parser(__doc__)
    parser.add_argument("--mix", type=float, default=0.5, help="Reverb wet amount from 0 to 1")
    args = parse_live_args(parser)
    if not 0 <= args.mix <= 1:
        parser.error("--mix must be between 0 and 1")
    if not WEIGHTS.is_file():
        parser.error("run python3 -m pedal_ml.stairwell_reverb.train first")

    reverb = StreamingReverb(np.load(WEIGHTS), FRAMES)
    torch.set_num_threads(1)
    distortion = AudioEffectModel().eval()
    distortion.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    state = None

    def process_reverb(dry):
        wet = reverb(dry)
        return (1 - args.mix) * dry + args.mix * wet

    def process_distortion(dry):
        nonlocal state
        # carry the distortion model's memory into the next block
        with torch.inference_mode():
            block = torch.from_numpy(dry).reshape(1, 1, -1)
            wet, state = distortion(block, state, return_state=True)
            return wet.flatten().numpy()

    effects = (("Reverb", process_reverb), ("Distortion", process_distortion))
    run_live(args, effects, FRAMES, "Stairwell reverb")


if __name__ == "__main__":
    main()
