import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .model import ReverbModel
from .paths import RATE, WEIGHTS


def main():
    parser = argparse.ArgumentParser(description="apply the learned stairwell reverb to a wav")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"input wav not found: {args.input}")
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    if not WEIGHTS.is_file():
        parser.error("run python3 -m pedal_ml.stairwell_reverb.train first")

    dry, rate = sf.read(args.input, dtype="float32")
    if rate != RATE or dry.ndim != 1 or len(dry) == 0:
        parser.error(f"input must be a nonempty mono {RATE} hz wav")

    torch.set_num_threads(1)
    model = ReverbModel().eval()
    with torch.inference_mode():
        model.ir.copy_(torch.from_numpy(np.load(WEIGHTS)))
        wet = model(torch.from_numpy(dry).reshape(1, 1, -1)).flatten().numpy()

    # keep the tail after the dry wav ends
    sf.write(args.output, wet, rate, subtype="FLOAT")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
