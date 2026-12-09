import sys
from pathlib import Path

import soundfile as sf
import torch

from .model import AudioEffectModel
from .paths import CHECKPOINT, TRAIN_DRY


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 -m pedal_ml.distortion.predict input.wav output.wav")

    input_path, output_path = map(Path, sys.argv[1:])
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output must be different files")

    audio, sample_rate = sf.read(input_path, dtype="float32")
    if audio.ndim != 1 or len(audio) == 0:
        raise ValueError("input must be a nonempty mono wav")

    training_rate = sf.info(TRAIN_DRY).samplerate
    if sample_rate != training_rate:
        raise ValueError(f"input must be {training_rate} hz")

    model = AudioEffectModel()
    model.load_state_dict(torch.load(
        CHECKPOINT, map_location="cpu", weights_only=True
    ))
    model.eval()
    # extra threads slow down this small model
    torch.set_num_threads(1)

    # keep memory between chunks so their edges don't click
    chunk_size = 65536
    state = None
    with torch.inference_mode(), sf.SoundFile(
        output_path, mode="w", samplerate=sample_rate, channels=1, subtype="FLOAT"
    ) as output:
        for start in range(0, len(audio), chunk_size):
            chunk = torch.from_numpy(audio[start:start + chunk_size])
            prediction, state = model(
                chunk.reshape(1, 1, -1), state, return_state=True
            )
            output.write(prediction.reshape(-1).numpy())
            if (start // chunk_size) % 10 == 0 or start + chunk_size >= len(audio):
                done = min(start + chunk_size, len(audio))
                print(f"\r{done / len(audio):.0%}", end="", flush=True)

    print(f"\nsaved {output_path}")


if __name__ == "__main__":
    main()
