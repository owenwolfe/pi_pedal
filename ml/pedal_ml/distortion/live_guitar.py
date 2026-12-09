"""Play guitar through the ONNX model using low-latency PulseAudio streams."""

import numpy as np

from pedal_ml.live_audio import live_parser, parse_live_args, run_live
from .paths import ONNX_MODEL


FRAMES = 128


def main():
    args = parse_live_args(live_parser(__doc__))

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    model = ort.InferenceSession(
        str(ONNX_MODEL), sess_options=options, providers=["CPUExecutionProvider"]
    )
    hidden = np.zeros((1, 1, 32), dtype=np.float32)
    cell = np.zeros_like(hidden)

    def process(dry):
        nonlocal hidden, cell
        wet, hidden, cell = model.run(
            None, {"dry": dry.reshape(1, 1, FRAMES), "hidden": hidden, "cell": cell}
        )
        return wet.reshape(-1)

    run_live(args, (("Model", process),), FRAMES, "ONNX guitar")


if __name__ == "__main__":
    main()
