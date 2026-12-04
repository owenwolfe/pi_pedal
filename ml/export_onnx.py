from pathlib import Path

import torch
from torch import nn

from model import AudioEffectModel


class StreamingEffect(nn.Module):
    def __init__(self, effect):
        super().__init__()
        self.effect = effect

    def forward(self, dry, hidden, cell):
        wet, (next_hidden, next_cell) = self.effect(
            dry, (hidden, cell), return_state=True
        )
        return wet, next_hidden, next_cell


def main():
    models = Path(__file__).resolve().parent / "models"
    effect = AudioEffectModel()
    effect.load_state_dict(
        torch.load(models / "audio-effect.pt", map_location="cpu", weights_only=True)
    )
    model = StreamingEffect(effect).eval()
    dry = torch.zeros(1, 1, 128)
    state_shape = (effect.lstm.num_layers, 1, effect.lstm.hidden_size)
    hidden = torch.zeros(state_shape)
    cell = torch.zeros(state_shape)

    output = models / "audio-effect.onnx"
    # Keep the recurrence in a native ONNX LSTM with a variable block length.
    torch.onnx.export(
        model,
        (dry, hidden, cell),
        str(output),
        input_names=["dry", "hidden", "cell"],
        output_names=["wet", "next_hidden", "next_cell"],
        dynamic_axes={"dry": {2: "frames"}, "wet": {2: "frames"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
