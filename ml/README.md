# Guitar effect models

| Path | Contents |
| --- | --- |
| `pedal_ml/distortion/` | Distortion model, training, prediction, ONNX export, live playback, and comparison plot |
| `pedal_ml/stairwell_reverb/` | Stairwell impulse-response preparation and dry/wet WAV generation |
| `pedal_ml/dataset.py` | Shared loader for paired mono recordings |
| `data/` | Shared dry recordings in `DRY-with-markers/` and processed audio in folders for each effect |
| `models/distortion/` | Distortion PyTorch checkpoint and ONNX model |
| `outputs/` | Local prediction WAVs |

Run the commands from `ml/`. The top-level scripts launch the same workflows as before.

```sh
mkdir -p outputs
python3 train.py
python3 predict.py path/to/dry.wav outputs/predicted.wav
python3 export_onnx.py
python3 live_guitar.py
python3 visualize_distortion.py
python3 make_reverb_pair.py
```

Reverb preparation also runs with `python3 -m pedal_ml.stairwell_reverb.prepare` and writes the pair under `data/stairwell-reverb/trainval/`.

For another effect, add its code under `pedal_ml/<effect>/`, its recordings under `data/<effect>/`, and any checkpoints or exports under `models/<effect>/`. Reuse the paired loader when its chunking fits the model's audio history.
