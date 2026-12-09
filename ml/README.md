# Guitar effect models

| Path | Contents |
| --- | --- |
| `pedal_ml/distortion/` | Distortion model, training, prediction, ONNX export, live playback, and comparison plot |
| `pedal_ml/stairwell_reverb/` | Stairwell impulse-response preparation and dry/wet WAV generation |
| `pedal_ml/dataset.py` | Shared loader for paired mono recordings |
| `data/` | Shared dry recordings in `DRY-with-markers/` and processed audio in folders for each effect |
| `models/distortion/` | Distortion PyTorch checkpoint and ONNX model |
| `outputs/` | Local prediction WAVs |

Run the commands from `ml/`.

```sh
mkdir -p outputs
python3 -m pedal_ml.distortion.check_data
python3 -m pedal_ml.distortion.train
python3 -m pedal_ml.distortion.predict path/to/dry.wav outputs/predicted.wav
python3 -m pedal_ml.distortion.export_onnx
python3 -m pedal_ml.distortion.live_guitar
python3 -m pedal_ml.distortion.visualize
python3 -m pedal_ml.stairwell_reverb.prepare
```

Reverb preparation writes the pair under `data/stairwell-reverb/trainval/`.

For another effect, add its code under `pedal_ml/<effect>/`, its recordings under `data/<effect>/`, and any checkpoints or exports under `models/<effect>/`. Reuse the paired loader when its chunking fits the model's audio history.
