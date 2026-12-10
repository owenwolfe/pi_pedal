# Guitar effect models

| Path | Contents |
| --- | --- |
| `pedal_ml/distortion/` | Distortion model, training, prediction, ONNX export, live playback, and comparison plot |
| `pedal_ml/stairwell_reverb/` | Stairwell audio preparation, training, prediction, and live playback |
| `pedal_ml/dataset.py` | Shared loader for paired mono recordings |
| `data/` | Shared dry recordings in `DRY-with-markers/` and processed audio in folders for each effect |
| `models/distortion/` | Distortion PyTorch checkpoint and ONNX model |
| `models/stairwell-reverb/` | Learned reverb weights produced by training |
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
```

## Stairwell reverb

Put `nam.input.wav` in `data/DRY-with-markers/trainval/` and `stairwell_ir_stereo_trimmed.wav` in `data/stairwell-reverb/`. Preparation writes an aligned dry/wet pair under `data/stairwell-reverb/trainval/`. Training fits a five-second response from that pair and saves the live and offline weights to `models/stairwell-reverb/reverb.npy`. The audio and learned weights are generated locally. [Dry dataset notes](data/DRY-with-markers/README.md) · [OpenAIR stairwell impulse response](https://webfiles.york.ac.uk/OPENAIR/IRs/spring-lane-building-university-york/stereo/stairwell_ir_stereo_trimmed.wav)

```sh
python3 -m pedal_ml.stairwell_reverb.prepare
python3 -m pedal_ml.stairwell_reverb.train
python3 -m pedal_ml.stairwell_reverb.predict \
  data/DRY-with-markers/test/idmt-gtr4-ib.input.wav outputs/reverb.wav
```

Compare `outputs/reverb.wav` to the clean input. Prediction expects a 48 kHz mono WAV and writes the fully wet result with the tail. Listen just after the guitar stops to hear the decay.

### Live playback with the Yamaha THR10II

Use `pactl list short sources` and `pactl list short sinks` to find the amp's USB input and output. These names worked for the THR10II used for testing.

```sh
python3 -m pedal_ml.stairwell_reverb.live_guitar \
  --input alsa_input.usb-Yamaha_Corporation_THR10II-00.analog-stereo \
  --output alsa_output.usb-Yamaha_Corporation_THR10II-00.analog-stereo \
  --channel right --mix 0.5 --meter
```

Press Enter to cycle through Reverb, Distortion, Bypass, and Mute. Both effects use their own saved weights. The `--mix` setting controls reverb only. Press Ctrl+C to stop.

### Troubleshooting notes

- **PyTorch import fails.** Run `python3 -m pip show torch` to check the interpreter paired with `python3`. An active virtual environment from another project can pick up the wrong packages. On the test machine, `/usr/bin/python3` had PyTorch, SciPy, and SoundFile installed.
- **The input WAV is missing.** Give `predict` the path to a real clean WAV. Relative paths start from the directory where you run the command. Run the offline comparison first to confirm the model produces an audible tail.
- **The meter moves but the amp is silent.** The meter confirms input. Check the terminal mode and use `pactl list short sink-inputs` to see the running stream's output. The laptop headphone jack stayed selected by an earlier `--output` flag even though the Yamaha was the system default. Moving the stream to the Yamaha restored sound. Pass the Yamaha output explicitly on later runs.
- **The amp's guitar sound covers the reverb.** Turn down **GUITAR** and slowly bring up **AUDIO** to hear the computer return by itself. The **GUITAR** knob leaves the signal sent to the computer over USB alone. [Yamaha THR-II manual](https://data.yamaha.com/download/files/2080208#page=5)
- **The guitar sounds distant or delayed.** At `--mix 1`, the computer plays only the stairwell sound. Try `--mix 0.25` with the amp's **GUITAR** knob down for a dry-heavy software mix. For immediate dry monitoring from the amp, keep `--mix 1`, turn **GUITAR** back up, and use **AUDIO** to blend in the tail.

## Adding another effect

For another effect, add its code under `pedal_ml/<effect>/`, its recordings under `data/<effect>/`, and any checkpoints or exports under `models/<effect>/`. Reuse the paired loader when its chunking fits the model's audio history.
