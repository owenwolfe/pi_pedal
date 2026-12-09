from pedal_ml.paths import DATA_DIR, DRY_DATA_DIR, MODELS_DIR


WET_DATA_DIR = DATA_DIR / "audacity-distortion"
TRAIN_DRY = DRY_DATA_DIR / "trainval/nam.input.wav"
TRAIN_WET = WET_DATA_DIR / "trainval/nam.target.wav"

MODEL_DIR = MODELS_DIR / "distortion"
CHECKPOINT = MODEL_DIR / "audio-effect.pt"
ONNX_MODEL = MODEL_DIR / "audio-effect.onnx"
