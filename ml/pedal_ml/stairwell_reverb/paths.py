from pedal_ml.paths import DATA_DIR, MODELS_DIR


REVERB_DATA = DATA_DIR / "stairwell-reverb"
TRAIN_DRY = REVERB_DATA / "trainval/nam.input.wav"
TRAIN_WET = REVERB_DATA / "trainval/nam.target.wav"
WEIGHTS = MODELS_DIR / "stairwell-reverb/reverb.npy"

RATE = 48_000
IR_SAMPLES = 5 * RATE
