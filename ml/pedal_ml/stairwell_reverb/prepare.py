from math import gcd

import numpy as np
from scipy.signal import oaconvolve, resample_poly
import soundfile as sf

from pedal_ml.paths import DATA_DIR, DRY_DATA_DIR


def main():
    reverb = DATA_DIR / "stairwell-reverb"

    dry, rate = sf.read(DRY_DATA_DIR / "trainval/nam.input.wav", dtype="float32")

    #impulse response, furthermore what the sample data from the stairwell does to a short sound. sounds like reflections ad fading out
    ir, ir_rate = sf.read(reverb / "stairwell_ir_stereo_trimmed.wav", dtype="float32")

    # use the left side and match the guitar sample rate
    ir = ir[:, 0]
    if ir_rate != rate:
        divisor = gcd(rate, ir_rate)
        ir = resample_poly(ir, rate // divisor, ir_rate // divisor)

    # keep the whole tail and add silence to the dry track so they line up
    wet = oaconvolve(dry, ir, mode="full")
    dry = np.pad(dry, (0, len(wet) - len(dry)))

    # match the wet peak to the dry peak so the reverb doesnt clip
    wet_peak = np.max(np.abs(wet))
    if wet_peak > 0:
        wet *= np.max(np.abs(dry)) / wet_peak

    output = reverb / "trainval"
    output.mkdir(exist_ok=True)
    sf.write(output / "nam.input.wav", dry, rate, subtype="FLOAT")
    sf.write(output / "nam.target.wav", wet, rate, subtype="FLOAT")
    print(f"saved dry and wet wavs to {output}")


if __name__ == "__main__":
    main()
