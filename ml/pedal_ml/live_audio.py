"""Shared live guitar input, output, and bypass controls."""

import argparse
from contextlib import contextmanager
import ctypes as c
import math
import select
import sys
from time import monotonic

import numpy as np

RATE = 48_000
INPUT_CHANNELS = 2
FLOAT32_LE = 5  # PA_SAMPLE_FLOAT32LE
PLAYBACK = 1  # PA_STREAM_PLAYBACK
RECORD = 2  # PA_STREAM_RECORD
DEFAULT = c.c_uint32(-1).value


class SampleSpec(c.Structure):
    _fields_ = [("format", c.c_int), ("rate", c.c_uint32), ("channels", c.c_uint8)]


class BufferAttr(c.Structure):
    _fields_ = [(field, c.c_uint32) for field in ("maxlength", "tlength", "prebuf", "minreq", "fragsize")]


def pulse_api():
    pulse = c.CDLL("libpulse-simple.so.0")
    error_pointer = c.POINTER(c.c_int)
    pulse.pa_strerror.argtypes = [c.c_int]
    pulse.pa_strerror.restype = c.c_char_p
    pulse.pa_simple_new.argtypes = [
        c.c_char_p, c.c_char_p, c.c_int, c.c_char_p, c.c_char_p,
        c.POINTER(SampleSpec), c.c_void_p, c.POINTER(BufferAttr), error_pointer,
    ]
    pulse.pa_simple_new.restype = c.c_void_p
    pulse.pa_simple_free.argtypes = [c.c_void_p]
    pulse.pa_simple_free.restype = None
    for transfer in (pulse.pa_simple_read, pulse.pa_simple_write):
        transfer.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, error_pointer]
        transfer.restype = c.c_int
    return pulse


@contextmanager
def open_stream(pulse, direction, device, channels, frames, app_name):
    block_bytes = frames * channels * c.sizeof(c.c_float)
    spec = SampleSpec(FLOAT32_LE, RATE, channels)
    if direction == RECORD:
        buffers = BufferAttr(DEFAULT, DEFAULT, DEFAULT, DEFAULT, 2 * block_bytes)
        name = b"Guitar input"
    else:
        buffers = BufferAttr(DEFAULT, 6 * block_bytes, 2 * block_bytes, block_bytes, DEFAULT)
        name = b"Processed guitar"
    error = c.c_int()
    stream = pulse.pa_simple_new(
        None, app_name.encode(), direction, device.encode() if device else None,
        name, c.byref(spec), None, c.byref(buffers), c.byref(error),
    )
    if not stream:
        raise OSError(f"{name.decode()}: {pulse.pa_strerror(error.value).decode()}")
    try:
        yield stream
    finally:
        pulse.pa_simple_free(stream)


def live_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", help="PulseAudio source name (defaults to system input)")
    parser.add_argument("--output", help="PulseAudio sink name (defaults to system output)")
    parser.add_argument("--channel", choices=("left", "right"), default="right")
    parser.add_argument("--drive", type=float, default=1.0, help="Gain applied before the model")
    parser.add_argument("--meter", action="store_true", help="Show the input peak once a second")
    return parser


def parse_live_args(parser):
    args = parser.parse_args()
    if not math.isfinite(args.drive) or args.drive <= 0:
        parser.error("--drive must be a positive finite number")
    return args


def run_live(args, effects, frames, app_name):
    channel = ("left", "right").index(args.channel)
    silence = np.zeros(frames, dtype=np.float32)
    modes = tuple(name for name, _ in effects) + ("Bypass", "Mute")
    mode = 0
    controls = [sys.stdin] if sys.stdin.isatty() else []
    stereo = np.empty((frames, INPUT_CHANNELS), dtype="<f4")
    error = c.c_int()

    try:
        pulse = pulse_api()
        with (
            open_stream(pulse, PLAYBACK, args.output, 1, frames, app_name) as playback,
            open_stream(pulse, RECORD, args.input, INPUT_CHANNELS, frames, app_name) as capture,
        ):
            print(f"Live guitar · {args.channel} input · Ctrl+C to stop", flush=True)
            if controls:
                print(f"Mode: {modes[mode]} · Enter cycles {' / '.join(modes)}", flush=True)
            next_meter = monotonic() + 1
            peak = 0.0
            while True:
                if pulse.pa_simple_read(capture, stereo.ctypes.data, stereo.nbytes, c.byref(error)) < 0:
                    raise OSError(f"Audio input: {pulse.pa_strerror(error.value).decode()}")
                dry = np.ascontiguousarray(stereo[:, channel])
                driven = dry * args.drive
                # keep each effect running so its state is ready when we switch
                outputs = tuple(process(driven) for _, process in effects) + (dry, silence)
                if controls and select.select(controls, [], [], 0)[0]:
                    if sys.stdin.readline():
                        mode = (mode + 1) % len(modes)
                        print(f"Mode: {modes[mode]}", flush=True)
                    else:
                        controls.clear()
                output = outputs[mode]
                if pulse.pa_simple_write(playback, output.ctypes.data, output.nbytes, c.byref(error)) < 0:
                    raise OSError(f"Audio output: {pulse.pa_strerror(error.value).decode()}")
                if args.meter:
                    peak = max(peak, float(np.max(np.abs(dry))))
                    now = monotonic()
                    if now >= next_meter:
                        print(f"Guitar peak {peak:.3f} · into model {peak * args.drive:.3f}", flush=True)
                        next_meter = now + 1
                        peak = 0.0
    except KeyboardInterrupt:
        print("Stopped.")
    except OSError as error:
        raise SystemExit(str(error)) from None
