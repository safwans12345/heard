"""Read and check short speech clips. Everything is 16 kHz mono."""
import io

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 16000
MAX_SECONDS = 30


def load(source):
    """source: a path or raw WAV bytes. Returns float32 samples at 16 kHz."""
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    x, rate = sf.read(source, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if rate != RATE:
        g = np.gcd(rate, RATE)
        x = resample_poly(x, RATE // g, rate // g).astype("float32")
    return x


def problem(x):
    """Plain-English reason a clip can't be used, or None."""
    if len(x) < RATE * 0.3:
        return "That was too short. Try again."
    if len(x) > RATE * MAX_SECONDS:
        return "That was longer than 30 seconds. Try a shorter sentence."
    if np.abs(x).max() < 0.005:
        return "I couldn't hear anything. Check the microphone."
    return None
