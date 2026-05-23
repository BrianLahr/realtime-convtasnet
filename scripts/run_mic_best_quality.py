# scripts\run_mic_best_quality.py

import sounddevice as sd
import numpy as np
import time

from realtime.separator_real import RealSeparator
from realtime.stream_buffer import CircularBuffer

SR = 8000
BLOCK = 4000          # 0.5 s
WINDOW = 32000        # 4 s

buffer = CircularBuffer(WINDOW)
sep = RealSeparator(device="cpu")


def callback(indata, outdata, frames, time_info, status):
    audio = indata[:, 0].astype(np.float32)

    buffer.push(audio)

    chunk = buffer.get()

    t0 = time.time()

    s1, s2 = sep.process(chunk)

    # toca só últimos 0.5 s
    s1 = s1[-BLOCK:]
    s2 = s2[-BLOCK:]

    stereo = np.stack([s1, s2], axis=1)

    outdata[:] = stereo

    dt = time.time() - t0
    print(f"Inference: {dt:.2f} s")


print("Running best quality realtime... CTRL+C")

with sd.Stream(
    samplerate=SR,
    blocksize=BLOCK,
    channels=(1, 2),
    dtype="float32",
    callback=callback,
):
    while True:
        time.sleep(1)