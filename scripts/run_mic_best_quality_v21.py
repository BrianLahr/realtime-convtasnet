# scripts\run_mic_best_quality_v21.py

import sounddevice as sd
import numpy as np
import time
import queue
import threading

from realtime.separator_real import RealSeparator
from realtime.stream_buffer import CircularBuffer

SR = 8000

BLOCK = 2000        # 0.25 s
WINDOW = 16000      # 2 s

buffer = CircularBuffer(WINDOW)
sep = RealSeparator(device="cpu")

play_queue = queue.Queue()

# guarda posição já tocada
last_token = 0


# =============================
# CALLBACK ÁUDIO (rápido)
# =============================
def callback(indata, outdata, frames, time_info, status):
    audio = indata[:, 0].astype(np.float32)

    buffer.push(audio)

    try:
        stereo = play_queue.get_nowait()
    except queue.Empty:
        stereo = np.zeros((frames, 2), dtype=np.float32)

    if stereo.shape[0] < frames:
        pad = np.zeros((frames - stereo.shape[0], 2), dtype=np.float32)
        stereo = np.vstack([stereo, pad])

    outdata[:] = stereo[:frames]


# =============================
# THREAD INFERÊNCIA
# =============================
def worker():
    global last_token

    while True:
        chunk = buffer.get()

        t0 = time.time()

        s1, s2 = sep.process(chunk)

        L = len(s1)

        # primeira vez
        if last_token == 0:
            last_token = L - BLOCK

        start = last_token
        end = start + BLOCK

        if end > L:
            end = L
            start = end - BLOCK

        out1 = s1[start:end]
        out2 = s2[start:end]

        stereo = np.stack([out1, out2], axis=1).astype(np.float32)

        play_queue.put(stereo)

        last_token += BLOCK

        # mantém sincronizado com janela móvel
        if last_token > L - BLOCK:
            last_token = L - BLOCK

        dt = time.time() - t0
        print(f"Inference: {dt:.2f}s")


# =============================
# MAIN
# =============================
print("Running ConvTasNet V2.1... CTRL+C")

threading.Thread(target=worker, daemon=True).start()

with sd.Stream(
    samplerate=SR,
    blocksize=BLOCK,
    channels=(1, 2),
    dtype="float32",
    callback=callback,
):
    while True:
        time.sleep(1)