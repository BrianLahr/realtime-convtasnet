# scripts\run_mic_best_quality_v22.py

import sounddevice as sd
import soundfile as sf
import numpy as np
import time

from realtime.separator_real import RealSeparator
from realtime.stream_buffer import CircularBuffer

SR = 8000
BLOCK = 2000          # 250 ms
WINDOW = 16000        # 2 s contexto

buffer = CircularBuffer(WINDOW)
sep = RealSeparator(device="cpu")

save_src1 = []
save_src2 = []

fade = np.linspace(0, 1, 128)

prev1 = np.zeros(BLOCK, dtype=np.float32)
prev2 = np.zeros(BLOCK, dtype=np.float32)


def callback(indata, outdata, frames, time_info, status):
    global prev1, prev2

    audio = indata[:, 0].astype(np.float32)
    buffer.push(audio)

    chunk = buffer.get()

    t0 = time.time()

    s1, s2 = sep.process(chunk)

    s1 = s1[-BLOCK:]
    s2 = s2[-BLOCK:]

    # crossfade
    s1[:128] = prev1[-128:] * (1 - fade) + s1[:128] * fade
    s2[:128] = prev2[-128:] * (1 - fade) + s2[:128] * fade

    prev1 = s1.copy()
    prev2 = s2.copy()

    # salvar buffers
    save_src1.append(s1.copy())
    save_src2.append(s2.copy())

    stereo = np.stack([s1, s2], axis=1)
    outdata[:] = stereo

    dt = time.time() - t0
    print(f"Inference {dt:.3f}s")


print("Running... CTRL+C para parar")

try:
    with sd.Stream(
        samplerate=SR,
        blocksize=BLOCK,
        channels=2,
        dtype="float32",
        callback=callback,
    ):
        while True:
            time.sleep(1)

except KeyboardInterrupt:
    print("Stopping... salvando WAVs")

    src1 = np.concatenate(save_src1)
    src2 = np.concatenate(save_src2)

    sf.write("source1_live.wav", src1, SR)
    sf.write("source2_live.wav", src2, SR)

    print("Arquivos salvos:")
    print("source1_live.wav")
    print("source2_live.wav")