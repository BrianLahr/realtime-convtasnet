import sounddevice as sd
import numpy as np
import time

from realtime.separator_v3 import SeparatorV3
from realtime.worker import InferenceWorker
from realtime.recorder import Recorder
from realtime.metrics import cpu_usage, ram_usage

SR = 16000
BLOCK = 1600          # 200 ms
WINDOW = 16000        # 2 s contexto

ring = np.zeros(WINDOW, dtype=np.float32)

sep = SeparatorV3(device="cpu")
worker = InferenceWorker(sep)
rec = Recorder()

last_s1 = np.zeros(BLOCK, dtype=np.float32)
last_s2 = np.zeros(BLOCK, dtype=np.float32)


def callback(indata, outdata, frames, time_info, status):
    global ring, last_s1, last_s2

    x = indata[:, 0].astype(np.float32)

    ring[:-BLOCK] = ring[BLOCK:]
    ring[-BLOCK:] = x

    if not worker.in_q.full():
        worker.in_q.put(ring.copy())

    if not worker.out_q.empty():
        s1, s2, dt = worker.out_q.get()

        s1 = s1[-BLOCK:]
        s2 = s2[-BLOCK:]

        last_s1 = s1
        last_s2 = s2

        rec.append(s1, s2)

        print(
            f"Latency {dt*1000:.1f} ms | CPU {cpu_usage():.0f}% | RAM {ram_usage():.0f} MB"
        )

    stereo = np.stack([last_s1, last_s2], axis=1)
    outdata[:] = stereo


print("V3 running... CTRL+C")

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
    worker.stop()
    rec.save(SR)

    import numpy as np
    import soundfile as sf

    s1, _ = sf.read("source1_v3.wav")
    s2, _ = sf.read("source2_v3.wav")

    n = min(len(s1), len(s2))
    s1 = s1[:n]
    s2 = s2[:n]

    corr = np.corrcoef(s1, s2)[0, 1]
    leakage = np.mean((s1 * s2) ** 2)

    print("Saved WAV files.")
    print(f"Correlation: {corr:.4f}")
    print(f"Leakage: {leakage:.6f}")