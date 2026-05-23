# realtime\streamer.py

import sounddevice as sd
import numpy as np
import time


class Streamer:
    def __init__(self, audioio, separator):
        self.audio = audioio
        self.sep = separator

    def run(self):
        print("Realtime separation running... CTRL+C to stop")

        while True:
            chunk = self.audio.q.get()

            t0 = time.time()

            s1, s2 = self.sep.process(chunk)

            L = min(len(s1), len(chunk))

            stereo = np.zeros((L, 2), dtype=np.float32)
            stereo[:, 0] = s1[:L]
            stereo[:, 1] = s2[:L]

            sd.play(stereo, self.audio.sr, blocking=False)

            dt = (time.time() - t0) * 1000
            print(f"Latency: {dt:.1f} ms")