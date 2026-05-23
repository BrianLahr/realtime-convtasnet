# realtime\audio_io.py

import sounddevice as sd
import queue


class AudioIO:
    def __init__(self, samplerate=8000, blocksize=1024):
        self.sr = samplerate
        self.block = blocksize

        self.q = queue.Queue()

    def callback(self, indata, outdata, frames, time, status):
        self.q.put(indata[:, 0].copy())

        outdata[:] = 0

    def start(self):
        self.stream = sd.Stream(
            samplerate=self.sr,
            blocksize=self.block,
            channels=1,
            callback=self.callback,
        )
        self.stream.start()

    def stop(self):
        self.stream.stop()
        self.stream.close()