# realtime\stream_buffer.py

import numpy as np


class CircularBuffer:
    def __init__(self, size):
        self.size = size
        self.buf = np.zeros(size, dtype=np.float32)

    def push(self, x):
        n = len(x)
        self.buf = np.roll(self.buf, -n)
        self.buf[-n:] = x

    def get(self):
        return self.buf.copy()