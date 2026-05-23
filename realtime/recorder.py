import soundfile as sf
import numpy as np


class Recorder:
    def __init__(self):
        self.src1 = []
        self.src2 = []

    def append(self, s1, s2):
        self.src1.append(s1.copy())
        self.src2.append(s2.copy())

    def save(self, sr=8000):
        sf.write("source1_v3.wav", np.concatenate(self.src1), sr)
        sf.write("source2_v3.wav", np.concatenate(self.src2), sr)