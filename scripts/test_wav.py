# scripts\test_wav.py

import soundfile as sf
import numpy as np
from realtime.separator import Separator

audio, sr = sf.read("mixed.wav")

if audio.ndim > 1:
    audio = audio.mean(axis=1)

sep = Separator()

s1, s2 = sep.process(audio)

sf.write("source1.wav", s1, sr)
sf.write("source2.wav", s2, sr)

print("Done.")