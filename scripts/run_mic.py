# scripts\run_mic.py

import sys
import os

sys.path.append(os.path.abspath("."))

from realtime.audio_io import AudioIO
from realtime.separator import Separator
from realtime.streamer import Streamer

audio = AudioIO(
    samplerate=8000,
    blocksize=1024,
)

sep = Separator(device="cpu")

audio.start()

stream = Streamer(audio, sep)

try:
    stream.run()
except KeyboardInterrupt:
    audio.stop()
    print("Stopped.")