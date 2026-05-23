import sounddevice as sd
import soundfile as sf

fs = 8000

print("Gravando 5 segundos...")
audio = sd.rec(int(5*fs), samplerate=fs, channels=1)
sd.wait()

sf.write("mic_test.wav", audio, fs)

print("Salvo mic_test.wav")