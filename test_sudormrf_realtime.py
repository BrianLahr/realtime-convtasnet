import os
import sys
import torch
import torchaudio
import torchaudio.functional as F
import sounddevice as sd
import soundfile as sf
import numpy as np
import threading
import queue
import time
import signal
import onnxruntime as ort
from collections import deque

# =====================================================
# REALTIME SOURCE SEPARATION — SuDoRM-RF (ONNX)
# =====================================================

# ---------------- CONFIG ----------------
MIC_SR      = 48000
MODEL_SR    = 8000
CHANNELS    = 1

CHUNK_MS    = 60
WINDOW_MS   = 240
LOOKAHEAD_MS = 80

QUEUE_MAX   = 256

DEVICE = "cpu"   # ONNX usará CPUExecutionProvider

OUT1 = "F:\\Brian\\Documentos\\Audio\\realtime-convtasnet\\sudormrf_source1.wav"
OUT2 = "F:\\Brian\\Documentos\\Audio\\realtime-convtasnet\\sudormrf_source2.wav"

PLAY_GAIN = 0.85

# ---- Caminho do modelo ONNX exportado (deve estar no mesmo diretório) ----
ONNX_MODEL_PATH = "sudormrf_4096_fp32.onnx"

# -----------------------------------------

chunk_mic   = int(MIC_SR   * CHUNK_MS    / 1000)   # 2880 @ 48kHz
chunk_model = int(MODEL_SR * CHUNK_MS    / 1000)   # 480  @ 8kHz
look_mic    = int(MIC_SR   * LOOKAHEAD_MS / 1000)  # 3840 @ 48kHz
look_model  = int(MODEL_SR * LOOKAHEAD_MS / 1000)  # 640  @ 8kHz
window_model = int(MODEL_SR * WINDOW_MS  / 1000)   # 1920 @ 8kHz

print("=" * 60)
print("Realtime Separator — SuDoRM-RF (ONNX)")
print(f"Device: {DEVICE} (ONNX CPU)")
print(f"Mic SR: {MIC_SR} Hz  |  Model SR: {MODEL_SR} Hz")
print(f"Chunk: {CHUNK_MS} ms ({chunk_model} samples)")
print(f"Window: {WINDOW_MS} ms ({window_model} samples)")
print(f"LookAhead: {LOOKAHEAD_MS} ms ({look_model} samples)")
print(f"Input block: {chunk_mic} samples @ {MIC_SR}Hz")
print("=" * 60)

# =====================================================
# CARREGA MODELO ONNX
# =====================================================
print(f"Carregando modelo ONNX: {ONNX_MODEL_PATH}")

# Verifica se o arquivo existe
if not os.path.isfile(ONNX_MODEL_PATH):
    print(f"ERRO: Arquivo {ONNX_MODEL_PATH} não encontrado!")
    print("Certifique-se de que o modelo foi exportado corretamente.")
    sys.exit(1)

# Configura sessão ONNX para máxima performance
sess_options = ort.SessionOptions()
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess_options.intra_op_num_threads = 4      # Ajuste conforme seu CPU
sess_options.inter_op_num_threads = 2

session = ort.InferenceSession(
    ONNX_MODEL_PATH,
    sess_options,
    providers=["CPUExecutionProvider"]      # Use "CUDAExecutionProvider" se tiver GPU
)

input_name = session.get_inputs()[0].name
input_shape = session.get_inputs()[0].shape
print(f"Entrada ONNX: {input_name} shape esperado: {input_shape}")

NUM_SOURCES = 2  # O modelo Improved separa 2 fontes
IS_GROUPCOM = False  # Improved, não GroupCom

print(f"Modelo carregado. Fontes: {NUM_SOURCES}\n")

# =====================================================
# GLOBALS
# =====================================================
audio_q = queue.Queue(maxsize=QUEUE_MAX)
running = True

capture_chunks   = 0
processed_chunks = 0
dropped_chunks   = 0

MAX_CHUNKS = 100000
sources_all = [[None] * MAX_CHUNKS for _ in range(NUM_SOURCES)]
chunk_index = 0

# Rolling buffer: (1, 1, window_model) — usado para dar contexto ao modelo
buffer = torch.zeros(1, 1, window_model, device="cpu")

proc_times = deque(maxlen=100)

# Look-ahead cache (armazena áudio bruto 48kHz)
future_cache        = np.zeros(0, dtype=np.float32)
future_cache_needed = chunk_mic + look_mic

# =====================================================
# PRE-ALOCA RESAMPLER (EVITA RECRIAÇÃO A CADA CHUNK)
# =====================================================
resampler = torchaudio.transforms.Resample(
    orig_freq=MIC_SR,
    new_freq=MODEL_SR,
    resampling_method="sinc_interp_kaiser"
)

# =====================================================
# AUDIO INPUT CALLBACK
# =====================================================
def callback(indata, frames, time_info, status):
    global capture_chunks, dropped_chunks

    if status:
        print("Audio status:", status)

    mono = indata[:, 0].copy()

    try:
        audio_q.put_nowait(mono)
        capture_chunks += 1
    except queue.Full:
        dropped_chunks += 1

# =====================================================
# INFERENCE THREAD — ONNX
# =====================================================
def worker():
    global running, processed_chunks, buffer, future_cache, chunk_index

    last_log          = time.time()
    total_process_time = 0.0

    while running or not audio_q.empty():
        try:
            new_chunk = audio_q.get(timeout=0.2)
        except queue.Empty:
            continue

        # Acumula chunk + lookahead
        future_cache = np.concatenate([future_cache, new_chunk])

        if len(future_cache) < future_cache_needed:
            continue

        t0 = time.time()

        # Pega janela (chunk + lookahead) e avança apenas o chunk principal
        proc         = future_cache[:future_cache_needed]
        future_cache = future_cache[chunk_mic:]

        # Tensor: (1, 1, T_mic)
        x = torch.from_numpy(proc).float().unsqueeze(0).unsqueeze(0).to("cpu")

        # Resample para 8 kHz
        with torch.no_grad():
            x = resampler(x)   # (1, 1, T_model)

        # Auto-gain (mesmo sistema original)
        rms  = torch.sqrt(torch.mean(x ** 2) + 1e-8)
        gain = torch.clamp(0.06 / (rms + 1e-8), 0.5, 4.0)
        x    = torch.clamp(x * gain, -1.0, 1.0)

        # Pega apenas o chunk principal (sem lookahead)
        x_main = x[:, :, :chunk_model]   # (1, 1, chunk_model)

        # Atualiza rolling buffer in-place
        buffer = torch.roll(buffer, -chunk_model, dims=-1)
        buffer[0, 0, -chunk_model:] = x_main[0, 0, :]

        # ── Normalização (mean/std) — necessária para o modelo ──
        buf_flat   = buffer[0, 0]                                # (window_model,)
        input_mean = buf_flat.mean(dim=-1, keepdim=True)
        input_std  = buf_flat.std(dim=-1, keepdim=True)
        input_norm = (buf_flat - input_mean) / (input_std + 1e-9)   # (window_model,)

        # Reshape para inferência: (batch=1, channels=1, time)
        model_input = input_norm.unsqueeze(0).unsqueeze(0)        # (1, 1, window_model)

        # ── Inferência ONNX ──
        # Converter para numpy (float32)
        ort_input = model_input.cpu().numpy().astype(np.float32)
        ort_outputs = session.run(None, {input_name: ort_input})
        est_norm = torch.from_numpy(ort_outputs[0]).to("cpu")     # (1, num_sources, window_model)

        # Nota: mixture_consistency não é necessário para o modelo Improved
        # (apenas para GroupCom). Como estamos usando Improved, pulamos.

        # ── Desnormalização ──
        est = (est_norm * input_std.unsqueeze(-1)) + input_mean.unsqueeze(-1)

        # Extrai a fatia do chunk atual (últimas chunk_model amostras)
        est_chunk = est[0, :, -chunk_model:]   # (num_sources, chunk_model)

        # Armazena cada fonte
        if chunk_index < MAX_CHUNKS:
            for s in range(NUM_SOURCES):
                sources_all[s][chunk_index] = est_chunk[s].cpu().numpy().copy()
            chunk_index += 1

        process_time       = time.time() - t0
        total_process_time += process_time
        proc_times.append(process_time)
        processed_chunks  += 1

        # Log a cada segundo
        if time.time() - last_log > 1.0:
            avg_proc = np.mean(proc_times) * 1000 if proc_times else 0

            audio_processed = (processed_chunks * chunk_model) / MODEL_SR
            real_rtf        = total_process_time / audio_processed if audio_processed > 0 else 0

            cpu_str = ""
            if 'psutil' in sys.modules:
                import psutil
                cpu_str = f" | CPU: {psutil.cpu_percent():.0f}%"

            print(
                f"Chunks: cap={capture_chunks} proc={processed_chunks} "
                f"drop={dropped_chunks} | "
                f"Q={audio_q.qsize()} | "
                f"Proc: {avg_proc:.1f}ms/chunk | "
                f"RTF: {real_rtf:.3f}{cpu_str}"
            )
            last_log = time.time()

# =====================================================
# STOP HANDLER
# =====================================================
def stop_handler(sig, frame):
    global running
    print("\nStopping...")
    running = False

signal.signal(signal.SIGINT, stop_handler)

# =====================================================
# MAIN EXECUTION
# =====================================================
try:
    import psutil
except ImportError:
    psutil = None
    print("(psutil não instalado — CPU usage indisponível)")

# Inicia thread de processamento
thread_sep = threading.Thread(target=worker, daemon=True)
thread_sep.start()

print("Opening microphone...")
print(f"Latency: {CHUNK_MS + LOOKAHEAD_MS}ms")
print("Press CTRL+C to stop.\n")

t_start = time.time()

with sd.InputStream(
    samplerate=MIC_SR,
    blocksize=chunk_mic,
    channels=1,
    callback=callback,
    latency='low'
):
    while running:
        time.sleep(0.01)

t_end = time.time()

# =====================================================
# FINALIZA E SALVA
# =====================================================
print("Finishing...")
thread_sep.join(timeout=2.0)

print("Saving files...")

valid_chunks = chunk_index
if valid_chunks == 0:
    print("No audio processed!")
    sys.exit()

# Monta arrays e normaliza cada fonte
saved_paths = []
arrays      = []

for s in range(NUM_SOURCES):
    arr = np.concatenate(sources_all[s][:valid_chunks])
    peak = np.max(np.abs(arr)) + 1e-9
    arr  = arr / peak
    arrays.append(arr)

# Usa OUT1 / OUT2 para as primeiras duas fontes; cria paths extras se houver mais
out_paths = [OUT1, OUT2]
for s in range(2, NUM_SOURCES):
    base, ext = os.path.splitext(OUT1)
    out_paths.append(f"{base}_source{s+1}{ext}")

for s, (arr, path) in enumerate(zip(arrays, out_paths)):
    sf.write(path, arr.astype(np.float32), MODEL_SR)
    saved_paths.append(path)
    print(f"  Source {s+1} saved: {path}")

# =====================================================
# MÉTRICAS FINAIS
# =====================================================
audio_duration = len(arrays[0]) / MODEL_SR
wall_time      = t_end - t_start

rtf_wall       = wall_time / audio_duration if audio_duration > 0 else 0
avg_proc_time  = np.mean(proc_times) if proc_times else 0
rtf_processing = (avg_proc_time * valid_chunks) / audio_duration if audio_duration > 0 else 0

# Correlação entre fonte 0 e fonte 1 (se houver pelo menos 2)
corr = 0.0
if NUM_SOURCES >= 2:
    n    = min(10000, len(arrays[0]))
    corr = np.corrcoef(arrays[0][:n], arrays[1][:n])[0, 1]

print("\n" + "=" * 60)
print("RESULTS — SuDoRM-RF (ONNX)")
print("=" * 60)
print(f"Model:            {os.path.basename(ONNX_MODEL_PATH)}")
print(f"Num sources:      {NUM_SOURCES}")
print(f"Chunks captured:  {capture_chunks}")
print(f"Chunks processed: {processed_chunks}")
print(f"Chunks saved:     {valid_chunks}")
print(f"Chunks dropped:   {dropped_chunks}")
print(f"Audio duration:   {audio_duration:.2f}s")
print(f"Wall time:        {wall_time:.2f}s")
print(f"Avg process time: {avg_proc_time*1000:.1f}ms/chunk")
print(f"RTF (wall):       {rtf_wall:.4f}  {'✓' if rtf_wall < 1 else '✗'}")
print(f"RTF (processing): {rtf_processing:.4f}  {'✓' if rtf_processing < 1 else '✗'}")
if rtf_processing > 0:
    print(f"Real-time factor: {1/rtf_processing:.1f}x real-time")
if NUM_SOURCES >= 2:
    print(f"Correlation s1/s2:{corr:.4f}")
print(f"Latency:          {CHUNK_MS + LOOKAHEAD_MS}ms")
for p in saved_paths:
    print(f"Saved:            {p}")
print("=" * 60)

if rtf_processing > 0 and rtf_processing < 1:
    print(f"\n✓ Sistema APTO para tempo real! ({1/rtf_processing:.1f}x mais rápido)")
    if rtf_wall > 1:
        print("  Wall time > 1 por overhead do SO (normal).")
elif rtf_processing > 0:
    print(f"\n✗ Sistema LENTO para tempo real.")
    print(f"  Necessário {(rtf_processing - 1) * 100:.0f}% de melhoria.")
    print("  Dicas: aumente intra_op_num_threads, reduza WINDOW_MS ou use GPU.")