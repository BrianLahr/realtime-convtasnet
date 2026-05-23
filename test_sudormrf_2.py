import os, sys
import numpy as np
import torch
import torchaudio
import torchaudio.functional as F
import soundfile as sf

# =====================================================
# PATH FIX
# =====================================================
project_root = os.path.abspath("./sudo_rm_rf")
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# =====================================================
# IMPORTS SUDO RM RF
# =====================================================
import sudo_rm_rf.dnn.experiments.utils.mixture_consistency as mixture_consistency
import sudo_rm_rf.dnn.models.improved_sudormrf as improved_sudormrf
import sudo_rm_rf.dnn.models.groupcomm_sudormrf_v2 as sudormrf_gc_v2

# =====================================================
# SAFE LOAD
# =====================================================
def safe_load_audio(path):
    try:
        wav, sr = torchaudio.load(path)
    except:
        data, sr = sf.read(path)
        wav = torch.tensor(data).float()
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        else:
            wav = wav.T
    return wav, sr

# =====================================================
# SAVE WAV (CORRIGIDO)
# =====================================================
def save_wav(tensor, path, sr):
    arr = tensor.detach().cpu().numpy()

    # garantir (time, channels)
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.shape[0] < arr.shape[1]:
        arr = arr.T

    # normalizar (evitar silêncio)
    peak = np.max(np.abs(arr))
    if peak > 1e-8:
        arr = arr / peak * 0.95

    sf.write(path, arr.astype(np.float32), sr, subtype='PCM_16')

# =====================================================
# CONFIG
# =====================================================
TARGET_SR = 8000  # ⚠️ MODELOS SUDO-RM-RF USAM 8kHz

base_path = 'F:/Brian/Documentos/Audio/realtime-convtasnet'
audio_path = os.path.join(base_path, 'mixed_speech_2_sources.wav')

models_dir = './sudo_rm_rf/pretrained_models'
output_root = os.path.join(base_path, "outputs_all_models")
os.makedirs(output_root, exist_ok=True)

# =====================================================
# LOAD MIXTURE
# =====================================================
mix, sr = safe_load_audio(audio_path)

print(f"\nAudio original:")
print(f"Shape: {mix.shape} | SR: {sr}")

# -----------------------------------------------------
# 🔥 FORÇAR MONO
# -----------------------------------------------------
if mix.shape[0] > 1:
    mix = mix.mean(dim=0, keepdim=True)
    print("Convertido para mono")

# -----------------------------------------------------
# 🔥 RESAMPLE CORRETO
# -----------------------------------------------------
if sr != TARGET_SR:
    print(f"Resampling: {sr} → {TARGET_SR}")
    mix = F.resample(mix, orig_freq=sr, new_freq=TARGET_SR)
    sr = TARGET_SR

print(f"Após resample: shape={mix.shape}, sr={sr}")

# -----------------------------------------------------
# NORMALIZAÇÃO
# -----------------------------------------------------
input_std = mix.std(-1, keepdim=True)
input_mean = mix.mean(-1, keepdim=True)
input_mix = (mix - input_mean) / (input_std + 1e-9)

# =====================================================
# LIST MODELS
# =====================================================
model_files = [f for f in os.listdir(models_dir) if f.endswith(".pt")]

print("\nModelos encontrados:")
for m in model_files:
    print(m)

# =====================================================
# LOOP PRINCIPAL
# =====================================================
for model_name in model_files:
    print("\n" + "="*60)
    print(f"Rodando modelo: {model_name}")

    model_path = os.path.join(models_dir, model_name)
    output_dir = os.path.join(output_root, model_name.replace(".pt", ""))
    os.makedirs(output_dir, exist_ok=True)

    # -------------------------------------------------
    # LOAD MODEL
    # -------------------------------------------------
    loaded = torch.load(model_path, weights_only=False)
    type_of_model = model_name.split('_')[0]

    if type_of_model == "Improved":
        model = improved_sudormrf.SuDORMRF(
            out_channels=loaded.out_channels,
            in_channels=loaded.in_channels,
            num_blocks=loaded.num_blocks,
            upsampling_depth=loaded.upsampling_depth,
            enc_kernel_size=loaded.enc_kernel_size,
            enc_num_basis=loaded.enc_num_basis,
            num_sources=loaded.num_sources,
        )
    else:
        model = sudormrf_gc_v2.GroupCommSudoRmRf(
            out_channels=loaded.out_channels,
            in_channels=loaded.in_channels,
            num_blocks=loaded.num_blocks,
            upsampling_depth=loaded.upsampling_depth,
            enc_kernel_size=loaded.enc_kernel_size,
            enc_num_basis=loaded.enc_num_basis,
            num_sources=loaded.num_sources,
        )

    model.load_state_dict(loaded.state_dict())
    model.eval()

    # -------------------------------------------------
    # INFERÊNCIA
    # -------------------------------------------------
    with torch.no_grad():
        est = model(input_mix.unsqueeze(1))

    # mixture consistency
    if "GroupCom" in model_name:
        est = mixture_consistency.apply(est, input_mix.unsqueeze(1))

    # rescale
    est = (est * input_std) + input_mean

    # -------------------------------------------------
    # SAVE OUTPUTS
    # -------------------------------------------------
    for i in range(est.shape[1]):
        tensor = est[0, i].unsqueeze(0)

        out_path = os.path.join(output_dir, f"source_{i+1}.wav")
        save_wav(tensor, out_path, sr)

        arr = tensor.numpy()
        print(f"Source {i+1} | min={arr.min():.5f} max={arr.max():.5f} std={arr.std():.5f}")

    # salvar mistura
    save_wav(mix, os.path.join(output_dir, "mixture.wav"), sr)

print("\n✅ Todos os modelos processados!")