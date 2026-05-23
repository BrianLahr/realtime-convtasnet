import os, sys
import numpy as np
import torch
import torchaudio
import torchaudio.functional as F
import soundfile as sf
from pprint import pprint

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
# SAFE LOAD (SOMENTE SOUNDFILE PARA EVITAR TORCHCODEC)
# =====================================================
def safe_load_audio(path):
    data, sr = sf.read(path)
    wav = torch.tensor(data).float()
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    else:
        wav = wav.T   # (channels, time)
    return wav, sr

# =====================================================
# SALVAR WAV (COM NORMALIZAÇÃO DE PICO PARA AUDIBILIDADE)
# =====================================================
def save_wav_normalized(tensor, path, sr):
    arr = tensor.detach().cpu().numpy()
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.shape[0] < arr.shape[1]:
        arr = arr.T
    peak = np.abs(arr).max()
    if peak > 1e-8:
        arr = arr / peak * 0.95
    sf.write(path, arr.astype(np.float32), sr, subtype='PCM_16')

# =====================================================
# AUTO GAIN (COMO NO SEU SISTEMA RT)
# =====================================================
def auto_gain(x, target_rms=0.06, min_gain=0.5, max_gain=4.0):
    rms = torch.sqrt(torch.mean(x ** 2) + 1e-8)
    gain = torch.clamp(target_rms / (rms + 1e-8), min_gain, max_gain)
    return x * gain

# =====================================================
# MÉTRICAS SEM REFERÊNCIA (CEGAS)
# =====================================================
def compute_blind_metrics(mixture, sources, sr):
    """
    mixture: tensor (1, T)
    sources: tensor (num_sources, T)
    Retorna dicionário com métricas cegas.
    """
    mix_np = mixture.squeeze().cpu().numpy()
    src_np = sources.cpu().numpy()
    num_src = src_np.shape[0]

    # 1. Energia da mistura e das fontes
    energy_mix = np.sum(mix_np ** 2)
    energy_src = np.sum(src_np ** 2, axis=1)
    energy_total_src = np.sum(energy_src)
    energy_preserved = energy_total_src / (energy_mix + 1e-8)

    # 2. Correlação entre fontes (matriz de correlação)
    corr_matrix = np.corrcoef(src_np)
    # Pega o maior valor absoluto fora da diagonal
    np.fill_diagonal(corr_matrix, 0)
    max_cross_corr = np.abs(corr_matrix).max()

    # 3. RMS de cada fonte
    rms_sources = np.sqrt(energy_src / len(mix_np))

    # 4. Proporção de energia entre fonte 1 e fonte 2 (se houver 2 fontes)
    energy_ratio = energy_src[0] / (energy_src[1] + 1e-8) if num_src >= 2 else 1.0

    # 5. Distorção harmônica simples (THD) não se aplica. Em vez disso, desvio de energia
    #    (quanto a soma das fontes difere da mistura original)
    reconstruction_error = np.mean((mix_np - np.sum(src_np, axis=0)) ** 2)

    return {
        "energy_preserved": energy_preserved,
        "max_cross_corr": max_cross_corr,
        "rms_sources": rms_sources.tolist(),
        "energy_ratio (src1/src2)": energy_ratio,
        "reconstruction_error (MSE)": reconstruction_error,
    }

# =====================================================
# CONFIGURAÇÕES
# =====================================================
TARGET_SR = 8000               # modelos SuDoRM-RF esperam 8 kHz
AUTO_GAIN_ENABLE = True        # ativar ganho automático (recomendado)
TARGET_RMS = 0.06              # mesmo valor usado no seu sistema tempo real

base_path = 'F:/Brian/Documentos/Audio/realtime-convtasnet'
audio_path = os.path.join(base_path, 'mixed_speech_2_sources.wav')

models_dir = './sudo_rm_rf/pretrained_models'
output_root = os.path.join(base_path, "outputs_all_models_improved")
os.makedirs(output_root, exist_ok=True)

# =====================================================
# CARREGAR MISTURA
# =====================================================
mix, sr = safe_load_audio(audio_path)
print(f"\nOriginal -> shape: {mix.shape}, sr: {sr} Hz")

# Garantir mono
if mix.shape[0] > 1:
    mix = mix.mean(dim=0, keepdim=True)
    print("Convertido para mono")

# Resample para 8 kHz
if sr != TARGET_SR:
    print(f"Resampling: {sr} → {TARGET_SR} Hz")
    mix = F.resample(mix, orig_freq=sr, new_freq=TARGET_SR)
    sr = TARGET_SR

print(f"Final mix -> shape: {mix.shape}, sr: {sr}")

# Aplicar auto‑gain (se habilitado)
if AUTO_GAIN_ENABLE:
    mix_orig = mix.clone()   # guarda original para referência (não usado nas métricas)
    mix = auto_gain(mix, target_rms=TARGET_RMS)
    print(f"Auto‑gain aplicado (target RMS = {TARGET_RMS})")

# Normalização (mean/std) - necessária para o modelo
input_std = mix.std(dim=-1, keepdim=True)
input_mean = mix.mean(dim=-1, keepdim=True)
input_norm = (mix - input_mean) / (input_std + 1e-9)

# =====================================================
# PROCESSAR CADA MODELO
# =====================================================
model_files = [f for f in os.listdir(models_dir) if f.endswith('.pt')]
print(f"\nModelos encontrados: {len(model_files)}")
for mf in model_files:
    print(f"  - {mf}")

# Dicionário para guardar métricas de todos os modelos
all_metrics = {}

for model_name in model_files:
    print("\n" + "="*70)
    print(f"▶️  Modelo: {model_name}")
    model_path = os.path.join(models_dir, model_name)

    # Criar diretório de saída para este modelo
    out_dir = os.path.join(output_root, model_name.replace('.pt', ''))
    os.makedirs(out_dir, exist_ok=True)

    # -------------------------------------------------
    # Carregar checkpoint e instanciar modelo
    # -------------------------------------------------
    try:
        ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
    except Exception as e:
        print(f"  Erro ao carregar checkpoint: {e}")
        continue

    type_of_model = model_name.split('_')[0]

    if type_of_model == "Improved":
        model = improved_sudormrf.SuDORMRF(
            out_channels=ckpt.out_channels,
            in_channels=ckpt.in_channels,
            num_blocks=ckpt.num_blocks,
            upsampling_depth=ckpt.upsampling_depth,
            enc_kernel_size=ckpt.enc_kernel_size,
            enc_num_basis=ckpt.enc_num_basis,
            num_sources=ckpt.num_sources,
        )
    elif type_of_model == "GroupCom":
        model = sudormrf_gc_v2.GroupCommSudoRmRf(
            out_channels=ckpt.out_channels,
            in_channels=ckpt.in_channels,
            num_blocks=ckpt.num_blocks,
            upsampling_depth=ckpt.upsampling_depth,
            enc_kernel_size=ckpt.enc_kernel_size,
            enc_num_basis=ckpt.enc_num_basis,
            num_sources=ckpt.num_sources,
        )
    else:
        print(f"  Tipo de modelo desconhecido: {type_of_model}")
        continue

    model.load_state_dict(ckpt.state_dict())
    model.eval()

    # -------------------------------------------------
    # Inferência
    # -------------------------------------------------
    with torch.no_grad():
        # input_norm: (1, T) -> adicionar dimensão de canal (batch, ch, time)
        est = model(input_norm.unsqueeze(1))   # (1, num_sources, T)

    if "GroupCom" in model_name:
        est = mixture_consistency.apply(est, input_norm.unsqueeze(1))

    # Desnormalizar (reconstruir escala original com mean/std)
    est = (est * input_std) + input_mean

    # est shape: (1, num_sources, T)
    est_sources = est[0]  # (num_sources, T)

    # -------------------------------------------------
    # Métricas cegas (antes de qualquer normalização adicional)
    # -------------------------------------------------
    metrics = compute_blind_metrics(mix, est_sources, sr)
    all_metrics[model_name] = metrics

    print("  Métricas cegas:")
    print(f"    Energia preservada    : {metrics['energy_preserved']:.4f}")
    print(f"    Correlação entre fontes: {metrics['max_cross_corr']:.4f}")
    print(f"    RMS das fontes        : {[f'{x:.5f}' for x in metrics['rms_sources']]}")
    print(f"    Razão energia src1/src2: {metrics['energy_ratio (src1/src2)']:.4f}")
    print(f"    Erro de reconstrução  : {metrics['reconstruction_error (MSE)']:.6f}")

    # -------------------------------------------------
    # Salvar arquivos WAV (com normalização de pico para audibilidade)
    # -------------------------------------------------
    # Salvar a mistura processada (já com auto‑gain e resample)
    save_wav_normalized(mix, os.path.join(out_dir, "mixture_resampled_gain.wav"), sr)

    for i in range(est_sources.shape[0]):
        src_tensor = est_sources[i].unsqueeze(0)   # (1, T)
        out_path = os.path.join(out_dir, f"source_{i+1}.wav")
        save_wav_normalized(src_tensor, out_path, sr)

    print(f"  Saídas salvas em: {out_dir}")

# =====================================================
# RESUMO FINAL DAS MÉTRICAS
# =====================================================
print("\n" + "="*70)
print("📊 RESUMO DAS MÉTRICAS POR MODELO")
print("="*70)
for model_name, m in all_metrics.items():
    print(f"\n{model_name}:")
    print(f"  Energia preservada  : {m['energy_preserved']:.4f}")
    print(f"  Correlação máxima   : {m['max_cross_corr']:.4f}")
    print(f"  RMS (src1, src2)    : {m['rms_sources']}")
    print(f"  Razão energia       : {m['energy_ratio (src1/src2)']:.4f}")

print("\n✅ Processamento completo. Arquivos salvos em:", output_root)