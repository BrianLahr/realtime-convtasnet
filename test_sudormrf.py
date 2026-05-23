import os, sys
import numpy as np
import torch
import torchaudio
import matplotlib.pyplot as plt
import IPython.display as ipd
from asteroid.metrics import get_metrics
from pprint import pprint
import soundfile as sf  # <-- adicionado para salvar WAVs sem depender do torchcodec

# 🔧 FIX CRÍTICO: garantir que o pacote seja encontrado como 'sudo_rm_rf'
project_root = os.path.abspath("./sudo_rm_rf")
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 🔧 fallback robusto para evitar crash do TorchCodec
def safe_load_audio(path):
    try:
        wav, sr = torchaudio.load(path)
        return wav, sr
    except Exception as e:
        print(f"[WARN] torchaudio falhou, usando soundfile: {e}")
        data, sr = sf.read(path)
        data = torch.tensor(data).float()
        # garantir formato (channels, time)
        if data.ndim == 1:
            data = data.unsqueeze(0)
        else:
            data = data.T
        return data, sr

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
torch.cuda.empty_cache()

# Get the pretrained models
print("Pre-trained models available:")
for model_name in os.listdir('./sudo_rm_rf/pretrained_models'):
    print(model_name)

def normalize_tensor_wav(wav_tensor, eps=1e-8, std=None):
    mean = wav_tensor.mean(-1, keepdim=True)
    if std is None:
        std = wav_tensor.std(-1, keepdim=True)
    return (wav_tensor - mean) / (std + eps)

# 🔧 corrigido: paths quebrados
anechoic_model_p = './sudo_rm_rf/pretrained_models/Improved_Sudormrf_U36_Bases2048_WSJ02mix.pt'
noisy_reverberant_model_p = './sudo_rm_rf/pretrained_models/Improved_Sudormrf_U36_Bases4096_WHAMRexclmark.pt'

# Load the appropriate class modules
import sudo_rm_rf.dnn.experiments.utils.mixture_consistency as mixture_consistency
import sudo_rm_rf.dnn.models.improved_sudormrf as improved_sudormrf
import sudo_rm_rf.dnn.models.groupcomm_sudormrf_v2 as sudormrf_gc_v2

# 🔧 usa seus próprios arquivos locais
base_path = 'F:/Brian/Documentos/Audio/realtime-convtasnet/dataset_mix'

wav_path = os.path.join(base_path, 'mix_0.wav')

# Carrega os áudios e captura a taxa de amostragem (usaremos a da mistura como referência)
s1, sr1 = safe_load_audio(os.path.join(base_path, 's1_0.wav'))
s2, sr2 = safe_load_audio(os.path.join(base_path, 's2_0.wav'))
anechoic_sampled_mixture, sr = safe_load_audio(wav_path)

# Verificação simples: as taxas devem ser iguais (senão, avisa e usa a da mistura)
if sr1 != sr or sr2 != sr:
    print(f"[AVISO] Taxas de amostragem diferentes: mix={sr}, s1={sr1}, s2={sr2}. Usando sr={sr} para todos.")

ground_truth_sources = torch.stack([
    s1[0],
    s2[0]
])

waveform = anechoic_sampled_mixture.detach().numpy()[0]

plt.plot(waveform)
plt.title("Anechoic Mixture")
plt.show()
plt.close()

plt.specgram(waveform)

ipd.display(ipd.Audio(waveform, rate=sr))  # usa sr real

# ---------- CRIA DIRETÓRIO PARA SALVAR OS .WAV ----------
output_dir = os.path.join(base_path, "output_wavs")
os.makedirs(output_dir, exist_ok=True)

# Função auxiliar para salvar usando soundfile (compatível com Windows)
def save_wav_soundfile(tensor, path, sample_rate):
    array = tensor.detach().cpu().numpy()

    # garantir shape (time, channels)
    if array.ndim == 1:
        array = array[:, None]
    elif array.shape[0] < array.shape[1]:
        array = array.T

    # normalização para evitar áudio quase mudo
    peak = np.max(np.abs(array))
    if peak > 1e-8:
        array = array / peak * 0.95

    array = array.astype(np.float32)

    sf.write(path, array, sample_rate, subtype='PCM_16')
    print(f"Salvo: {path} | peak={peak:.6f}")

# Salva a mistura original (opcional, mas útil para referência)
mix_save_path = os.path.join(output_dir, "mix_original.wav")
save_wav_soundfile(anechoic_sampled_mixture, mix_save_path, sr)
print(f"Mistura salva em: {mix_save_path}")

# Load a pretrained model
anechoic_separation_model = torch.load(anechoic_model_p, weights_only=False)
anechoic_separation_model_config = os.path.basename(anechoic_model_p)
type_of_model = anechoic_separation_model_config.split('_')[0]

if type_of_model == "Improved":
    model = improved_sudormrf.SuDORMRF(
            out_channels=anechoic_separation_model.out_channels,
            in_channels=anechoic_separation_model.in_channels,
            num_blocks=anechoic_separation_model.num_blocks,
            upsampling_depth=anechoic_separation_model.upsampling_depth,
            enc_kernel_size=anechoic_separation_model.enc_kernel_size,
            enc_num_basis=anechoic_separation_model.enc_num_basis,
            num_sources=anechoic_separation_model.num_sources,)
else:
    model = sudormrf_gc_v2.GroupCommSudoRmRf(
            out_channels=anechoic_separation_model.out_channels,
            in_channels=anechoic_separation_model.in_channels,
            num_blocks=anechoic_separation_model.num_blocks,
            upsampling_depth=anechoic_separation_model.upsampling_depth,
            enc_kernel_size=anechoic_separation_model.enc_kernel_size,
            enc_num_basis=anechoic_separation_model.enc_num_basis,
            num_sources=anechoic_separation_model.num_sources,)
model.load_state_dict(anechoic_separation_model.state_dict())
# model = torch.nn.DataParallel(model).cuda()

# Normalize the waveform and apply the model
input_mix_std = anechoic_sampled_mixture.std(-1, keepdim=True)
input_mix_mean = anechoic_sampled_mixture.mean(-1, keepdim=True)
input_mix = (anechoic_sampled_mixture - input_mix_mean) / (input_mix_std + 1e-9)

# Apply the model
with torch.no_grad():
    rec_sources_wavs = model(input_mix.unsqueeze(1))

# # In case you are using the pre-trained models with Group communication
# # please also use the mixture consistency right after the estimated waveforms
if "GroupCom" in anechoic_model_p:
    rec_sources_wavs = mixture_consistency.apply(rec_sources_wavs, input_mix.unsqueeze(1))

# Rescale the input sources with the mixture mean and variance
rec_sources_wavs = (rec_sources_wavs * input_mix_std) + input_mix_mean
# It is that simple!

# We can also find the appropriate order of the sources
import asteroid
pairwise_negsisdr_func = asteroid.losses.PairwiseNegSDR("sisdr")
sisdrs = -pairwise_negsisdr_func(rec_sources_wavs, ground_truth_sources.unsqueeze(0))
if sisdrs[0, 0, 0] + sisdrs[0, 1, 1] < sisdrs[0, 1, 0] + sisdrs[0, 0, 1]:
    rec_sources_wavs = torch.flip(rec_sources_wavs, [1])
    print("Changed the order of sources for best allignment")

# Plot the separated waveforms and their corresponding metrics
for src_idx in range(rec_sources_wavs.shape[1]):
    est_waveform = rec_sources_wavs[0, src_idx].detach().numpy()
    gt_waveform = ground_truth_sources[src_idx].detach().numpy()

    # ---------- SALVAR OS ARQUIVOS .WAV USANDO SOUNDFILE ----------
    # Estimated source
    est_tensor = rec_sources_wavs[0, src_idx].unsqueeze(0).cpu()  # shape (1, time)
    est_save_path = os.path.join(output_dir, f"estimated_source_{src_idx+1}.wav")
    save_wav_soundfile(est_tensor, est_save_path, sr)

    print(f"Source {src_idx+1}")
    print("min:", est_waveform.min())
    print("max:", est_waveform.max())
    print("std:", est_waveform.std())

    # Ground truth source
    gt_tensor = ground_truth_sources[src_idx].unsqueeze(0).cpu()  # shape (1, time)
    gt_save_path = os.path.join(output_dir, f"ground_truth_source_{src_idx+1}.wav")
    save_wav_soundfile(gt_tensor, gt_save_path, sr)

    # ---------- PLOTS E AUDIO NO NOTEBOOK (MANTIDOS) ----------
    fig, ax = plt.subplots(1, 2, figsize=(14,5))
    ax[0].plot(est_waveform)
    ax[1].plot(gt_waveform)
    ax[0].set_title(f"Estimated Source: {src_idx + 1}")
    ax[1].set_title(f"Ground-truth Source: {src_idx + 1}")
    plt.show()
    plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(14,5))
    ax[0].specgram(est_waveform)
    ax[1].specgram(gt_waveform)
    ax[0].set_title(f"Estimated Source: {src_idx + 1}")
    ax[0].set_ylabel(f"Frequency")
    ax[0].set_xlabel(f"Time")
    ax[1].set_title(f"Ground-truth Source: {src_idx + 1}")
    ax[1].set_ylabel(f"Frequency")
    ax[1].set_xlabel(f"Time")
    plt.show()
    plt.close()

    ipd.display(ipd.Audio(est_waveform, rate=sr))
    ipd.display(ipd.Audio(gt_waveform, rate=sr))

metrics_dict = get_metrics(input_mix[0].detach().numpy(),
                           normalize_tensor_wav(ground_truth_sources).detach().numpy(),
                           normalize_tensor_wav(rec_sources_wavs[0]).detach().numpy(),
                           compute_permutation=True, sample_rate=sr, metrics_list='all')
pprint(metrics_dict)