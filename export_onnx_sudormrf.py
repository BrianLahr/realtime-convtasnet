import os
import sys
import torch

# =====================================================
# 1. CONFIGURAÇÃO DE PATH E IMPORTS
# =====================================================
project_root = os.path.abspath("./sudo_rm_rf")
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import sudo_rm_rf.dnn.models.improved_sudormrf as improved_sudormrf

# =====================================================
# 2. CONFIGURAÇÕES DOS ARQUIVOS
# =====================================================
CHECKPOINT_PATH = "./sudo_rm_rf/pretrained_models/Improved_Sudormrf_U36_Bases4096_WHAMRexclmark.pt"
ONNX_OUTPUT_PATH = "sudormrf_4096_fp32.onnx"

print("="*60)
print("📦 EXPORTADOR ONNX - SUDO-RM-RF (FP32) - FIXED SHAPE")
print("="*60)

# =====================================================
# 3. CARREGAR CHECKPOINT E INSTANCIAR MODELO
# =====================================================
print(f"Lendo checkpoint: {CHECKPOINT_PATH}...")
try:
    ckpt = torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=False)
except FileNotFoundError:
    print(f"❌ Erro: Arquivo {CHECKPOINT_PATH} não encontrado.")
    sys.exit(1)

model = improved_sudormrf.SuDORMRF(
    out_channels=ckpt.out_channels,
    in_channels=ckpt.in_channels,
    num_blocks=ckpt.num_blocks,
    upsampling_depth=ckpt.upsampling_depth,
    enc_kernel_size=ckpt.enc_kernel_size,
    enc_num_basis=ckpt.enc_num_basis,
    num_sources=ckpt.num_sources,
)

model.load_state_dict(ckpt.state_dict())
model.eval()
model.cpu()

# =====================================================
# 4. CALCULAR TAMANHO DO MODELO
# =====================================================
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
size_mb = (total_params * 4) / (1024 * 1024)

print("\n📊 INFORMAÇÕES DO MODELO:")
print(f"  - Nome/Tipo: Improved U{ckpt.num_blocks} Bases{ckpt.enc_num_basis}")
print(f"  - Total de Parâmetros: {total_params:,}")
print(f"  - Tamanho Estimado (FP32): {size_mb:.2f} MB")
print(f"  - Fontes (Sources): {ckpt.num_sources}")

# =====================================================
# 5. EXPORTAR PARA ONNX
# =====================================================
print(f"\n⚙️  Iniciando exportação para ONNX...")

# Usaremos EXATAMENTE o tamanho da janela do seu sistema de tempo real (1920 samples).
# 1920 é perfeitamente divisível por 640 (o tamanho de bloco do modelo), 
# então o padding original nunca seria ativado de qualquer forma.
FIXED_WINDOW_SIZE = 1920
dummy_input = torch.randn(1, 1, FIXED_WINDOW_SIZE, dtype=torch.float32)

# HACK PARA O ONNX: Substituímos a função problemática de padding por uma que 
# apenas devolve a entrada sem mexer. Isso impede o tracer de explodir.
model.pad_to_appropriate_length = lambda x: x

try:
    torch.onnx.export(
        model,                           
        dummy_input,                     
        ONNX_OUTPUT_PATH,                
        export_params=True,              
        opset_version=15,                # Estável para operações de áudio
        do_constant_folding=True,        
        input_names=['input'],           
        output_names=['output'],
        # REMOVIDO: dynamic_axes. 
        # Exportar com tamanho fixo acelera o modelo ONNX drasticamente
        # e é perfeito para o seu sistema em C++ / Realtime.
    )
    print(f"✅ Sucesso! Modelo exportado como: {ONNX_OUTPUT_PATH}")
    print(f"✅ Otimizado para buffers exatos de {FIXED_WINDOW_SIZE} samples.")
except Exception as e:
    print(f"❌ Erro durante a exportação: {e}")