import torch
import torchaudio
import numpy as np


class SeparatorV3:
    def __init__(self, device="cpu"):
        bundle = torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX
        self.model = bundle.get_model().to(device)
        self.model.eval()
        self.device = device

    def process(self, audio_np):
        x = torch.tensor(audio_np).float().to(self.device)
        x = x.unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            y = self.model(x)

        s1 = y[0, 0].cpu().numpy()
        s2 = y[0, 1].cpu().numpy()

        return s1, s2