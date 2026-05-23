# realtime\separator_real.py

import torch
import torchaudio


class RealSeparator:
    def __init__(self, device="cpu"):
        self.device = device

        bundle = torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX
        self.model = bundle.get_model().to(device)
        self.model.eval()

    @torch.no_grad()
    def process(self, audio):
        # audio numpy [T]

        x = torch.tensor(audio, dtype=torch.float32)
        x = x.unsqueeze(0).unsqueeze(0).to(self.device)

        y = self.model(x)[0].cpu().numpy()

        return y[0], y[1]