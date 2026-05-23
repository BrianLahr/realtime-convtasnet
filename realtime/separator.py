# realtime\separator.py

import torch
import numpy as np
from models.convtasnet_tiny import TinyConvTasNet


class Separator:
    def __init__(self, device="cpu"):
        self.device = device

        self.model = TinyConvTasNet().to(device)
        self.model.eval()

    @torch.no_grad()
    def process(self, audio_chunk):
        # numpy [samples]

        x = torch.tensor(audio_chunk, dtype=torch.float32)
        x = x.unsqueeze(0).unsqueeze(0).to(self.device)

        y = self.model(x)[0].cpu().numpy()

        return y[0], y[1]