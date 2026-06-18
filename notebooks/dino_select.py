import torch
import torch.nn.functional as F
import numpy as np
from transformers import Dinov2Model
import gc


class DinoSelector:
    def __init__(self, model_path="/home/jyzhang/medsam2/dinov2-base", device='cuda'):
        # 核心：开启隐藏层输出
        self.model = Dinov2Model.from_pretrained(
            model_path,
            local_files_only=True,
            output_hidden_states=True
        ).to(device).eval()
        self.device = device
        self.fg_proto = None
        self.bg_proto = None

    @torch.no_grad()
    def _get_feats(self, img):
        img = img.squeeze(0)
        img = img.to(self.device)
        outputs = self.model(img)
        last_hidden_state = outputs.last_hidden_state
        patch_features = last_hidden_state[:, 1:, :]
        b, l, c = patch_features.shape
        h = w = int(l ** 0.5)
        features = patch_features.reshape(b, h, w, c).permute(0, 3, 1, 2)

        return features

    def set_reference(self, img, mask):
        with torch.no_grad():
            f = self._get_feats(img)
            m_fg = F.interpolate(torch.as_tensor(mask).float(), f.shape[-2:], mode='nearest').to(self.device)
            m_bg = 1.0 - m_fg
            self.fg_proto = F.normalize((f * m_fg).sum((2, 3)) / (m_fg.sum() + 1e-6), dim=1).detach()
            self.bg_proto = F.normalize((f * m_bg).sum((2, 3)) / (m_bg.sum() + 1e-6), dim=1).detach()
            del f, m_fg, m_bg

    @torch.no_grad()
    def select_best_mask(self, img, candidate_masks):
        f = self._get_feats(img)
        best_mask = None
        max_score = -float('inf')

        for m in candidate_masks:
            m_tensor = torch.as_tensor(m).float()
            m_low = F.interpolate(m_tensor[None, None], f.shape[-2:], mode='nearest').to(self.device)

            p = F.normalize((f * m_low).sum((2, 3)) / (m_low.sum() + 1e-6), dim=1).detach()
            sim_fg = (self.fg_proto * p).sum().item()
            sim_bg = (self.bg_proto * p).sum().item()
            score = sim_fg -  sim_bg

            if score > max_score:
                max_score = score
                best_mask = m

            del m_low, p, m_tensor

        del f
        torch.cuda.empty_cache()
        return best_mask