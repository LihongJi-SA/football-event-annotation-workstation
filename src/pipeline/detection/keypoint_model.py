import torch
import torch.nn as nn
import numpy as np

from .keypoint_network import get_hrnet_model


class KeypointModel(nn.Module):
    def __init__(self, n_heatmaps: int = 57):
        super(KeypointModel, self).__init__()
        backbone = get_hrnet_model(False)
        head = nn.Conv2d(
            in_channels=backbone.get_n_channels_out(),
            out_channels=n_heatmaps,
            kernel_size=(3, 3),
            padding="same",
        )
        self.unnormalized_model = nn.Sequential(
            backbone,
            head,
        )
        self.n_heatmaps = n_heatmaps

    def forward(self, x: torch.Tensor):
        return torch.sigmoid(self.forward_unnormalized(x))

    def forward_unnormalized(self, x: torch.Tensor):
        return self.unnormalized_model(x)

    @torch.no_grad()
    def get_keypoints(self, x: torch.Tensor):
        batch_heatmaps = self.forward(x)
        batch_coords = []
        for heatmaps in batch_heatmaps:
            coords = []
            for i in range(self.n_heatmaps):
                heatmap = heatmaps[i].detach().cpu().numpy()
                H, W = heatmap.shape
                y, x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
                score = float(heatmap[y, x])
                x_n = x / max(1, W - 1)
                y_n = y / max(1, H - 1)
                if score > 0.01:
                    coords.append((i, x_n, y_n, score))
            batch_coords.append(coords)
        return batch_coords
