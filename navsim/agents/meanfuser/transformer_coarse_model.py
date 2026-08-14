import torch
import torch.nn as nn
import torch.nn.functional as F

from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.utils import ACTION_DIM_DELTA, HORIZON, cumsum_traj, diff_traj


class TransformerCoarseTrajectoryHead(nn.Module):
    def __init__(self, config: MeanfuserConfig):
        super().__init__()
        self._config = config

        bev_decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.bev_decoder = nn.TransformerDecoder(bev_decoder_layer, config.coarse_decoder_layers)

        context_decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.context_decoder = nn.TransformerDecoder(context_decoder_layer, config.coarse_decoder_layers)

        self.status_proj = nn.Linear(config.tf_d_model, config.tf_d_model, bias=False)
        self.norm = nn.LayerNorm(config.tf_d_model)
        self.trajectory_recon = nn.Sequential(
            nn.Linear(config.tf_d_model, config.tf_d_model, bias=False),
            nn.SiLU(),
            nn.Linear(config.tf_d_model, config.tf_d_model, bias=False),
            nn.SiLU(),
            nn.Linear(config.tf_d_model, HORIZON * ACTION_DIM_DELTA, bias=False),
        )
        self.loss_fn = nn.L1Loss(reduction="mean")

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.MultiheadAttention):
            for name in ["in_proj_weight", "q_proj_weight", "k_proj_weight", "v_proj_weight"]:
                weight = getattr(module, name, None)
                if weight is not None:
                    nn.init.normal_(weight, mean=0.0, std=0.02)
            for name in ["in_proj_bias", "bias_k", "bias_v"]:
                bias = getattr(module, name, None)
                if bias is not None:
                    nn.init.zeros_(bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def get_coarse_loss(self, predictions, targets):
        pred_diff_traj = predictions["coarse_diff_traj"]
        gt_diff_traj = diff_traj(targets["trajectory"].to(pred_diff_traj.dtype))
        return self.loss_fn(pred_diff_traj, gt_diff_traj)

    def forward(self, encoder_outputs):
        query = encoder_outputs["trajectory_query"]
        query = self.bev_decoder(query, encoder_outputs["bev_query"])

        context_query = encoder_outputs.get("context_query", None)
        if context_query is not None:
            query = self.context_decoder(query, context_query)

        query = self.norm(query + self.status_proj(encoder_outputs["status_query"]))
        coarse_diff_traj = self.trajectory_recon(query.squeeze(1)).view(-1, HORIZON, ACTION_DIM_DELTA)
        coarse_trajectory = cumsum_traj(coarse_diff_traj)

        return {
            "coarse_diff_traj": coarse_diff_traj,
            "coarse_trajectory": coarse_trajectory,
        }
