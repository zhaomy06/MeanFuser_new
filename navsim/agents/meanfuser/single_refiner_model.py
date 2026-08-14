import torch
import torch.nn as nn
import torch.nn.functional as F
from navsim.agents.meanfuser.utils import cumsum_traj, diff_traj, HORIZON, ACTION_DIM_DELTA
from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig


class SingleRefinerModel(nn.Module):
    """仿照原始 ARM 模块的单轨迹 Refiner：输入 MeanFlow 输出的 coarse 轨迹，
    只与 context_query 做 cross-attention，直接回归最终 diff 轨迹（与 ARM 一致，
    不采用 residual 叠加 coarse delta 的方式）。"""

    def __init__(self, config: MeanfuserConfig):
        super().__init__()
        self._config = config

        self.traj_encoder = nn.Sequential(
            nn.Linear(HORIZON * ACTION_DIM_DELTA, config.tf_d_model * 2, bias=False),
            nn.ReLU(),
            nn.Linear(config.tf_d_model * 2, config.tf_d_model, bias=False),
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.bev_cross_attn = nn.TransformerDecoder(decoder_layer, 3)

        self.norm1 = nn.LayerNorm(config.tf_d_model)
        self.trajectory_recon = nn.Sequential(
            nn.Linear(config.tf_d_model, config.tf_d_model, bias=False),
            nn.SiLU(),
            nn.Linear(config.tf_d_model, config.tf_d_model, bias=False),
            nn.SiLU(),
            nn.Linear(config.tf_d_model, HORIZON * ACTION_DIM_DELTA, bias=False),
        )

        self.loss_fn = nn.L1Loss(reduction='mean')

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.ModuleList):
            for submodule in module:
                self._init_weights(submodule)
        elif isinstance(module, nn.MultiheadAttention):
            weight_names = [
                'in_proj_weight', 'q_proj_weight', 'k_proj_weight', 'v_proj_weight']
            for name in weight_names:
                weight = getattr(module, name)
                if weight is not None:
                    torch.nn.init.normal_(weight, mean=0.0, std=0.02)

            bias_names = ['in_proj_bias', 'bias_k', 'bias_v']
            for name in bias_names:
                bias = getattr(module, name)
                if bias is not None:
                    torch.nn.init.zeros_(bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def get_refiner_loss(self, predictions, targets):
        pred_delta_traj = predictions["refined_diff_traj"]

        dtype = pred_delta_traj.dtype
        gt_delta_trajectory = diff_traj(targets["trajectory"].to(dtype))
        normal_loss = F.l1_loss(pred_delta_traj, gt_delta_trajectory, reduction='none').mean(dim=(1, 2))

        if "trajectory_long" not in targets or self._config.refine_long_target_prob <= 0:
            return normal_loss.mean()

        long_delta_trajectory = diff_traj(targets["trajectory_long"].to(dtype))
        long_loss = F.l1_loss(pred_delta_traj, long_delta_trajectory, reduction='none').mean(dim=(1, 2))

        if self.training:
            use_long_target = torch.rand_like(normal_loss) < self._config.refine_long_target_prob
        else:
            target_idx = torch.arange(normal_loss.shape[0], device=normal_loss.device)
            use_long_target = target_idx % 2 == 1

        refiner_loss = torch.where(
            use_long_target,
            self._config.refine_long_loss_weight * long_loss,
            normal_loss,
        )
        return refiner_loss.mean()

    def forward(self, outputs_dict, encoder_outputs):
        context_query = encoder_outputs.get('context_query', None)
        coarse_diff_traj = outputs_dict['pred_diff_traj']
        bs = coarse_diff_traj.shape[0]

        if coarse_diff_traj.dim() == 4:
            coarse_diff_traj = coarse_diff_traj.squeeze(1)

        embedded_vocab = self.traj_encoder(coarse_diff_traj.view(bs, -1)).unsqueeze(1)
        cross_attn_output = self.bev_cross_attn(embedded_vocab, context_query).contiguous()

        cross_attn_output = self.norm1(cross_attn_output)
        embedded_vocab = embedded_vocab + cross_attn_output

        waypoints = self.trajectory_recon(embedded_vocab.squeeze(1)).view(bs, HORIZON, ACTION_DIM_DELTA)
        refined_trajectory = cumsum_traj(waypoints)

        return {
            "refined_trajectory": refined_trajectory,
            "refined_diff_traj": waypoints,
        }
