import torch
import torch.nn as nn

from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.utils import (
    ACTION_DIM_DELTA,
    HORIZON,
    cumsum_traj,
    diff_traj,
)


def modulate(x, shift, scale):
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class AdaLNCoarseDecoderLayer(nn.Module):
    def __init__(self, config: MeanfuserConfig):
        super().__init__()
        dim = config.tf_d_model

        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(
            dim,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            dim,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, config.tf_d_ffn),
            nn.GELU(approximate="tanh"),
            nn.Dropout(config.tf_dropout),
            nn.Linear(config.tf_d_ffn, dim),
            nn.Dropout(config.tf_dropout),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 9 * dim, bias=True),
        )

    def reset_adaln_zero(self):
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, query, memory, condition):
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_ca,
            scale_ca,
            gate_ca,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaLN_modulation(condition).chunk(9, dim=-1)

        x = modulate(self.norm1(query), shift_msa, scale_msa)
        query = query + gate_msa.unsqueeze(1) * self.self_attn(
            x,
            x,
            x,
            need_weights=False,
        )[0]

        x = modulate(self.norm2(query), shift_ca, scale_ca)
        query = query + gate_ca.unsqueeze(1) * self.cross_attn(
            x,
            memory,
            memory,
            need_weights=False,
        )[0]

        x = modulate(self.norm3(query), shift_mlp, scale_mlp)
        query = query + gate_mlp.unsqueeze(1) * self.mlp(x)
        return query


class AdaLNCoarseDecoder(nn.Module):
    def __init__(self, config: MeanfuserConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [AdaLNCoarseDecoderLayer(config) for _ in range(config.coarse_decoder_layers)]
        )
        self.norm = nn.LayerNorm(config.tf_d_model)

    def reset_adaln_zero(self):
        for layer in self.layers:
            layer.reset_adaln_zero()

    def forward(self, query, memory, condition):
        for layer in self.layers:
            query = layer(query, memory, condition)
        return self.norm(query)


class TransformerCoarseTrajectoryHead(nn.Module):
    def __init__(self, config: MeanfuserConfig):
        super().__init__()
        self._config = config

        # 非 condition-cat 分支使用的 BEV decoder；当前最佳实验开启 condition_decoder，因此不会走该分支。
        bev_decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.bev_decoder = nn.TransformerDecoder(
            bev_decoder_layer, config.coarse_decoder_layers
        )

        # 非 condition-cat 分支使用的 context decoder；当前最佳实验不会走该分支。
        context_decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.context_decoder = nn.TransformerDecoder(
            context_decoder_layer, config.coarse_decoder_layers
        )

        self._use_condition_cat = getattr(
            config, "use_transformer_coarse_condition_cat", False
        )
        self._use_condition_decoder = self._use_condition_cat
        if self._use_condition_decoder:
            # AdaLN decoder: ego status controls each coarse decoder layer through shift/scale/gate.
            self.condition_decoder = AdaLNCoarseDecoder(config)
            coarse_condition_max_tokens = getattr(
                config, "coarse_condition_max_tokens", 1200
            )
            # cond_pos_emb [1, 1200, 128]，覆盖 1024 个 BEV token + 30 个 context token。
            self.cond_pos_emb = nn.Parameter(
                torch.zeros(1, coarse_condition_max_tokens, config.tf_d_model)
            )
            # pos_emb [1, 1, 128]，加到 trajectory query 上。
            self.pos_emb = nn.Parameter(torch.zeros(1, 1, config.tf_d_model))

        self.status_proj = nn.Linear(config.tf_d_model, config.tf_d_model, bias=False)
        self.norm = nn.LayerNorm(config.tf_d_model)
        self.trajectory_recon = nn.Sequential(
            # trajectory latent [B, 128] -> coarse_diff_traj [B, 8*4]。
            nn.Linear(config.tf_d_model, config.tf_d_model, bias=False),
            nn.SiLU(),
            nn.Linear(config.tf_d_model, config.tf_d_model, bias=False),
            nn.SiLU(),
            nn.Linear(config.tf_d_model, HORIZON * ACTION_DIM_DELTA, bias=False),
        )
        self.loss_fn = nn.L1Loss(reduction="mean")

        self.apply(self._init_weights)
        if self._use_condition_decoder:
            nn.init.normal_(self.cond_pos_emb, mean=0.0, std=0.02)
            nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
            self.condition_decoder.reset_adaln_zero()

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.MultiheadAttention):
            for name in [
                "in_proj_weight",
                "q_proj_weight",
                "k_proj_weight",
                "v_proj_weight",
            ]:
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
        # pred_diff_traj [B, 8, 4]，coarse head 输出的 dx_norm/dy_norm/sin/cos。
        pred_diff_traj = predictions["coarse_diff_traj"]
        # targets["trajectory"] [B, 8, 3] -> gt_diff_traj [B, 8, 4]。
        gt_diff_traj = diff_traj(targets["trajectory"].to(pred_diff_traj.dtype))
        # L_coarse = mean(|pred_diff_traj - gt_diff_traj|)。
        return self.loss_fn(pred_diff_traj, gt_diff_traj)

    def forward(self, encoder_outputs):
        # query = trajectory_query [B, 1, 128]，coarse 轨迹的唯一 query token。
        query = encoder_outputs["trajectory_query"]
        if self._use_condition_decoder:
            # query [B, 1, 128] + pos_emb [1, 1, 128] -> [B, 1, 128]。
            query = query + self.pos_emb[:, : query.shape[1], :]
            # status_query [B, 1, 128] -> condition [B, 128]，用于 AdaLN shift/scale/gate。
            condition = encoder_outputs["status_query"].squeeze(1)
            # status 通过 AdaLN 注入 decoder，各层 memory 只保留 BEV/context 条件。
            cond_embeddings = [encoder_outputs["bev_query"]]

            context_query = encoder_outputs.get("context_query", None)
            if context_query is not None:
                # 追加 context_query [B, 30, 128]，提供 30 个上下文对象/场景 token。
                cond_embeddings.append(context_query)

            # cond_embeddings [B, 1024, 128] + [B, 30, 128] -> [B, 1054, 128]。
            cond_embeddings = torch.cat(cond_embeddings, dim=1)
            if cond_embeddings.shape[1] > self.cond_pos_emb.shape[1]:
                raise ValueError(
                    f"Transformer coarse condition length {cond_embeddings.shape[1]} exceeds "
                    f"coarse_condition_max_tokens={self.cond_pos_emb.shape[1]}."
                )

            # cond_embeddings [B, 1054, 128] + cond_pos_emb [1, 1054, 128] -> [B, 1054, 128]。
            cond_embeddings = (
                cond_embeddings + self.cond_pos_emb[:, : cond_embeddings.shape[1], :]
            )
            # AdaLN decoder: status condition controls self-attn/cross-attn/MLP at every layer.
            query = self.condition_decoder(query, cond_embeddings, condition)
        else:
            # 非当前实验分支：trajectory query 先 attend BEV，再 attend context，最后加 status。
            query = self.bev_decoder(query, encoder_outputs["bev_query"])

            context_query = encoder_outputs.get("context_query", None)
            if context_query is not None:
                query = self.context_decoder(query, context_query)

            query = self.norm(query + self.status_proj(encoder_outputs["status_query"]))
        # query.squeeze(1) [B, 128] -> [B, 32] -> coarse_diff_traj [B, 8, 4]。
        coarse_diff_traj = self.trajectory_recon(query.squeeze(1)).view(
            -1, HORIZON, ACTION_DIM_DELTA
        )
        # coarse_trajectory [B, 8, 3]，将 diff 表示累计还原成 x/y/heading。
        coarse_trajectory = cumsum_traj(coarse_diff_traj)

        return {
            # coarse_diff_traj [B, 8, 4]，给 coarse loss 和 MeanFlow 初始点使用。
            "coarse_diff_traj": coarse_diff_traj,
            # coarse_trajectory [B, 8, 3]，便于日志/可视化查看 coarse 轨迹。
            "coarse_trajectory": coarse_trajectory,
        }
