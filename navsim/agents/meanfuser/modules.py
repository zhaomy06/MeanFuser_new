import math
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from timm.models.vision_transformer import Attention, Mlp
from navsim.agents.meanfuser.utils import BoundingBox2DIndex


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # x [B]，输入为连续时间 t 或 t-r。
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        # x[:, None] [B,1] * emb[None,:] [1, dim/2] -> [B, dim/2]。
        emb = x[:, None] * emb[None, :]
        # 输出 [B, dim]，拼接 sin/cos 时间位置编码。
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class SimpleDiffusionTransformer(nn.Module):
    def __init__(self, d_model, nhead, d_ffn, dp_nlayers, input_dim, obs_len):
        super().__init__()

        # 1. use TransformerDecoder
        self.blocks = nn.ModuleList(
            [
                nn.TransformerDecoder(
                    nn.TransformerDecoderLayer(
                        d_model, nhead, d_ffn, dropout=0.0, batch_first=True
                    ),
                    dp_nlayers,
                )
            ]
        )

        # input_emb: diff trajectory flatten [B, 8*4=32] -> trajectory token [B, 128]。
        self.input_emb = nn.Linear(input_dim, d_model)
        self.time_t_emb = SinusoidalPosEmb(d_model)
        self.time_r_emb = SinusoidalPosEmb(d_model)
        token_len = obs_len + 1

        self.ln_f = nn.LayerNorm(d_model)
        # output_emb: trajectory token [B, 128] -> velocity flatten [B, 32]。
        self.output_emb = nn.Linear(d_model, input_dim)

        # cond_pos_emb [1, 1055, 128]，1055 = time token 1 + BEV tokens 1024 + context tokens 30。
        self.cond_pos_emb = nn.Parameter(torch.zeros(1, token_len, d_model))
        # pos_emb [1, 1, 128]，加到单个 trajectory token 上。
        self.pos_emb = nn.Parameter(torch.zeros(1, 1, d_model))
        self.apply(self._init_weights)

    def _init_weights(self, module):
        ignore_types = (
            nn.Dropout,
            SinusoidalPosEmb,
            nn.TransformerEncoderLayer,
            nn.TransformerDecoderLayer,
            nn.TransformerEncoder,
            nn.TransformerDecoder,
            # nn.ModuleList,
            nn.SiLU,
            nn.Mish,
            nn.Sequential,
        )
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.ModuleList):
            for submodule in module:
                self._init_weights(submodule)
        elif isinstance(module, nn.MultiheadAttention):
            weight_names = [
                "in_proj_weight",
                "q_proj_weight",
                "k_proj_weight",
                "v_proj_weight",
            ]
            for name in weight_names:
                weight = getattr(module, name)
                if weight is not None:
                    torch.nn.init.normal_(weight, mean=0.0, std=0.02)

            bias_names = ["in_proj_bias", "bias_k", "bias_v"]
            for name in bias_names:
                bias = getattr(module, name)
                if bias is not None:
                    torch.nn.init.zeros_(bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
        elif isinstance(module, SimpleDiffusionTransformer):
            torch.nn.init.normal_(module.pos_emb, mean=0.0, std=0.02)
        elif isinstance(module, ignore_types):
            # no param
            pass
        else:
            raise RuntimeError("Unaccounted module {}".format(module))

    def forward(
        self,
        sample,
        time_r,
        time_t,
        bev_query=None,
        context_query=None,
        training=True,
    ):
        # sample [B, 8, 4]，当前为 noisy coarse diff 或推理时的 coarse_diff_traj。
        B, HORIZON, DIM = sample.shape
        # sample [B, 8, 4] -> [B, 32]，把整条 diff 轨迹作为一个 trajectory token 输入。
        sample = sample.view(B, -1).float()
        # input_emb [B, 32] -> [B, 128]。
        input_emb = self.input_emb(sample)

        # time_t/time_r [B]，MeanFlow 的当前时间 t 和目标时间 r。
        timesteps_t = time_t
        timesteps_r = time_r

        if not torch.is_tensor(timesteps_t):
            timesteps_t = torch.tensor(
                [timesteps_t], dtype=torch.long, device=sample.device
            )
            timesteps_r = torch.tensor(
                [timesteps_r], dtype=torch.long, device=sample.device
            )
        elif torch.is_tensor(timesteps_t) and len(timesteps_t.shape) == 0:
            timesteps_t = timesteps_t[None].to(sample.device)
            timesteps_r = timesteps_r[None].to(sample.device)
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        # timesteps_t/timesteps_r 均扩展为 [B]。
        timesteps_t = timesteps_t.expand(sample.shape[0])
        timesteps_r = timesteps_r.expand(sample.shape[0])

        # time_t_emb [B, 1, 128]，t 的 sinusoidal embedding。
        time_t_emb = self.time_t_emb(timesteps_t).unsqueeze(1)
        # time_r_emb [B, 1, 128]，代码实际使用 t-r 的 sinusoidal embedding。
        time_r_emb = self.time_r_emb(timesteps_t - timesteps_r).unsqueeze(1)

        # time_emb [B, 1, 128]，作为 condition memory 的第一个 token。
        time_emb = time_t_emb + time_r_emb
        # time_emb = torch.cat([time_t_emb, time_r_emb], dim=1)

        # cond_embeddings 初始为 time token [B, 1, 128]。
        cond_embeddings = time_emb
        if bev_query is not None:
            # [B,1,128] + bev_query [B,1024,128] -> [B,1025,128]。
            cond_embeddings = torch.cat([time_emb, bev_query], dim=1)
        if context_query is not None:
            # [B,1025,128] + context_query [B,30,128] -> [B,1055,128]。
            cond_embeddings = torch.cat([cond_embeddings, context_query], dim=1)

        # position_embeddings [1, 1055, 128]，按实际 condition token 长度截取。
        position_embeddings = self.cond_pos_emb[
            :, : cond_embeddings.shape[1], :
        ]  # each position maps to a (learnable) vector
        # c [B, 1055, 128]，MeanFlow decoder 的 memory。
        c = cond_embeddings + position_embeddings

        # decoder
        # token_embeddings [B, 128] -> [B, 1, 128]，单个待去噪 trajectory token。
        token_embeddings = input_emb.unsqueeze(1)
        # position_embeddings [1, 1, 128]，trajectory token 位置编码。
        position_embeddings = self.pos_emb[
            :, : token_embeddings.shape[1], :
        ]  # each position maps to a (learnable) vector
        # x [B, 1, 128]，TransformerDecoder 的 tgt。
        x = token_embeddings + position_embeddings

        down_latents = []
        for block in self.blocks:
            if isinstance(block, nn.MultiheadAttention):
                x = block(x, c, c)[0]
            elif isinstance(block, nn.TransformerDecoder):
                # x [B,1,128] attends c [B,1055,128] -> [B,1,128]。
                x = block(tgt=x, memory=c)
            else:
                raise ValueError(f"Unknown block type: {type(block)}")
            down_latents.append(x)

        # x [B, 1, 128]，归一化后映射回 32 维速度场。
        x = self.ln_f(x)
        # x [B, 1, 128] -> [B, 1, 32]。
        x = self.output_emb(x)
        # velocity_pred [B, 8, 4]，MeanFlow 预测的 diff-space velocity。
        velocity_pred = x.squeeze(1).view(B, HORIZON, DIM)

        if training:
            # up_features_tensor [num_blocks, B, 128]，当前调用方未使用，仅保留训练中间特征。
            up_features_tensor = torch.stack(
                [f.flatten(1) for f in down_latents], dim=0
            )
            return velocity_pred, up_features_tensor
        else:
            return velocity_pred


class SemanticMapHead(nn.Module):
    def __init__(self, config):
        super().__init__()

        self._config = config
        self._bev_semantic_head = nn.Sequential(
            nn.Conv2d(
                config.bev_features_channels,
                config.bev_features_channels,
                kernel_size=(3, 3),
                stride=1,
                padding=(1, 1),
                bias=True,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                config.bev_features_channels,
                config.num_bev_classes,
                kernel_size=(1, 1),
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.Upsample(
                size=(
                    config.lidar_resolution_height // 2,
                    config.lidar_resolution_width,
                ),
                mode="bilinear",
                align_corners=False,
            ),
        )

    def forward(self, bev_feature, targets):
        # bev_feature [B, 64, 64, 64] -> bev_semantic_map logits [B, 7, 128, 256]。
        bev_semantic_map = self._bev_semantic_head(bev_feature)

        # compute loss
        # targets["bev_semantic_map"] [B, 128, 256]，逐像素语义类别；L_bev = CrossEntropy(logits, target)。
        bev_semantic_loss = F.cross_entropy(
            bev_semantic_map, targets["bev_semantic_map"].long()
        )

        return bev_semantic_loss, bev_semantic_map
