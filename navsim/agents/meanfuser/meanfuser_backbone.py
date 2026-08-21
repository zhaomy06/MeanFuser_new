import timm
import math
import copy
import torch
from torch import nn
from pathlib import Path
import torch.nn.functional as F


class ResNetBackbone(nn.Module):
    """Multi-scale Fusion Transformer for camera image + learned BEV latent fusion."""

    def __init__(self, config):

        super().__init__()
        self.config = config
        if config.image_architecture.lower() == "resnet34":
            resnet_ckpt_path = config.resnet34_ckpt_path
        elif config.image_architecture.lower() == "resnet18":
            resnet_ckpt_path = config.resnet18_ckpt_path
        elif config.image_architecture.lower() == "resnet50":
            resnet_ckpt_path = config.resnet50_ckpt_path
        else:
            raise ValueError("Unsupported image architecture")
        try:
            if Path(resnet_ckpt_path).is_file():
                self.image_encoder = timm.create_model(
                    config.image_architecture,
                    pretrained=True,
                    features_only=True,
                    pretrained_cfg_overlay=dict(file=resnet_ckpt_path),
                )
            else:
                self.image_encoder = timm.create_model(
                    config.image_architecture, pretrained=True, features_only=True
                )
        except Exception as e:
            print(f"Failed to load image encoder with error: {e}")
            self.image_encoder = timm.create_model(
                config.image_architecture,
                pretrained=True,
                features_only=True,
                pretrained_cfg_overlay=dict(file=resnet_ckpt_path),
            )
        if config.use_ground_plane:
            in_channels = 2 * config.lidar_seq_len
        else:
            in_channels = config.lidar_seq_len

        if config.latent:
            # lidar_latent [1, 1, 256, 256]，当前实验不使用真实 LiDAR，而是学习一个全局 BEV latent map。
            self.lidar_latent = nn.Parameter(
                torch.randn(
                    (
                        1,
                        in_channels,
                        config.lidar_resolution_width,
                        config.lidar_resolution_height,
                    ),
                    requires_grad=True,
                )
            )

        # image stage feature -> [B, C, 8, 32]，固定成 256 个 image tokens 参与 GPT fusion。
        self.avgpool_img = nn.AdaptiveAvgPool2d(
            (self.config.img_vert_anchors, self.config.img_horz_anchors)
        )

        # latent branch 的 ResNet34；当前输入不是点云栅格，而是 learned lidar_latent [B, 1, 256, 256]。
        self.lidar_encoder = timm.create_model(
            config.lidar_architecture,
            pretrained=False,
            in_chans=in_channels,
            features_only=True,
        )
        self.global_pool_lidar = nn.AdaptiveAvgPool2d(output_size=1)
        # latent stage feature -> [B, C, 8, 8]，固定成 64 个 BEV/latent tokens 参与 GPT fusion。
        self.avgpool_lidar = nn.AdaptiveAvgPool2d(
            (self.config.lidar_vert_anchors, self.config.lidar_horz_anchors)
        )
        lidar_time_frames = [1, 1, 1, 1]

        self.global_pool_img = nn.AdaptiveAvgPool2d(output_size=1)
        start_index = 0
        # Some networks have a stem layer
        if len(self.image_encoder.return_layers) > 4:
            start_index += 1

        # 4 个多尺度 GPT fusion block，对应 ResNet34 的 4 个 stage。
        self.transformers = nn.ModuleList(
            [
                GPT(
                    n_embd=self.image_encoder.feature_info.info[start_index + i][
                        "num_chs"
                    ],
                    config=config,
                    # lidar_video=self.lidar_video,
                    lidar_time_frames=lidar_time_frames[i],
                )
                for i in range(4)
            ]
        )
        # latent branch channel -> image branch channel，使两路 token 可以在同一 GPT block 中拼接。
        self.lidar_channel_to_img = nn.ModuleList(
            [
                nn.Conv2d(
                    self.lidar_encoder.feature_info.info[start_index + i]["num_chs"],
                    self.image_encoder.feature_info.info[start_index + i]["num_chs"],
                    kernel_size=1,
                )
                for i in range(4)
            ]
        )
        # GPT 输出的 latent token channel -> latent branch 原 channel，便于 residual 加回 latent feature map。
        self.img_channel_to_lidar = nn.ModuleList(
            [
                nn.Conv2d(
                    self.image_encoder.feature_info.info[start_index + i]["num_chs"],
                    self.lidar_encoder.feature_info.info[start_index + i]["num_chs"],
                    kernel_size=1,
                )
                for i in range(4)
            ]
        )

        self.num_image_features = self.image_encoder.feature_info.info[start_index + 3][
            "num_chs"
        ]
        # Typical encoders down-sample by a factor of 32
        self.perspective_upsample_factor = (
            self.image_encoder.feature_info.info[start_index + 3]["reduction"]
            // self.config.perspective_downsample_factor
        )

        if self.config.transformer_decoder_join:
            self.num_features = self.lidar_encoder.feature_info.info[start_index + 3][
                "num_chs"
            ]
        else:
            if self.config.add_features:
                self.lidar_to_img_features_end = nn.Linear(
                    self.lidar_encoder.feature_info.info[start_index + 3]["num_chs"],
                    self.image_encoder.feature_info.info[start_index + 3]["num_chs"],
                )
                # Number of features the encoder produces.
                self.num_features = self.image_encoder.feature_info.info[
                    start_index + 3
                ]["num_chs"]
            else:
                # Number of features the encoder produces.
                self.num_features = (
                    self.image_encoder.feature_info.info[start_index + 3]["num_chs"]
                    + self.lidar_encoder.feature_info.info[start_index + 3]["num_chs"]
                )

        # FPN fusion
        channel = self.config.bev_features_channels
        self.relu = nn.ReLU(inplace=True)
        # top down
        if self.config.detect_boxes or self.config.use_bev_semantic:
            self.upsample = nn.Upsample(
                scale_factor=self.config.bev_upsample_factor,
                mode="bilinear",
                align_corners=False,
            )
            self.upsample2 = nn.Upsample(
                size=(
                    self.config.lidar_resolution_height
                    // self.config.bev_down_sample_factor,
                    self.config.lidar_resolution_width
                    // self.config.bev_down_sample_factor,
                ),
                mode="bilinear",
                align_corners=False,
            )

            self.up_conv5 = nn.Conv2d(channel, channel, (3, 3), padding=1)
            self.up_conv4 = nn.Conv2d(channel, channel, (3, 3), padding=1)

            # lateral
            # x4 [B, 512, 8, 8] -> p5 [B, 64, 8, 8]，为 BEV semantic/top-down feature 做通道压缩。
            self.c5_conv = nn.Conv2d(
                self.lidar_encoder.feature_info.info[start_index + 3]["num_chs"],
                channel,
                (1, 1),
            )

    def top_down(self, x):

        # x [B, 512, 8, 8] -> p5 [B, 64, 8, 8]。
        p5 = self.relu(self.c5_conv(x))
        # p5 [B, 64, 8, 8] -> upsample [B, 64, 16, 16] -> p4 [B, 64, 16, 16]。
        p4 = self.relu(self.up_conv5(self.upsample(p5)))
        # p4 [B, 64, 16, 16] -> upsample2 [B, 64, 64, 64] -> p3 [B, 64, 64, 64]。
        p3 = self.relu(self.up_conv4(self.upsample2(p4)))

        return p3

    def forward(self, image, lidar=None):
        """
        Image + learned latent feature fusion using transformers.
        当前最佳实验：image [B, 3, 256, 1024]，lidar=None，内部替换为 lidar_latent [B, 1, 256, 256]。
        Args:
            image_list (list): list of input images
            lidar_list (list): list of input LiDAR BEV
        """
        # image_features [B, 3, 256, 1024]；lidar_features 当前为 None。
        image_features, lidar_features = image, lidar

        if self.config.latent:
            batch_size = image_features.shape[0]
            # lidar_latent [1, 1, 256, 256] -> lidar_features [B, 1, 256, 256]，复制到 batch 中。
            lidar_features = self.lidar_latent.repeat(batch_size, 1, 1, 1)

        # Generate an iterator for all the layers in the network that one can loop through.
        image_layers = iter(self.image_encoder.items())
        lidar_layers = iter(self.lidar_encoder.items())
        # import ipdb; ipdb.set_trace()
        # Stem layer.
        # In some architectures the stem is not a return layer, so we need to skip it.
        if len(self.image_encoder.return_layers) > 4:
            # 可选 stem：image_features 继续保持 ResNet 当前 stage 输出形状。
            image_features = self.forward_layer_block(
                image_layers, self.image_encoder.return_layers, image_features
            )
        if len(self.lidar_encoder.return_layers) > 4:
            # 可选 stem：lidar_features 继续保持 latent ResNet 当前 stage 输出形状。
            lidar_features = self.forward_layer_block(
                lidar_layers, self.lidar_encoder.return_layers, lidar_features
            )

        # Loop through the 4 blocks of the network.
        for i in range(4):
            # image branch 典型尺寸依次为 [B,64,64,256] -> [B,128,32,128] -> [B,256,16,64] -> [B,512,8,32]。
            image_features = self.forward_layer_block(
                image_layers, self.image_encoder.return_layers, image_features
            )
            # latent branch 典型尺寸依次为 [B,64,64,64] -> [B,128,32,32] -> [B,256,16,16] -> [B,512,8,8]。
            lidar_features = self.forward_layer_block(
                lidar_layers, self.lidar_encoder.return_layers, lidar_features
            )

            # 两路特征经过 GPT token fusion 后 residual 加回原 feature map，空间尺寸不变。
            image_features, lidar_features = self.fuse_features(
                image_features, lidar_features, i
            )

        if self.config.detect_boxes or self.config.use_bev_semantic:
            # x4 [B, 512, 8, 8]，最终 latent/BEV 分支特征，用于 top_down 生成 BEV semantic feature。
            x4 = lidar_features

        image_feature_grid = None
        if self.config.use_semantic or self.config.use_depth:
            image_feature_grid = image_features

        if self.config.transformer_decoder_join:
            # fused_features [B, 512, 8, 8]，作为下游 encoder 的 coarse BEV feature。
            fused_features = lidar_features
        else:
            image_features = self.global_pool_img(image_features)
            image_features = torch.flatten(image_features, 1)
            lidar_features = self.global_pool_lidar(lidar_features)
            lidar_features = torch.flatten(lidar_features, 1)

            if self.config.add_features:
                lidar_features = self.lidar_to_img_features_end(lidar_features)
                fused_features = image_features + lidar_features
            else:
                fused_features = torch.cat((image_features, lidar_features), dim=1)

        if self.config.detect_boxes or self.config.use_bev_semantic:
            # features [B, 64, 64, 64]，给 semantic map head 和 bev_query 构造使用。
            features = self.top_down(x4)
        else:
            features = None

        # return: bev_feature_upscale [B,64,64,64]，bev_feature [B,512,8,8]，image_feature_grid 当前未使用。
        return features, fused_features, image_features

    def forward_layer_block(self, layers, return_layers, features):
        """
        Run one forward pass to a block of layers from a TIMM neural network and returns the result.
        Advances the whole network by just one block
        :param layers: Iterator starting at the current layer block
        :param return_layers: TIMM dictionary describing at which intermediate layers features are returned.
        :param features: Input features
        :return: Processed features
        """
        for name, module in layers:
            features = module(features)
            if name in return_layers:
                break
        return features

    def fuse_features(self, image_features, lidar_features, layer_idx):
        """
        Perform a TransFuser feature fusion block using a Transformer module.
        :param image_features: Features from the image branch
        :param lidar_features: Features from the LiDAR branch
        :param layer_idx: Transformer layer index.
        :return: image_features and lidar_features with added features from the other branch.
        """
        # image_features [B, C_img, H_img, W_img] -> image_embd_layer [B, C_img, 8, 32]。
        image_embd_layer = self.avgpool_img(image_features)
        # lidar_features [B, C_lidar, H_lidar, W_lidar] -> lidar_embd_layer [B, C_lidar, 8, 8]。
        lidar_embd_layer = self.avgpool_lidar(lidar_features)

        # lidar_embd_layer [B, C_lidar, 8, 8] -> [B, C_img, 8, 8]，对齐 image token 通道。
        lidar_embd_layer = self.lidar_channel_to_img[layer_idx](lidar_embd_layer)

        # GPT fusion: image tokens 256 个 + latent tokens 64 个；输出仍是 [B,C_img,8,32] 和 [B,C_img,8,8]。
        image_features_layer, lidar_features_layer = self.transformers[layer_idx](
            image_embd_layer, lidar_embd_layer
        )
        # lidar_features_layer [B, C_img, 8, 8] -> [B, C_lidar, 8, 8]，恢复 latent branch 通道。
        lidar_features_layer = self.img_channel_to_lidar[layer_idx](
            lidar_features_layer
        )

        # image_features_layer [B, C_img, 8, 32] -> [B, C_img, H_img, W_img]，对齐原 image feature 尺寸。
        image_features_layer = F.interpolate(
            image_features_layer,
            size=(image_features.shape[2], image_features.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        # lidar_features_layer [B, C_lidar, 8, 8] -> [B, C_lidar, H_lidar, W_lidar]，对齐原 latent feature 尺寸。
        lidar_features_layer = F.interpolate(
            lidar_features_layer,
            size=(lidar_features.shape[2], lidar_features.shape[3]),
            mode="bilinear",
            align_corners=False,
        )

        # residual fusion：注入跨分支信息，输出维度与输入 image_features 相同。
        image_features = image_features + image_features_layer
        # residual fusion：输出维度与输入 lidar_features 相同。
        lidar_features = lidar_features + lidar_features_layer

        return image_features, lidar_features


class GPT(nn.Module):
    """The full GPT language backbone, with a context size of block_size."""

    # def __init__(self, n_embd, config, lidar_video, lidar_time_frames):
    def __init__(self, n_embd, config, lidar_time_frames):
        super().__init__()
        self.n_embd = n_embd
        # We currently only support seq len 1
        self.seq_len = 1
        self.config = config
        self.lidar_time_frames = lidar_time_frames

        # positional embedding parameter (learnable), image + lidar
        # pos_emb [1, 320, C]，320 = 8*32 image tokens + 8*8 latent tokens。
        self.pos_emb = nn.Parameter(
            torch.zeros(
                1,
                self.seq_len
                * self.config.img_vert_anchors
                * self.config.img_horz_anchors
                + lidar_time_frames
                * self.config.lidar_vert_anchors
                * self.config.lidar_horz_anchors,
                self.n_embd,
            )
        )

        self.drop = nn.Dropout(config.embd_pdrop)

        # transformer
        self.blocks = nn.Sequential(
            *[
                Block(
                    n_embd,
                    config.n_head,
                    config.block_exp,
                    config.attn_pdrop,
                    config.resid_pdrop,
                )
                for layer in range(config.n_layer)
            ]
        )

        # decoder head
        self.ln_f = nn.LayerNorm(n_embd)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(
                mean=self.config.gpt_linear_layer_init_mean,
                std=self.config.gpt_linear_layer_init_std,
            )
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(self.config.gpt_layer_norm_init_weight)

    def forward(self, image_tensor, lidar_tensor):
        """
        Args:
            image_tensor (tensor): [B, C, 8, 32] after adaptive pooling.
            lidar_tensor (tensor): [B, C, 8, 8] after adaptive pooling and channel projection.
        """

        bz = lidar_tensor.shape[0]
        # lidar_h/lidar_w = 8/8，记录 latent token 网格大小。
        lidar_h, lidar_w = lidar_tensor.shape[2:4]

        # img_h/img_w = 8/32，记录 image token 网格大小。
        img_h, img_w = image_tensor.shape[2:4]

        assert self.seq_len == 1
        # image_tensor [B, C, 8, 32] -> [B, 256, C]，展开成 image tokens。
        image_tensor = (
            image_tensor.permute(0, 2, 3, 1).contiguous().view(bz, -1, self.n_embd)
        )
        # lidar_tensor [B, C, 8, 8] -> [B, 64, C]，展开成 latent tokens。
        lidar_tensor = (
            lidar_tensor.permute(0, 2, 3, 1).contiguous().view(bz, -1, self.n_embd)
        )

        # token_embeddings [B, 256, C] + [B, 64, C] -> [B, 320, C]。
        token_embeddings = torch.cat((image_tensor, lidar_tensor), dim=1)

        # x [B, 320, C]，加入可学习位置编码后做 token self-attention fusion。
        x = self.drop(self.pos_emb + token_embeddings)
        # x [B, 320, C] -> [B, 320, C]，2 层 GPT block 融合 image/latent tokens。
        x = self.blocks(x)  # (B, an * T, C)
        # x [B, 320, C]，LayerNorm 稳定输出。
        x = self.ln_f(x)  # (B, an * T, C)

        # 前 256 个 token -> image_tensor_out [B, C, 8, 32]。
        image_tensor_out = (
            x[
                :,
                : self.seq_len
                * self.config.img_vert_anchors
                * self.config.img_horz_anchors,
                :,
            ]
            .view(bz * self.seq_len, img_h, img_w, -1)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        # 后 64 个 token -> lidar_tensor_out [B, C, 8, 8]。
        lidar_tensor_out = (
            x[
                :,
                self.seq_len
                * self.config.img_vert_anchors
                * self.config.img_horz_anchors :,
                :,
            ]
            .view(bz, lidar_h, lidar_w, -1)
            .permute(0, 3, 1, 2)
            .contiguous()
        )

        return image_tensor_out, lidar_tensor_out


class SelfAttention(nn.Module):
    """
    A vanilla multi-head masked self-attention layer with a projection at the
    end.
    """

    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop):
        super().__init__()
        assert n_embd % n_head == 0
        # key, query, value projections for all heads
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        # regularization
        self.attn_drop = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)
        # output projection
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

    def forward(self, x):
        b, t, c = x.size()

        # calculate query, key, values for all heads in batch and move head
        # forward to be the batch dim
        k = (
            self.key(x).view(b, t, self.n_head, c // self.n_head).transpose(1, 2)
        )  # (b, nh, t, hs)
        q = (
            self.query(x).view(b, t, self.n_head, c // self.n_head).transpose(1, 2)
        )  # (b, nh, t, hs)
        v = (
            self.value(x).view(b, t, self.n_head, c // self.n_head).transpose(1, 2)
        )  # (b, nh, t, hs)

        # self-attend: (b, nh, t, hs) x (b, nh, hs, t) -> (b, nh, t, t)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v  # (b, nh, t, t) x (b, nh, t, hs) -> (b, nh, t, hs)
        y = (
            y.transpose(1, 2).contiguous().view(b, t, c)
        )  # re-assemble all head outputs side by side

        # output projection
        y = self.resid_drop(self.proj(y))
        return y


class Block(nn.Module):
    """an unassuming Transformer block"""

    def __init__(self, n_embd, n_head, block_exp, attn_pdrop, resid_pdrop):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn = SelfAttention(n_embd, n_head, attn_pdrop, resid_pdrop)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, block_exp * n_embd),
            nn.ReLU(True),  # changed from GELU
            nn.Linear(block_exp * n_embd, n_embd),
            nn.Dropout(resid_pdrop),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))

        return x


class MultiheadAttentionWithAttention(nn.Module):
    """
    MultiheadAttention that also return attention weights
    """

    def __init__(self, n_embd, n_head, pdrop):
        super().__init__()
        assert n_embd % n_head == 0
        # key, query, value projections for all heads
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        # regularization
        self.attn_drop = nn.Dropout(pdrop)
        self.resid_drop = nn.Dropout(pdrop)
        # output projection
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

    def forward(self, q_in, k_in, v_in):
        b, t, c = q_in.size()
        _, t_mem, _ = k_in.size()

        # calculate query, key, values for all heads in batch and move head
        # forward to be the batch dim
        q = (
            self.query(q_in).view(b, t, self.n_head, c // self.n_head).transpose(1, 2)
        )  # (b, nh, t, hs)
        k = (
            self.key(k_in).view(b, t_mem, self.n_head, c // self.n_head).transpose(1, 2)
        )  # (b, nh, t, hs)
        v = (
            self.value(v_in)
            .view(b, t_mem, self.n_head, c // self.n_head)
            .transpose(1, 2)
        )  # (b, nh, t, hs)

        # self-attend: (b, nh, t, hs) x (b, nh, hs, t) -> (b, nh, t, t)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v  # (b, nh, t, t) x (b, nh, t, hs) -> (b, nh, t, hs)
        y = (
            y.transpose(1, 2).contiguous().view(b, t, c)
        )  # re-assemble all head outputs side by side

        # output projection
        y = self.resid_drop(self.proj(y))
        attention = torch.mean(att, dim=1)  # Average attention over heads
        return y, attention


class TransformerDecoderLayerWithAttention(nn.Module):
    """A Transformer decoder that returns the attentions."""

    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation=F.relu,
        layer_norm_eps=1e-5,
    ):
        super().__init__()
        self.self_attn = MultiheadAttentionWithAttention(d_model, nhead, dropout)
        self.multihead_attn = MultiheadAttentionWithAttention(d_model, nhead, dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = activation

    def forward(self, tgt, memory):
        x = tgt
        tmp, _ = self.self_attn(x, x, x)
        x = self.norm1(x + self.dropout1(tmp))
        tmp, attention = self.multihead_attn(x, memory, memory)
        x = self.norm2(x + self.dropout2(tmp))
        tmp = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = self.norm3(x + self.dropout3(tmp))

        return x, attention


class TransformerDecoderWithAttention(nn.Module):
    """A Transformer decoder that returns the attentions."""

    def __init__(self, layers, num_layers, norm=None):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layers) for i in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, queries, memory):
        output = queries
        attentions = []
        for mod in self.layers:
            output, attention = mod(output, memory)
            attentions.append(attention)

        if self.norm is not None:
            output = self.norm(output)

        avg_attention = torch.mean(torch.stack(attentions), dim=0)
        return output, avg_attention
