# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchcde 

from utils.globals import logger
from utils.ExpConfigs import ExpConfigs

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x

class CDEFunc(nn.Module):
    def __init__(self, input_channels, hidden_channels):
        super(CDEFunc, self).__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        
        # 定义一个 MLP 作为向量场 f: z -> f(z)
        self.linear1 = nn.Linear(hidden_channels, 128)
        self.linear2 = nn.Linear(128, input_channels * hidden_channels)
        self.activation = nn.PReLU() 

    def forward(self, t, z):
        z = self.linear1(z)
        z = self.activation(z)
        z = self.linear2(z)
        z = z.view(z.size(0), self.hidden_channels, self.input_channels)
        return z

class CDEPatchAggregation(nn.Module):
    def __init__(self, N, P, te_dim, hid_dim, history=1.0):
        super().__init__()
        self.N = N 
        self.P = P 
        self.hid_dim = hid_dim 
        self.history = history 
        
        self.input_dim = 1 + te_dim + 1
        
        self.func = CDEFunc(self.input_dim, hid_dim)
        self.readin = nn.Linear(self.input_dim, hid_dim)

    def forward(self, t_stacked, x_with_te, mask_stacked):
        """
        t_stacked: [B*N, L, 1]
        x_with_te: [B*N, L, 1+te_dim]
        mask_stacked: [B*N, L, 1]
        """
        device = x_with_te.device
        batch_size_n, L, _ = x_with_te.shape
        
        # ==========================================
        # 1. 真实的前向填充 (Forward Fill)
        # ==========================================
        values = x_with_te[:, :, :1]
        te = x_with_te[:, :, 1:]
        
        value_filled = values.clone()
        mask_bool = (mask_stacked > 0.5).squeeze(-1) 
        
        for t in range(1, L):
            missing_idx = ~mask_bool[:, t]
            if missing_idx.any():
                value_filled[missing_idx, t] = value_filled[missing_idx, t-1]
        
        x_filled = torch.cat([value_filled, te, mask_stacked], dim=-1)
        
        # ==========================================
        # 2. 强健的时间轴修正 (Robust Time Rectification)
        # ==========================================
        t_coeffs = t_stacked.squeeze(-1)
        
        if hasattr(torch, 'cummax'):
            t_monotonic = torch.cummax(t_coeffs, dim=1).values
        else:
            t_monotonic = t_coeffs.clone()
            for i in range(1, L):
                t_monotonic[:, i] = torch.max(t_monotonic[:, i], t_monotonic[:, i-1])
        
        jitter = torch.linspace(0, 1e-4, L, device=device).unsqueeze(0)
        t_rectified = t_monotonic + jitter
        
        t_min = t_rectified.min(dim=1, keepdim=True)[0]
        t_max = t_rectified.max(dim=1, keepdim=True)[0]
        t_norm = (t_rectified - t_min) / (t_max - t_min + 1e-6)
        
        # ==========================================
        # 3. 智能 z0 初始化
        # ==========================================
        first_valid_idx = torch.argmax(mask_bool.long(), dim=1)
        
        gather_index = first_valid_idx.view(-1, 1, 1).repeat(1, 1, self.input_dim)
        z0_input = torch.gather(x_filled, 1, gather_index).squeeze(1)
        
        z0 = self.readin(z0_input)
        
        has_any_data = mask_bool.max(dim=1).values > 0
        if not has_any_data.all():
            z0 = z0 * has_any_data.unsqueeze(-1).float()

        # ==========================================
        # 4. 构建插值与积分
        # ==========================================
        coeffs = torchcde.linear_interpolation_coeffs(x_filled)
        X = torchcde.LinearInterpolation(coeffs)

        t_patches = torch.linspace(0, 1.0, self.P, device=device)
        
        h_patches_raw = torchcde.cdeint(X=X, func=self.func, z0=z0, t=t_patches, method='rk4')

        # 调整维度
        batch_n = x_filled.shape[0]
        if h_patches_raw.shape[0] == batch_n:
            h_patches = h_patches_raw.contiguous()
        elif h_patches_raw.shape[1] == batch_n:
            h_patches = h_patches_raw.transpose(0, 1).contiguous()
        else:
            raise RuntimeError("Unexpected cdeint output shape.")
        
        # [修改核心] 添加残差连接 (Residual Connection)
        # 强制模型学习相对于初始状态 z0 的增量，解决梯度消失
        # z0: [B*N, D] -> [B*N, 1, D]
        # h_patches: [B*N, P, D]
        h_patches = h_patches + z0.unsqueeze(1)

        return h_patches

class IMTS_SubModel(nn.Module):
    def __init__(self, configs):
        super(IMTS_SubModel, self).__init__()
        self.configs = configs
        self.hid_dim = configs.d_model

        self.te_dim = configs.apn_te_dim
        self.N = configs.enc_in
        self.P = configs.apn_npatch
        self.n_layer = configs.apn_nlayer
        self.attn_heads = configs.apn_attn_heads

        self.dropout_rate = configs.dropout
        self.batch_size = None

        self.te_scale = nn.Linear(1, 1)
        self.te_periodic = nn.Linear(1, self.te_dim - 1)

        self.patching = CDEPatchAggregation(
            N=self.N,
            P=self.P,
            te_dim=self.te_dim,
            hid_dim=self.hid_dim,
            history=1.0
        )

        self.patch_pos_enc = PositionalEncoding(self.hid_dim, max_len=self.P)
        self.var_queries = nn.Parameter(torch.randn(1, self.N, 1, self.hid_dim))
        self.aggregation_norm = nn.LayerNorm(self.hid_dim)

        self.decoder = nn.Sequential(
            nn.Linear(self.hid_dim + self.te_dim, self.hid_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hid_dim * 2, 1)
        )

    def LearnableTE(self, tt):
        out1 = self.te_scale(tt)
        out2 = torch.sin(self.te_periodic(tt))
        return torch.cat([out1, out2], -1)

    def IMTS_Model_Logic(self, x_with_te, mask_stacked, time_features_stacked):
        B = self.batch_size
        N_vars = self.N
        
        # 1. 调用 CDE Patching (现在包含了残差连接)
        h_patches_stacked = self.patching(time_features_stacked, x_with_te, mask_stacked)
        
        # [修改] 暂时移除位置编码
        # h_patches_stacked_pe = self.patch_pos_enc(h_patches_stacked)
        # 直接使用 output
        h_patches_updated = h_patches_stacked.view(B, N_vars, self.P, self.hid_dim)
        
        # 4. Query-based Aggregation (保持原逻辑不变)
        attn_scores = torch.matmul(self.var_queries, h_patches_updated.transpose(-1, -2)) * (self.hid_dim ** -0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        h_final = torch.matmul(attn_weights, h_patches_updated)
        h_final = h_final.squeeze(-2)
        h_final = self.aggregation_norm(h_final)
        return h_final

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor, x_mask: torch.Tensor,
                y_mark: torch.Tensor) -> torch.Tensor:
        B, L_obs, N_vars_from_X = x.shape
        self.batch_size = B

        time_features = x_mark[:, :, [0]]

        X_stacked = x.permute(0, 2, 1).reshape(B * N_vars_from_X, L_obs, 1)
        mask_stacked = x_mask.permute(0, 2, 1).reshape(B * N_vars_from_X, L_obs, 1)

        time_features_stacked = time_features.repeat(1, 1, N_vars_from_X).permute(0, 2, 1).reshape(B * N_vars_from_X,
                                                                                                   L_obs, 1)

        te_his = self.LearnableTE(time_features_stacked)
        X_with_te = torch.cat([X_stacked, te_his], dim=-1)

        h_final = self.IMTS_Model_Logic(X_with_te, mask_stacked, time_features_stacked)

        # 解码器部分
        time_steps_to_predict = y_mark[:, :, [0]]
        L_pred = time_steps_to_predict.shape[1]
        h_expanded = h_final.unsqueeze(dim=-2).repeat(1, 1, L_pred, 1)
        time_steps_to_predict_exp = time_steps_to_predict.view(B, 1, L_pred, 1).repeat(1, N_vars_from_X, 1, 1)
        te_pred = self.LearnableTE(time_steps_to_predict_exp)
        decoder_input = torch.cat([h_expanded, te_pred], dim=-1)
        outputs_raw = self.decoder(decoder_input)
        outputs = outputs_raw.squeeze(-1).permute(0, 2, 1)
        return outputs

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name

        self.model = IMTS_SubModel(configs)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor, x_mask: torch.Tensor, **kwargs) -> dict:
        y_mark = kwargs['y_mark']

        predictions = self.model(x, x_mark, x_mask, y_mark)

        y = kwargs.get('y')
        y_mask = kwargs.get('y_mask')
        f_dim = -1 if self.configs.features == 'MS' else 0

        return {
            "pred": predictions[:, :, f_dim:],
            "true": y[:, :, f_dim:],
            "mask": y_mask[:, :, f_dim:] if y_mask is not None else None
        }