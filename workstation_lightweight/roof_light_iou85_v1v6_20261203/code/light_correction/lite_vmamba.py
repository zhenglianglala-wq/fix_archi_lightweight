"""源码级轻量化 VMamba-T 骨干（Lite-VMamba-T）与官方 ImageNet-1K 权重结构化切片继承。

对原版 VMamba-T (s1l8, 29.48M) 的三刀任务驱动架构改造：
1. 导出 patch_embed_v2 中间 stride 2 (48ch) 预训练特征供双骨干局部偏移分支零成本复用；
2. Stage 1 (stride 4, 序列长 65,536) 将慢速 4 向 SS2D 替换为 7x7 深度大核残差块，消除浅层长序列扫描瓶颈；
3. Stage 2-4 将 4 向扫描改为交替正交 2 向扫描 (偶数层水平 [0,2]、奇数层垂直 [1,3])，复用官方 CUDA selective_scan_fn 高速内核并精确切片继承预训练权重；
4. 后端 MLP 结构化通道重要性剪枝 (mlp_ratio: 4.0 -> 2.0) 与 Stage 3 偶数对深度裁剪 (8 -> 4)，完整热启动继承官方预训练权重。
"""
from __future__ import annotations

import math
import os
import sys
import torch
from torch import nn
from torch.nn import functional as F


class Linear2d(nn.Linear):
    """与官方 VMamba 对齐的 channel-first 1x1 线性层（兼容 2D 预训练权重）。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight[:, :, None, None], self.bias)


class LayerNorm2d(nn.LayerNorm):
    """与官方 VMamba 对齐的 channel-first LayerNorm。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = x.new_empty(shape).bernoulli_(keep)
        return x.div(keep) * rand


class Mlp2d(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, out_features: int | None = None):
        super().__init__()
        out_features = out_features or in_features
        self.fc1 = Linear2d(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = Linear2d(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def _resolve_selective_scan_fn(vendor_dir: str | None = None):
    """优先调用官方 VMamba CUDA selective_scan_fn (oflex)，无 CUDA/依赖时自动回退至向量化 PyTorch 参考实现。"""
    vdir = vendor_dir or os.environ.get('VMAMBA_VENDOR_DIR', '')
    if vdir and vdir not in sys.path:
        sys.path.insert(0, vdir)
    try:
        from csms6s import selective_scan_fn
        return selective_scan_fn, None
    except Exception:
        return None, 'torch'


def _torch_selective_scan_ref(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    delta_bias: torch.Tensor,
) -> torch.Tensor:
    """纯 PyTorch 数值等价 1D 选择性扫描（仅用于无 CUDA 的本机 CPU 单元测试）。"""
    # u, delta: (B, K*D, L); A: (K*D, N); B, C: (B, K, N, L); D, delta_bias: (K*D,)
    dtype_in = u.dtype
    batch, kd, seq_len = u.shape
    k_group = B.shape[1]
    d_inner = kd // k_group
    n_state = A.shape[1]

    u_f = u.float()
    dt = F.softplus(delta.float() + delta_bias.float().view(1, -1, 1))
    a_f = A.float()  # (K*D, N)
    b_f = B.float().unsqueeze(2).expand(batch, k_group, d_inner, n_state, seq_len).reshape(batch, kd, n_state, seq_len)
    c_f = C.float().unsqueeze(2).expand(batch, k_group, d_inner, n_state, seq_len).reshape(batch, kd, n_state, seq_len)

    # dA = exp(dt * A), dB_u = dt * B * u
    dA = torch.exp(dt.unsqueeze(2) * a_f.view(1, kd, n_state, 1))  # (B, KD, N, L)
    dBu = (dt * u_f).unsqueeze(2) * b_f  # (B, KD, N, L)

    state = u_f.new_zeros((batch, kd, n_state))
    ys = []
    for t in range(seq_len):
        state = dA[:, :, :, t] * state + dBu[:, :, :, t]
        y_t = (state * c_f[:, :, :, t]).sum(dim=2)
        ys.append(y_t)
    y = torch.stack(ys, dim=-1) + u_f * D.float().view(1, -1, 1)
    return y.to(dtype_in)


class Alt2WaySS2D(nn.Module):
    """交替正交 2 向选择性扫描 (K=2)：偶数块水平双向 [0, 2]、奇数块垂直双向 [1, 3]。

    完全对齐官方 VMamba-T (v05_noz, d_state=1, ssm_ratio=1.0, channel_first=True) 参数定义，
    支持直接从官方 4 向预训练权重按方向索引精确切片热启动。
    """

    def __init__(
        self,
        d_model: int,
        axis: str = 'h',
        d_state: int = 1,
        ssm_ratio: float = 1.0,
        d_conv: int = 3,
        vendor_dir: str | None = None,
    ):
        super().__init__()
        if axis not in ('h', 'v'):
            raise ValueError('axis 必须为 h 或 v')
        self.axis = axis
        self.k_group = 2
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_inner = int(ssm_ratio * d_model)
        self.dt_rank = int(math.ceil(self.d_model / 16))
        self.vendor_dir = vendor_dir

        self.in_proj = Linear2d(self.d_model, self.d_inner, bias=False)
        self.conv2d = nn.Conv2d(
            self.d_inner,
            self.d_inner,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            groups=self.d_inner,
            bias=False,
        )
        self.act = nn.SiLU()

        self.x_proj_weight = nn.Parameter(
            torch.empty(self.k_group, self.dt_rank + self.d_state * 2, self.d_inner)
        )
        self.dt_projs_weight = nn.Parameter(
            torch.empty(self.k_group, self.d_inner, self.dt_rank)
        )
        self.dt_projs_bias = nn.Parameter(torch.empty(self.k_group, self.d_inner))
        self.A_logs = nn.Parameter(torch.zeros(self.k_group * self.d_inner, self.d_state))
        self.Ds = nn.Parameter(torch.ones(self.k_group * self.d_inner))

        self.out_norm = LayerNorm2d(self.d_inner)
        self.out_proj = Linear2d(self.d_inner, self.d_model, bias=False)
        self._init_params()

        self._scan_fn, self._scan_backend = _resolve_selective_scan_fn(vendor_dir)

    def _init_params(self) -> None:
        nn.init.kaiming_uniform_(self.x_proj_weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.dt_projs_weight, a=math.sqrt(5))
        nn.init.uniform_(self.dt_projs_bias, -0.1, 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x = self.act(self.conv2d(self.in_proj(x)))  # [B, D, H, W]

        if self.axis == 'v':
            x_seq = x.transpose(2, 3).contiguous().flatten(2, 3)  # [B, D, W*H]
        else:
            x_seq = x.flatten(2, 3)  # [B, D, H*W]

        seq_len = x_seq.shape[-1]
        d_in = self.d_inner
        r = self.dt_rank
        n = self.d_state

        xs = torch.stack([x_seq, x_seq.flip(dims=[-1])], dim=1)  # [B, 2, D, L]
        x_dbl = F.conv1d(
            xs.reshape(b, 2 * d_in, seq_len),
            self.x_proj_weight.reshape(2 * (r + 2 * n), d_in, 1),
            groups=2,
        )
        dts, bs, cs = torch.split(x_dbl.view(b, 2, r + 2 * n, seq_len), [r, n, n], dim=2)
        dts = F.conv1d(
            dts.contiguous().view(b, 2 * r, seq_len),
            self.dt_projs_weight.view(2 * d_in, r, 1),
            groups=2,
        )

        u_flat = xs.reshape(b, 2 * d_in, seq_len)
        dt_flat = dts.contiguous().view(b, 2 * d_in, seq_len)
        As = -self.A_logs.float().exp()
        Bs = bs.contiguous().view(b, 2, n, seq_len)
        Cs = cs.contiguous().view(b, 2, n, seq_len)
        Ds = self.Ds.float()
        dt_bias = self.dt_projs_bias.reshape(-1).float()

        if self._scan_fn is not None and x.is_cuda:
            ys = self._scan_fn(
                u_flat, dt_flat, As, Bs, Cs, Ds, dt_bias, True, True, backend=self._scan_backend
            )
        else:
            ys = _torch_selective_scan_ref(u_flat, dt_flat, As, Bs, Cs, Ds, dt_bias)

        ys = ys.view(b, 2, d_in, seq_len)
        merged = ys[:, 0] + ys[:, 1].flip(dims=[-1])  # [B, D, L]
        if self.axis == 'v':
            y = merged.view(b, d_in, w, h).transpose(2, 3).contiguous()
        else:
            y = merged.view(b, d_in, h, w)

        y = self.out_norm(y.to(x.dtype))
        return self.out_proj(y)


class LocalLargeKernelBlock(nn.Module):
    """Stage 1 替代 65,536 序列扫描的 7x7 深度大核混合残差块（完整继承原 Stage 1 norm/norm2/mlp）。"""

    def __init__(self, hidden_dim: int, mlp_ratio: float = 2.0, drop_path: float = 0.0):
        super().__init__()
        self.norm = LayerNorm2d(hidden_dim)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=7, padding=3, groups=hidden_dim, bias=True)
        self.pw_gate = Linear2d(hidden_dim, hidden_dim, bias=True)
        self.act = nn.SiLU()
        self.out_proj = Linear2d(hidden_dim, hidden_dim, bias=True)
        self.drop_path = DropPath(drop_path)

        self.norm2 = LayerNorm2d(hidden_dim)
        self.mlp = Mlp2d(hidden_dim, int(hidden_dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.out_proj(self.act(self.dwconv(h)) * torch.sigmoid(self.pw_gate(h)))
        x = x + self.drop_path(h)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class LiteVSSBlock(nn.Module):
    """Stage 2-4 轻量化视觉状态空间块：交替 2 向 SS2D + 瘦身 MLP。"""

    def __init__(
        self,
        hidden_dim: int,
        axis: str,
        mlp_ratio: float = 2.0,
        drop_path: float = 0.0,
        vendor_dir: str | None = None,
    ):
        super().__init__()
        self.norm = LayerNorm2d(hidden_dim)
        self.op = Alt2WaySS2D(d_model=hidden_dim, axis=axis, d_state=1, ssm_ratio=1.0, d_conv=3, vendor_dir=vendor_dir)
        self.drop_path = DropPath(drop_path)
        self.norm2 = LayerNorm2d(hidden_dim)
        self.mlp = Mlp2d(hidden_dim, int(hidden_dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.op(self.norm(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class LiteVMambaTEncoder(nn.Module):
    """源码级轻量化 VMamba-T（Lite-VMamba-T），输出标准 6 元组 [raw, s2(48), s4(96), s8(192), s16(384), s32(768)]。"""

    out_channels = [3, 48, 96, 192, 384, 768]

    def __init__(
        self,
        depths: tuple[int, int, int, int] = (2, 2, 4, 2),
        mlp_ratio: float = 2.0,
        drop_path_rate: float = 0.15,
        vendor_dir: str | None = None,
        pretrained_file: str | None = None,
    ):
        super().__init__()
        self.dims = (96, 192, 384, 768)
        self.depths = tuple(int(d) for d in depths)
        self.mlp_ratio = float(mlp_ratio)
        self.vendor_dir = vendor_dir

        # 拆开官方 patch_embed_v2 的两段，零额外开销导出预训练 stride 2 (48ch) 特征
        self.stem_s2 = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1),
            LayerNorm2d(48),
            nn.GELU(),
        )
        self.stem_s4 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            LayerNorm2d(96),
        )

        dpr = [x.item() for x in torch.linspace(0.0, drop_path_rate, sum(self.depths))]
        cur = 0
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.outnorms = nn.ModuleList([LayerNorm2d(d) for d in self.dims])

        for s_idx, (dim, depth) in enumerate(zip(self.dims, self.depths)):
            blocks = nn.ModuleList()
            for b_idx in range(depth):
                if s_idx == 0:
                    blocks.append(LocalLargeKernelBlock(dim, mlp_ratio=self.mlp_ratio, drop_path=dpr[cur + b_idx]))
                else:
                    axis = 'h' if (b_idx % 2 == 0) else 'v'
                    blocks.append(
                        LiteVSSBlock(
                            dim,
                            axis=axis,
                            mlp_ratio=self.mlp_ratio,
                            drop_path=dpr[cur + b_idx],
                            vendor_dir=vendor_dir,
                        )
                    )
            cur += depth
            self.stages.append(blocks)
            if s_idx < 3:
                self.downsamples.append(
                    nn.Sequential(
                        nn.Conv2d(dim, self.dims[s_idx + 1], kernel_size=3, stride=2, padding=1),
                        LayerNorm2d(self.dims[s_idx + 1]),
                    )
                )
            else:
                self.downsamples.append(nn.Identity())

        self.load_report: dict[str, int] = {}
        if pretrained_file:
            self.load_report = load_official_vmamba_into_lite(self, pretrained_file)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        s2 = self.stem_s2(x)   # [B, 48, H/2, W/2]
        feat = self.stem_s4(s2)  # [B, 96, H/4, W/4]
        outs = [x, s2]
        for s_idx, (blocks, ds, outnorm) in enumerate(zip(self.stages, self.downsamples, self.outnorms)):
            for blk in blocks:
                feat = blk(feat)
            outs.append(outnorm(feat))
            if s_idx < 3:
                feat = ds(feat)
        return outs


def _select_top_mlp_channels(w1: torch.Tensor, w2: torch.Tensor, target_hidden: int) -> torch.Tensor:
    """按通道联合 L2 范数 ||W1[i,:]||_2 * ||W2[:,i]||_2 选择 Top-K 最重要隐藏神经元。"""
    w1_2d = w1.reshape(w1.shape[0], -1).float()
    w2_2d = w2.reshape(w2.shape[0], -1).float()
    score = w1_2d.norm(dim=1) * w2_2d.norm(dim=0)
    idx = torch.topk(score, k=target_hidden, largest=True, sorted=True).indices
    idx, _ = torch.sort(idx)
    return idx


def _load_seq_conv_and_ln(module_seq: nn.Sequential, sd: dict[str, torch.Tensor], prefix: str) -> int:
    """按模块类型顺序加载 Sequential 中的 Conv2d 与 LayerNorm2d，不受官方 Identity 占位索引变化影响。"""
    convs = [m for m in module_seq.modules() if isinstance(m, nn.Conv2d)]
    lns = [m for m in module_seq.modules() if isinstance(m, LayerNorm2d)]

    sd_convs = sorted(
        [(k, v) for k, v in sd.items() if k.startswith(prefix) and k.endswith('.weight') and v.ndim == 4],
        key=lambda kv: int(kv[0].split('.')[len(prefix.rstrip('.').split('.'))]),
    )
    sd_lns = sorted(
        [(k, v) for k, v in sd.items() if k.startswith(prefix) and k.endswith('.weight') and v.ndim == 1],
        key=lambda kv: int(kv[0].split('.')[len(prefix.rstrip('.').split('.'))]),
    )
    loaded = 0
    for mod, (wk, wv) in zip(convs, sd_convs):
        mod.weight.data.copy_(wv.view_as(mod.weight))
        loaded += 1
        bk = wk[:-7] + '.bias'
        if mod.bias is not None and bk in sd:
            mod.bias.data.copy_(sd[bk].view_as(mod.bias))
            loaded += 1
    for mod, (wk, wv) in zip(lns, sd_lns):
        mod.weight.data.copy_(wv.view_as(mod.weight))
        loaded += 1
        bk = wk[:-7] + '.bias'
        if mod.bias is not None and bk in sd:
            mod.bias.data.copy_(sd[bk].view_as(mod.bias))
            loaded += 1
    return loaded


def load_official_vmamba_into_lite(model: LiteVMambaTEncoder, pretrained_file: str) -> dict[str, int]:
    """将官方 VMamba-T (vssm1_tiny_0230s) 权重精确切片热启动加载进 LiteVMambaTEncoder。"""
    ckpt = torch.load(pretrained_file, map_location='cpu', weights_only=False)
    sd = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt

    loaded_tensors = 0
    # 1. patch_embed_v2 -> stem_s2 + stem_s4
    pe_convs = sorted(
        [(k, v) for k, v in sd.items() if k.startswith('patch_embed.') and k.endswith('.weight') and v.ndim == 4],
        key=lambda kv: int(kv[0].split('.')[1]),
    )
    pe_lns = sorted(
        [(k, v) for k, v in sd.items() if k.startswith('patch_embed.') and k.endswith('.weight') and v.ndim == 1],
        key=lambda kv: int(kv[0].split('.')[1]),
    )
    if len(pe_convs) == 2 and len(pe_lns) == 2:
        for dst_conv, (wk, wv) in zip((model.stem_s2[0], model.stem_s4[0]), pe_convs):
            dst_conv.weight.data.copy_(wv)
            loaded_tensors += 1
            bk = wk[:-7] + '.bias'
            if bk in sd:
                dst_conv.bias.data.copy_(sd[bk])
                loaded_tensors += 1
        for dst_ln, (wk, wv) in zip((model.stem_s2[1], model.stem_s4[1]), pe_lns):
            dst_ln.weight.data.copy_(wv)
            loaded_tensors += 1
            bk = wk[:-7] + '.bias'
            if bk in sd:
                dst_ln.bias.data.copy_(sd[bk])
                loaded_tensors += 1

    # 2. 各阶段块与下采样
    orig_depths = (2, 2, 8, 2)
    for s_idx, (blocks, ds, orig_d) in enumerate(zip(model.stages, model.downsamples, orig_depths)):
        tgt_d = len(blocks)
        if tgt_d == orig_d:
            src_indices = list(range(orig_d))
        else:
            # 均匀抽取并尽量保证原偶/奇块配对
            step = orig_d / tgt_d
            src_indices = [min(orig_d - 1, int(round(i * step))) for i in range(tgt_d)]
            # 对 8->4 明确取 [0, 2, 4, 6]
            if orig_d == 8 and tgt_d == 4:
                src_indices = [0, 2, 4, 6]

        for b_idx, (blk, src_b) in enumerate(zip(blocks, src_indices)):
            bp = f'layers.{s_idx}.blocks.{src_b}.'
            # norm / norm2
            for nname in ('norm', 'norm2'):
                if bp + f'{nname}.weight' in sd:
                    getattr(blk, nname).weight.data.copy_(sd[bp + f'{nname}.weight'])
                    getattr(blk, nname).bias.data.copy_(sd[bp + f'{nname}.bias'])
                    loaded_tensors += 2

            # MLP 重要性通道切片继承
            fc1_w_key = bp + 'mlp.fc1.weight'
            fc2_w_key = bp + 'mlp.fc2.weight'
            if fc1_w_key in sd and fc2_w_key in sd:
                w1 = sd[fc1_w_key]
                w2 = sd[fc2_w_key]
                w1_2d = w1.reshape(w1.shape[0], -1)
                w2_2d = w2.reshape(w2.shape[0], -1)
                tgt_h = blk.mlp.fc1.out_features
                if w1_2d.shape[0] == tgt_h:
                    keep_idx = torch.arange(tgt_h)
                else:
                    keep_idx = _select_top_mlp_channels(w1_2d, w2_2d, tgt_h)
                blk.mlp.fc1.weight.data.copy_(w1_2d[keep_idx])
                blk.mlp.fc1.bias.data.copy_(sd[bp + 'mlp.fc1.bias'][keep_idx])
                blk.mlp.fc2.weight.data.copy_(w2_2d[:, keep_idx])
                blk.mlp.fc2.bias.data.copy_(sd[bp + 'mlp.fc2.bias'])
                loaded_tensors += 4

            # Stage 2-4: Alt2WaySS2D 精确方向切片继承
            if isinstance(blk, LiteVSSBlock):
                op = blk.op
                op_p = bp + 'op.'
                if op_p + 'in_proj.weight' in sd:
                    op.in_proj.weight.data.copy_(sd[op_p + 'in_proj.weight'].view_as(op.in_proj.weight))
                    loaded_tensors += 1
                if op_p + 'conv2d.weight' in sd:
                    op.conv2d.weight.data.copy_(sd[op_p + 'conv2d.weight'])
                    loaded_tensors += 1
                if op_p + 'out_norm.weight' in sd:
                    op.out_norm.weight.data.copy_(sd[op_p + 'out_norm.weight'])
                    op.out_norm.bias.data.copy_(sd[op_p + 'out_norm.bias'])
                    loaded_tensors += 2
                if op_p + 'out_proj.weight' in sd:
                    op.out_proj.weight.data.copy_(sd[op_p + 'out_proj.weight'].view_as(op.out_proj.weight))
                    loaded_tensors += 1

                # 官方 4 向索引: 0=水平正, 1=垂直正, 2=水平反, 3=垂直反
                dir_idx = [0, 2] if op.axis == 'h' else [1, 3]
                if op_p + 'x_proj_weight' in sd:
                    op.x_proj_weight.data.copy_(sd[op_p + 'x_proj_weight'][dir_idx])
                    loaded_tensors += 1
                if op_p + 'dt_projs_weight' in sd:
                    op.dt_projs_weight.data.copy_(sd[op_p + 'dt_projs_weight'][dir_idx])
                    loaded_tensors += 1
                if op_p + 'dt_projs_bias' in sd:
                    op.dt_projs_bias.data.copy_(sd[op_p + 'dt_projs_bias'][dir_idx])
                    loaded_tensors += 1
                if op_p + 'A_logs' in sd:
                    a_full = sd[op_p + 'A_logs'].view(4, op.d_inner, op.d_state)
                    op.A_logs.data.copy_(a_full[dir_idx].reshape(2 * op.d_inner, op.d_state))
                    loaded_tensors += 1
                if op_p + 'Ds' in sd:
                    d_full = sd[op_p + 'Ds'].view(4, op.d_inner)
                    op.Ds.data.copy_(d_full[dir_idx].reshape(2 * op.d_inner))
                    loaded_tensors += 1

        if s_idx < 3 and isinstance(ds, nn.Sequential):
            loaded_tensors += _load_seq_conv_and_ln(ds, sd, f'layers.{s_idx}.downsample.')

    # 3. 如果官方权重含 outnorm，顺带加载
    for s_idx, on in enumerate(model.outnorms):
        wk = f'outnorm{s_idx}.weight'
        bk = f'outnorm{s_idx}.bias'
        if wk in sd and bk in sd:
            on.weight.data.copy_(sd[wk])
            on.bias.data.copy_(sd[bk])
            loaded_tensors += 2

    return {
        'loaded_tensors': loaded_tensors,
        'total_lite_params': sum(p.numel() for p in model.parameters()),
    }


class FullVMambaTEncoder(nn.Module):
    """原版完整 VMamba-T (s1l8, 29.48M)，专供 V1 纯非主干轻量化单因素对照。"""

    out_channels = [3, 0, 96, 192, 384, 768]

    def __init__(self, vendor_dir: str | None = None, pretrained_file: str | None = None):
        super().__init__()
        vdir = vendor_dir or os.environ.get('VMAMBA_VENDOR_DIR', '')
        if vdir and vdir not in sys.path:
            sys.path.insert(0, vdir)
        from vmamba import Backbone_VSSM
        self.net = Backbone_VSSM(
            out_indices=(0, 1, 2, 3),
            dims=96,
            depths=(2, 2, 8, 2),
            ssm_d_state=1,
            ssm_dt_rank='auto',
            ssm_ratio=1.0,
            ssm_conv=3,
            ssm_conv_bias=False,
            forward_type='v05_noz',
            mlp_ratio=4.0,
            downsample_version='v3',
            patchembed_version='v2',
            drop_path_rate=0.2,
            norm_layer='ln2d',
            pretrained=None,
        )
        if pretrained_file:
            ckpt = torch.load(pretrained_file, map_location='cpu', weights_only=False)
            sd = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
            inc = self.net.load_state_dict(sd, strict=False)
            if any(not k.startswith('outnorm') for k in inc.missing_keys):
                raise RuntimeError(f'VMamba-T 权重加载异常缺失: {inc.missing_keys[:5]}')

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        b, _, h, w = x.shape
        empty_s2 = x.new_empty((b, 0, h // 2, w // 2))
        f1, f2, f3, f4 = self.net(x)
        return [x, empty_s2, f1, f2, f3, f4]
