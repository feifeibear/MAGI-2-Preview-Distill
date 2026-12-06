"""Differentiable adapters, LoRA, and autograd wrappers for MAGI-2-preview distillation."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ---------------------------------------------------------------------------
# 1. Differentiable Ulysses & EP All-to-All primitives
# ---------------------------------------------------------------------------

class _AllToAllSingle(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, output_splits: list[int], input_splits: list[int], group):
        ctx.output_splits = output_splits
        ctx.input_splits = input_splits
        ctx.group = group
        out = torch.empty(
            [sum(output_splits), *x.shape[1:]],
            device=x.device,
            dtype=x.dtype,
        )
        dist.all_to_all_single(
            out, x.contiguous(),
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=group,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_in = torch.empty(
            [sum(ctx.input_splits), *grad_out.shape[1:]],
            device=grad_out.device,
            dtype=grad_out.dtype,
        )
        dist.all_to_all_single(
            grad_in, grad_out.contiguous(),
            output_split_sizes=ctx.input_splits,
            input_split_sizes=ctx.output_splits,
            group=ctx.group,
        )
        return grad_in, None, None, None


def diff_scatter_head_gather_seq(
    tensor: torch.Tensor, split_sizes: list[int], group
) -> torch.Tensor:
    """(S_local, CP*H_local, D) -> (S_global, H_local, D), differentiable."""
    if group is None or dist.get_world_size(group) == 1:
        return tensor
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    s_local, hn, hd = tensor.shape
    h_local = hn // world
    # (S_local, CP, H_local, D) -> (CP, S_local, H_local, D) -> (CP*S_local, H_local, D)
    x = tensor.view(s_local, world, h_local, hd).permute(1, 0, 2, 3).contiguous()
    x = x.view(world * s_local, h_local, hd)
    in_splits = [s_local] * world
    out_splits = list(split_sizes)
    return _AllToAllSingle.apply(x, out_splits, in_splits, group)


def diff_scatter_seq_gather_head(
    tensor: torch.Tensor, split_sizes: list[int], group
) -> torch.Tensor:
    """(S_global, H_local, D) -> (S_local, CP*H_local, D), differentiable."""
    if group is None or dist.get_world_size(group) == 1:
        return tensor
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    s_local = split_sizes[rank]
    in_splits = list(split_sizes)
    out_splits = [s_local] * world
    out = _AllToAllSingle.apply(tensor.contiguous(), out_splits, in_splits, group)
    # (CP*S_local, H_local, D) -> (CP, S_local, H_local, D) -> (S_local, CP*H_local, D)
    return out.view(world, s_local, tensor.shape[1], tensor.shape[2]).permute(1, 0, 2, 3).reshape(s_local, -1, tensor.shape[2]).contiguous()


def diff_ep_dispatch(x_heads: torch.Tensor, ep_group) -> torch.Tensor:
    """(S_local, EP*H_local, D) -> (S_global, H_local, D) for equal-or-unequal local seq."""
    if ep_group is None or dist.get_world_size(ep_group) == 1:
        return x_heads
    world = dist.get_world_size(ep_group)
    s_local, hn, hd = x_heads.shape
    # Gather split sizes across EP group
    s_tensor = torch.tensor([s_local], device=x_heads.device, dtype=torch.int64)
    all_s = [torch.empty_like(s_tensor) for _ in range(world)]
    dist.all_gather(all_s, s_tensor, group=ep_group)
    split_sizes = [int(t.item()) for t in all_s]
    return diff_scatter_head_gather_seq(x_heads, split_sizes, ep_group), split_sizes


def diff_ep_undispatch(out_heads: torch.Tensor, split_sizes: list[int], ep_group) -> torch.Tensor:
    if ep_group is None or dist.get_world_size(ep_group) == 1:
        return out_heads
    return diff_scatter_seq_gather_head(out_heads, split_sizes, ep_group)


# ---------------------------------------------------------------------------
# 2. Differentiable Flash SDPA with native two-round sink correction
# ---------------------------------------------------------------------------

def sdpa_varlen_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    attn_sinks: Optional[torch.Tensor],
) -> torch.Tensor:
    """q, k, v: (S_global, H_local, D) BF16; attn_sinks: (num_sinks, H_local) FP32 or None."""
    if cu_seqlens_q is None:
        segments = [(0, q.shape[0], 0, k.shape[0])]
    else:
        cq = cu_seqlens_q.tolist()
        ck = cu_seqlens_k.tolist()
        segments = [(cq[i], cq[i + 1], ck[i], ck[i + 1]) for i in range(len(cq) - 1)]

    # Prepare sink_lse: (1, H_local, 1) FP32
    sink_lse = None
    if attn_sinks is not None and attn_sinks.numel() > 0:
        # attn_sinks: (num_sinks, H_local) -> logsumexp over dim 0 -> (1, H_local, 1)
        sink_lse = torch.logsumexp(attn_sinks.float(), dim=0).view(1, -1, 1)

    outs = []
    for qa, qb, ka, kb in segments:
        if qb <= qa:
            continue
        # (1, H, S, D)
        qs = q[qa:qb].transpose(0, 1).unsqueeze(0).contiguous()
        ks = k[ka:kb].transpose(0, 1).unsqueeze(0).contiguous()
        vs = v[ka:kb].transpose(0, 1).unsqueeze(0).contiguous()
        out_seg, lse_seg, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            qs, ks, vs, dropout_p=0.0, is_causal=False
        )
        # out_seg: (1, H, S, D) BF16; lse_seg: (1, H, S) FP32
        if sink_lse is not None:
            total_lse = torch.logaddexp(lse_seg.float(), sink_lse)
            corr = torch.exp(lse_seg.float() - total_lse).unsqueeze(-1)
            # Two-round native contract: out_seg is already BF16, multiply in FP32 then cast BF16
            out_seg = (out_seg.float() * corr).to(torch.bfloat16)
        outs.append(out_seg.squeeze(0).transpose(0, 1))
    return torch.cat(outs, dim=0).contiguous()


# ---------------------------------------------------------------------------
# 3. Differentiable Frozen Multi-Head MoE (fast Triton fwd + grouped_mm dL/dx bwd)
# ---------------------------------------------------------------------------

def _swiglu7_fwd_and_bwd(gate: torch.Tensor, up: torch.Tensor, d_hidden: torch.Tensor):
    """Exact SwiGLU7 forward recompute & backward in FP32."""
    gate_f = gate.float()
    up_f = up.float()
    dh_f = d_hidden.float()

    gate_c = gate_f.clamp(max=7.0)
    up_c = up_f.clamp(min=-7.0, max=7.0)
    sig = torch.sigmoid(1.702 * gate_c)
    swish = gate_c * sig

    d_swish = sig * (1.0 + 1.702 * gate_c * (1.0 - sig))
    d_gate = dh_f * (up_c + 1.0) * d_swish * (gate_f <= 7.0).float()
    d_up = dh_f * swish * ((up_f >= -7.0) & (up_f <= 7.0)).float()
    return d_gate.to(gate.dtype), d_up.to(up.dtype)


class FrozenMHMoEFunction(torch.autograd.Function):
    """Fast Triton forward + exact grouped_mm dL/dx backward for frozen routed experts."""

    @staticmethod
    def forward(
        ctx,
        x_heads: torch.Tensor,
        gather_ids: torch.Tensor,
        probs: torch.Tensor,
        expert_offsets: torch.Tensor,
        W_gate: torch.Tensor,
        W_up: torch.Tensor,
        W_down: torch.Tensor,
        num_heads: int,
        num_experts_per_head: int,
    ) -> torch.Tensor:
        from inference.flash_mh_moe import flash_mh_moe_fwd

        y = flash_mh_moe_fwd(
            x=x_heads,
            gather_ids=gather_ids,
            probs=probs,
            expert_offsets=expert_offsets,
            W_gate=W_gate,
            W_up=W_up,
            W_down=W_down,
        )
        ctx.save_for_backward(x_heads, gather_ids, probs, expert_offsets)
        ctx.W_gate = W_gate
        ctx.W_up = W_up
        ctx.W_down = W_down
        ctx.num_heads = num_heads
        ctx.num_experts_per_head = num_experts_per_head
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_heads, gather_ids, probs, expert_offsets = ctx.saved_tensors
        W_gate, W_up, W_down = ctx.W_gate, ctx.W_up, ctx.W_down
        S, H, D = x_heads.shape
        total_experts = W_gate.shape[0]
        offs = expert_offsets[1:].to(torch.int32).contiguous()  # [E] cumulative end offsets

        # Build per-token head_id from expert_offsets
        expert_seqlens = expert_offsets[1:] - expert_offsets[:-1]
        head_id_values = (
            torch.arange(total_experts, device=x_heads.device, dtype=torch.int64)
            // ctx.num_experts_per_head
        )
        head_ids = torch.repeat_interleave(head_id_values, expert_seqlens)
        flat_idx = gather_ids.long() * H + head_ids  # [T]

        # Gather x_sorted and grad_y_sorted: [T, D]
        x_flat = x_heads.reshape(S * H, D)
        gy_flat = grad_y.reshape(S * H, D)
        x_sorted = x_flat.index_select(0, flat_idx).contiguous()
        gy_sorted = (gy_flat.index_select(0, flat_idx).float() * probs.unsqueeze(-1)).to(x_heads.dtype).contiguous()

        # Chunk over experts (e.g. 64 experts at a time) so peak temp VRAM is <0.4 GiB!
        dx_flat = torch.zeros((S * H, D), device=x_heads.device, dtype=torch.float32)
        chunk_e = 64
        for e0 in range(0, total_experts, chunk_e):
            e1 = min(e0 + chunk_e, total_experts)
            t0 = int(expert_offsets[e0].item())
            t1 = int(expert_offsets[e1].item())
            if t1 <= t0:
                continue
            c_offs = (expert_offsets[e0 + 1 : e1 + 1] - t0).to(torch.int32).contiguous()
            c_x = x_sorted[t0:t1]
            c_gy = gy_sorted[t0:t1]
            gate = torch._grouped_mm(c_x, W_gate[e0:e1], offs=c_offs)
            up = torch._grouped_mm(c_x, W_up[e0:e1], offs=c_offs)
            d_hidden = torch._grouped_mm(c_gy, W_down[e0:e1].transpose(1, 2), offs=c_offs)
            d_gate, d_up = _swiglu7_fwd_and_bwd(gate, up, d_hidden)
            del gate, up, d_hidden
            c_dx = torch._grouped_mm(d_gate, W_gate[e0:e1].transpose(1, 2), offs=c_offs)
            c_dx = c_dx + torch._grouped_mm(d_up, W_up[e0:e1].transpose(1, 2), offs=c_offs)
            del d_gate, d_up
            dx_flat.index_add_(0, flat_idx[t0:t1], c_dx.float())
            del c_dx
        dx_heads = dx_flat.view(S, H, D).to(x_heads.dtype)

        return dx_heads, None, None, None, None, None, None, None, None


# ---------------------------------------------------------------------------
# 4. LoRA Adapter for CustomGroupedLinear / nn.Linear
# ---------------------------------------------------------------------------

class LoRAWrapper(nn.Module):
    """Wraps a frozen CustomGroupedLinear or nn.Linear with a low-rank trainable adapter."""

    def __init__(self, base_layer: nn.Module, rank: int = 32, alpha: float = 32.0):
        super().__init__()
        self.base = base_layer
        in_features = base_layer.in_features
        out_features = base_layer.out_features
        self.rank = rank
        self.scaling = alpha / rank
        device = next(base_layer.parameters()).device
        self.lora_A = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, input: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        base_out = self.base(input, *args, **kwargs)
        # Low-rank residual applied across all tokens (fast, modality-agnostic)
        delta = F.linear(F.linear(input.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return base_out + (delta * self.scaling).to(base_out.dtype)


def attach_lora_and_enable_grad(
    model: nn.Module,
    lora_rank: int = 32,
    lora_alpha: float = 32.0,
    enable_grad_checkpoint: bool = True,
) -> list[nn.Parameter]:
    """Freeze base MAGI-2 Preview model, patch attention & MoE for autograd, attach LoRA."""
    from inference.infra.distributed import psm
    from inference.model import magi2_preview as mp

    # 1. Freeze all base parameters
    for p in model.parameters():
        p.requires_grad_(False)

    # 2. Patch flash_attn_with_sink in magi2_preview to our differentiable SDPA-with-sink
    def _diff_flash_attn_with_sink(
        q, k, v, varlen_handler, cp_split_sizes, attn_softcap, attn_sinks
    ):
        q_ = q.squeeze(0).bfloat16()
        k_ = k.squeeze(0).bfloat16()
        v_ = v.squeeze(0).bfloat16()
        if attn_sinks is not None and attn_sinks.numel() == 0:
            attn_sinks = None
        sinks_local = mp._attention_sinks_for_cp(attn_sinks)
        cp_group = psm.get_parallel_group("cp")
        splits = cp_split_sizes.tolist() if isinstance(cp_split_sizes, torch.Tensor) else list(cp_split_sizes)
        if cp_group is not None and dist.get_world_size(cp_group) > 1:
            q_ = diff_scatter_head_gather_seq(q_, splits, cp_group)
            k_ = diff_scatter_head_gather_seq(k_, splits, cp_group)
            v_ = diff_scatter_head_gather_seq(v_, splits, cp_group)
        cu_q = varlen_handler.cu_seqlens_q if varlen_handler is not None else None
        cu_k = varlen_handler.cu_seqlens_k if varlen_handler is not None else None
        out = sdpa_varlen_with_sink(q_, k_, v_, cu_q, cu_k, sinks_local)
        if cp_group is not None and dist.get_world_size(cp_group) > 1:
            out = diff_scatter_seq_gather_head(out, splits, cp_group)
        return out

    mp.flash_attn_with_sink = _diff_flash_attn_with_sink

    # 3. Patch CoreMultiHeadMoE.forward to differentiable EP + FrozenMHMoEFunction
    def _diff_moe_forward(self, x: torch.Tensor) -> torch.Tensor:
        x_heads = x.view(-1, self.num_heads, self.d_head)
        if self.ep_pad_heads > 0:
            x_heads = torch.cat(
                [x_heads, self._ep_pad_zeros.expand(x_heads.shape[0], -1, -1)], dim=1
            )
        ep_group = psm.get_parallel_group("ep") if self.ep_size > 1 else None
        if ep_group is not None and dist.get_world_size(ep_group) > 1:
            x_heads, ep_splits = diff_ep_dispatch(x_heads, ep_group)
        else:
            ep_splits = None

        if self.has_real_moe_heads:
            with torch.no_grad():
                topk_probs, topk_indices = self._route(x_heads)
                gather_ids, probs, expert_offsets = mp._mh_moe_global_sort(
                    topk_probs=topk_probs,
                    topk_indices=topk_indices,
                    num_experts=self.num_experts,
                )
            out = FrozenMHMoEFunction.apply(
                x_heads,
                gather_ids,
                probs,
                expert_offsets,
                self.W_gate,
                self.W_up,
                self.W_down,
                x_heads.size(1),
                self.num_experts,
            )
        else:
            out = torch.zeros_like(x_heads)

        if ep_group is not None and dist.get_world_size(ep_group) > 1:
            out = diff_ep_undispatch(out, ep_splits, ep_group)
        if self.ep_pad_heads > 0:
            out = out[:, : self.num_heads, :]
        return out.reshape(-1, self.num_heads * self.d_head)

    mp.CoreMultiHeadMoE.forward = _diff_moe_forward

    # 4. Attach LoRA adapters to Attention & MLP / MoE linear layers
    trainable_params: list[nn.Parameter] = []
    for layer in model.block.layers:
        # Attention
        for attr in ("linear_qkv", "linear_proj"):
            wrapped = LoRAWrapper(getattr(layer.attention, attr), rank=lora_rank, alpha=lora_alpha)
            setattr(layer.attention, attr, wrapped)
            trainable_params.extend([wrapped.lora_A, wrapped.lora_B])
        # MLP or MultiHeadMoELayer
        mlp = layer.mlp
        if isinstance(mlp, mp.MultiHeadMoELayer):
            for attr in ("split_linear", "merge_linear", "shared_expert_fc1", "shared_expert_fc2"):
                wrapped = LoRAWrapper(getattr(mlp, attr), rank=lora_rank, alpha=lora_alpha)
                setattr(mlp, attr, wrapped)
                trainable_params.extend([wrapped.lora_A, wrapped.lora_B])
        else:
            for attr in ("fc1", "fc2"):
                if hasattr(mlp, attr):
                    wrapped = LoRAWrapper(getattr(mlp, attr), rank=lora_rank, alpha=lora_alpha)
                    setattr(mlp, attr, wrapped)
                    trainable_params.extend([wrapped.lora_A, wrapped.lora_B])

    # 4b. Differentiable ulysses_scheduler().undispatch
    class _AllGatherVarlen(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x_local: torch.Tensor, split_sizes: list[int], cp_group):
            ctx.split_sizes = split_sizes
            ctx.rank = dist.get_rank(cp_group)
            world = dist.get_world_size(cp_group)
            max_len = max(split_sizes)
            s_local = x_local.shape[0]
            if s_local < max_len:
                pad_shape = (max_len - s_local, *x_local.shape[1:])
                x_pad = torch.cat([x_local, torch.zeros(pad_shape, device=x_local.device, dtype=x_local.dtype)], dim=0)
            else:
                x_pad = x_local.contiguous()
            gathered = [torch.empty_like(x_pad) for _ in range(world)]
            dist.all_gather(gathered, x_pad, group=cp_group)
            chunks = [g[:sz] for g, sz in zip(gathered, split_sizes)]
            return torch.cat(chunks, dim=0)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            start = sum(ctx.split_sizes[: ctx.rank])
            end = start + ctx.split_sizes[ctx.rank]
            return grad_out[start:end].contiguous(), None, None

    sched = mp.ulysses_scheduler()
    orig_undispatch = sched.undispatch

    def _diff_undispatch(x_local: torch.Tensor) -> torch.Tensor:
        cp_group = psm.get_parallel_group("cp")
        if cp_group is None or dist.get_world_size(cp_group) == 1:
            return orig_undispatch(x_local)
        splits = list(sched.cp_split_sizes)
        if hasattr(sched, '_cp_split_sizes'): sched._cp_split_sizes = None
        return _AllGatherVarlen.apply(x_local, splits, cp_group)

    sched.undispatch = _diff_undispatch

    # 5. Optional gradient checkpointing around each TransformerLayer
    if enable_grad_checkpoint:
        from torch.utils.checkpoint import checkpoint

        for layer in model.block.layers:
            orig_fwd = layer.forward

            def _make_ckpt_fwd(fn):
                def _ckpt_fwd(hidden_states, rope, varlen_handler, modality_dispatcher, cp_split_sizes):
                    if torch.is_grad_enabled() and hidden_states.requires_grad:
                        return checkpoint(
                            fn,
                            hidden_states,
                            rope,
                            varlen_handler,
                            modality_dispatcher,
                            cp_split_sizes,
                            use_reentrant=False,
                        )
                    return fn(hidden_states, rope, varlen_handler, modality_dispatcher, cp_split_sizes)
                return _ckpt_fwd

            layer.forward = _make_ckpt_fwd(orig_fwd)

    return trainable_params


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.named_parameters() if "lora_" in k}


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> int:
    loaded = 0
    params = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in state.items():
            if k in params:
                params[k].copy_(v.to(device=params[k].device, dtype=params[k].dtype))
                loaded += 1
    return loaded
