"""FlatQuant adapter for the Qwen3 architecture (not part of upstream FlatQuant).

Upstream ships adapters for LLaMA-2/3/3.1, Qwen2.5 and DeepSeek-V3 only. This
is a port of its Qwen2.5 adapter (flatquant/model_tools/qwen_utils.py at
commit 9d88ffc) to Qwen3, written against transformers 4.51.3 (the first
release line with Qwen3). The FlatQuant method is unchanged: the same
transforms (ln_trans, o_trans, kcache_trans, vcache_trans, up_gate_trans,
down_trans), the same quantizers and the same call order. The MLP wrapper is
upstream's Qwen2 class, reused as is. The attention wrapper reuses upstream's
methods and differs from the Qwen2.5 one in exactly three places:

  1. Qwen3 applies per-head RMSNorm (q_norm, k_norm) to q and k after the
     projections and before RoPE; they are kept at that point, unfused.
  2. Qwen3 has an explicit head_dim (128) with heads * head_dim != hidden_size
     (4096 vs 2560 on the 4B), so head_dim comes from the module instead of
     hidden_size // heads.
  3. transformers >= 4.48 computes RoPE once in the model and passes
     position_embeddings; FlatQuant's calibration loop calls a decoder layer
     with position_ids only, so the wrapper keeps its own rotary module for
     that case (what the 4.45 Qwen2 attention did).
"""
from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn
import transformers
from transformers.models.qwen3.modeling_qwen3 import (Qwen3Attention, Qwen3RotaryEmbedding,
                                                     apply_rotary_pos_emb, repeat_kv)

from flatquant.flat_linear import FlatQuantizedLinear
from flatquant.function_utils import get_decompose_dim
from flatquant.model_tools.qwen_utils import FlatQuantQwen2Attention, FlatQuantQwen2MLP
from flatquant.quant_utils import ActivationQuantizer
from flatquant.trans_utils import (InvDecomposeTransMatrix, InvSingleTransMatrix, SVDDecomposeTransMatrix,
                                   SVDSingleTransMatrix)
from flatquant.utils import skip_initialization


class FlatQuantQwen3Attention(Qwen3Attention):
    # Upstream methods that are independent of the differences listed above.
    _trans_forward_after_ln = FlatQuantQwen2Attention._trans_forward_after_ln
    _ori_forward_after_ln = FlatQuantQwen2Attention._ori_forward_after_ln
    quant_vcache = FlatQuantQwen2Attention.quant_vcache
    quant_kcache = FlatQuantQwen2Attention.quant_kcache
    reparameterize = FlatQuantQwen2Attention.reparameterize
    init_diag_scale = FlatQuantQwen2Attention.init_diag_scale
    rep_matrix_only = FlatQuantQwen2Attention.rep_matrix_only

    def __init__(self, args, module: Qwen3Attention):
        super().__init__(module.config, module.layer_idx)
        self.args = args
        self.num_heads = module.config.num_attention_heads
        self.num_key_value_heads = module.config.num_key_value_heads
        self.q_norm, self.k_norm = module.q_norm, module.k_norm
        self.rotary_emb = Qwen3RotaryEmbedding(config=module.config)

        self.q_proj = FlatQuantizedLinear(args, module.q_proj)
        self.k_proj = FlatQuantizedLinear(args, module.k_proj)
        self.v_proj = FlatQuantizedLinear(args, module.v_proj)
        self.o_proj = FlatQuantizedLinear(args, module.o_proj)
        self.add_fq_trans()

        if args.q_bits < 16:
            self.q_cache_quantizer = ActivationQuantizer(bits=args.q_bits, sym=not (args.q_asym), lac=args.lac, groupsize=-1)
        if args.k_bits < 16:
            self.k_cache_quantizer = ActivationQuantizer(bits=args.k_bits, sym=not (args.k_asym), lac=args.lac, groupsize=-1)
        if args.v_bits < 16:
            self.v_cache_quantizer = ActivationQuantizer(bits=args.v_bits, sym=not (args.v_asym), lac=args.lac, groupsize=-1)

        self._ori_mode = False
        self._eval_mode = False
        self.diag_init = args.diag_init
        if self.diag_init == "sq_style":
            self.ln_smax = torch.ones_like(self.q_proj.linear.weight.abs().max(dim=0)[0]).cuda() * 1e-5

    def add_fq_trans(self):
        """Upstream add_fq_trans with head_dim taken from the module (difference 2)."""
        if self.args.direct_inv:
            SingleTransMatrix, DecomposeTransMatrix = InvSingleTransMatrix, InvDecomposeTransMatrix
        else:
            SingleTransMatrix, DecomposeTransMatrix = SVDSingleTransMatrix, SVDDecomposeTransMatrix
        if self.args.w_bits < 16 or self.args.a_bits < 16:
            ln_dim_left, ln_dim_right = get_decompose_dim(self.q_proj.linear.weight.shape[1])
            self.ln_trans = DecomposeTransMatrix(ln_dim_left, ln_dim_right, add_diag=self.args.add_diag)
            self.o_trans = SingleTransMatrix(self.config.num_attention_heads)
        else:
            self.ln_trans, self.o_trans = None, None
        head_dim = self.head_dim
        if self.args.k_bits < 16 or self.args.q_bits < 16:
            self.kcache_trans = SingleTransMatrix(head_dim)
        else:
            self.kcache_trans = None
        if self.args.v_bits < 16 or self.args.w_bits < 16 or self.args.a_bits < 16:
            self.vcache_trans = SingleTransMatrix(head_dim)
        else:
            self.vcache_trans = None

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_value=None,
                cache_position=None, position_ids=None, **kwargs):
        bsz, q_len, _ = hidden_states.size()
        if self._ori_mode:
            query_states, key_states, value_states = self._ori_forward_after_ln(hidden_states)
        else:
            query_states, key_states, value_states = self._trans_forward_after_ln(hidden_states)

        # difference 1: per-head q_norm / k_norm before RoPE
        query_states = self.q_norm(query_states.view(bsz, q_len, self.num_heads, self.head_dim)).transpose(1, 2)
        key_states = self.k_norm(key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if position_embeddings is None:  # difference 3: FlatQuant's calibration loop passes position_ids only
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        # ---- here do the quantization ----
        if not self._ori_mode:
            query_states, key_states = self.quant_kcache(query_states, key_states)
            value_states = self.quant_vcache(value_states)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, self.num_heads * self.head_dim)

        if self._ori_mode:
            attn_output = self.o_proj._ori_forward(attn_output)
        else:
            init_shape = attn_output.shape
            attn_output = attn_output.reshape(-1, self.num_heads, self.head_dim)
            if self.o_trans is None and self.vcache_trans is not None:
                attn_output = torch.matmul(attn_output, self.vcache_trans.get_matrix(inv_t=True).T.to(attn_output)).reshape(init_shape)
                attn_output = self.o_proj(attn_output)
            else:
                attn_output = torch.matmul(self.o_trans.get_matrix().T.to(attn_output), attn_output).reshape(init_shape)
                if not self._eval_mode:
                    attn_o_og_it = self.o_trans.get_matrix(inv_t=True)
                    attn_v_og_it = self.vcache_trans.get_matrix(inv_t=True)
                    attn_output = self.o_proj(attn_output, qa_trans=[attn_o_og_it, attn_v_og_it])
                else:
                    attn_output = self.o_proj(attn_output)
        return attn_output, None


def apply_flatquant_to_qwen3(args, model):
    skip_initialization()
    for layer in range(model.config.num_hidden_layers):
        model.model.layers[layer].self_attn = FlatQuantQwen3Attention(args, model.model.layers[layer].self_attn)
        model.model.layers[layer].mlp = FlatQuantQwen2MLP(args, model.model.layers[layer].mlp)
    return model


def get_qwen3(model_name, hf_token=None):
    """Upstream get_qwen2, for Qwen3ForCausalLM."""
    skip_initialization()
    config = transformers.Qwen3Config.from_pretrained(model_name)
    config._attn_implementation_internal = "eager"
    model = transformers.Qwen3ForCausalLM.from_pretrained(model_name, torch_dtype="auto", config=config,
                                                         low_cpu_mem_usage=True)
    model.seqlen = 2048
    logging.info(f"---> Loading {model_name} Model with seq_len: {model.seqlen}")
    return model, apply_flatquant_to_qwen3
