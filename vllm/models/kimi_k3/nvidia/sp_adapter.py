# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-parallel boundaries for Kimi K3/K3.1 on NVIDIA."""

from typing import Any

import torch
from torch import nn

import vllm.envs as envs
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.comm_hook import SPExecutionContext
from vllm.models.common.ops.model_sp_adapter import (
    ModelSPAdapter,
    SPRuntime,
    register_model_sp_adapter,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)

from .model import KimiDecoderLayer, KimiLinearModel, KimiMLP, KimiMoE
from .mtp import KimiK3MultiTokenPredictorLayer

ForwardArgs = tuple[tuple[Any, ...], dict[str, Any]]


def _get_argument(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    name: str,
    index: int,
    default: Any = None,
) -> Any:
    if len(args) > index:
        return args[index]
    return kwargs.get(name, default)


def _replace_argument(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    name: str,
    index: int,
    value: Any,
) -> ForwardArgs:
    if len(args) > index:
        return (*args[:index], value, *args[index + 1 :]), kwargs
    return args, {**kwargs, name: value}


def _activate_sp(context: SPExecutionContext, positions: torch.Tensor) -> None:
    context.sp_active = True
    context.num_tokens = positions.shape[0]
    context.metadata["full_num_tokens"] = positions.shape[0]


def _shard_with_padding_mask(hidden_states: torch.Tensor) -> torch.Tensor:
    if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        forward_context = get_forward_context()
        forward_context.is_padding = sp_padding_mask(
            forward_context.is_padding, hidden_states
        )
    return sp_shard(hidden_states)


def _model_pre(
    module: KimiLinearModel,
    context: SPExecutionContext,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> ForwardArgs | None:
    if not module.use_sequence_parallel:
        return None
    positions = _get_argument(args, kwargs, "positions", 1)
    _activate_sp(context, positions)
    input_ids = _get_argument(args, kwargs, "input_ids", 0)
    inputs_embeds = _get_argument(args, kwargs, "inputs_embeds", 3)
    if inputs_embeds is None:
        inputs_embeds = module.embed_input_ids(input_ids)
    inputs_embeds = _shard_with_padding_mask(inputs_embeds)
    args, kwargs = _replace_argument(args, kwargs, "input_ids", 0, None)
    return _replace_argument(args, kwargs, "inputs_embeds", 3, inputs_embeds)


def _model_post(
    module: KimiLinearModel,
    context: SPExecutionContext,
    output: Any,
) -> Any:
    if not context.sp_active or not isinstance(output, torch.Tensor | tuple):
        return output

    aux_hidden_states: list[torch.Tensor] = []
    if isinstance(output, tuple):
        hidden_states, aux_hidden_states = output
    else:
        hidden_states = output
    full_num_tokens = context.metadata["full_num_tokens"]
    if aux_hidden_states:
        hidden_size = hidden_states.shape[-1]
        packed = torch.cat([hidden_states, *aux_hidden_states], dim=-1)
        packed = sp_all_gather(packed)[:full_num_tokens]
        hidden_states, *aux_hidden_states = packed.split(hidden_size, dim=-1)
        return hidden_states, aux_hidden_states
    return sp_all_gather(hidden_states)[:full_num_tokens]


def _decoder_pre(
    module: KimiDecoderLayer,
    context: SPExecutionContext,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> None:
    if module.use_sequence_parallel:
        positions = _get_argument(args, kwargs, "positions", 0)
        _activate_sp(context, positions)


def _attention_pre(
    module: nn.Module,
    context: SPExecutionContext,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> ForwardArgs | None:
    if not context.sp_active:
        return None
    positions = _get_argument(args, kwargs, "positions", 1)
    full_num_tokens = positions.shape[0]
    context.metadata["full_num_tokens"] = full_num_tokens
    hidden_states = _get_argument(args, kwargs, "hidden_states", 0)
    hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
    return _replace_argument(args, kwargs, "hidden_states", 0, hidden_states)


def _attention_post(
    module: nn.Module,
    context: SPExecutionContext,
    output: torch.Tensor,
) -> torch.Tensor:
    if context.sp_active and output.shape[0] == context.metadata["full_num_tokens"]:
        return sp_reduce_scatter(output)
    return output


def _mlp_pre(
    module: KimiMLP,
    context: SPExecutionContext,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> ForwardArgs | None:
    if not context.sp_active:
        return None
    hidden_states = _get_argument(args, kwargs, "x", 0)
    hidden_states = sp_all_gather(hidden_states)
    context.metadata["full_num_tokens"] = hidden_states.shape[0]
    return _replace_argument(args, kwargs, "x", 0, hidden_states)


def _mlp_post(
    module: KimiMLP,
    context: SPExecutionContext,
    output: torch.Tensor,
) -> torch.Tensor:
    if context.sp_active and output.shape[0] == context.metadata["full_num_tokens"]:
        return sp_reduce_scatter(output)
    return output


def _moe_pre(
    module: KimiMoE,
    context: SPExecutionContext,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> None:
    if module.use_sequence_parallel:
        context.sp_active = True


def _mtp_pre(
    module: KimiK3MultiTokenPredictorLayer,
    context: SPExecutionContext,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> None:
    if module.mtp_block.use_sequence_parallel:
        positions = _get_argument(args, kwargs, "positions", 1)
        _activate_sp(context, positions)


def _mtp_eh_proj_post(
    module: nn.Module,
    context: SPExecutionContext,
    output: torch.Tensor,
) -> torch.Tensor:
    if context.sp_active:
        return _shard_with_padding_mask(output)
    return output


def _mtp_block_post(
    module: KimiDecoderLayer,
    context: SPExecutionContext,
    output: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
) -> tuple[torch.Tensor, torch.Tensor | None, None] | Any:
    if not context.sp_active:
        return output
    hidden_states, prefix_sum, residual = output
    assert residual is not None
    assert context.num_tokens is not None
    hidden_states = sp_all_gather(hidden_states + residual)
    hidden_states = hidden_states[: context.num_tokens]
    return hidden_states, prefix_sum, None


@register_model_sp_adapter("KimiK31ForConditionalGeneration")
@register_model_sp_adapter("KimiK3ForConditionalGeneration")
@register_model_sp_adapter("KimiLinearForCausalLM")
@register_model_sp_adapter("KimiK3MTPModel")
class KimiK3SPAdapter(ModelSPAdapter):
    """Install Kimi's eager SP communication after model construction."""

    def configure(self, model: nn.Module, runtime: SPRuntime) -> None:
        mtp_blocks: set[KimiDecoderLayer] = set()
        for module in model.modules():
            if isinstance(module, KimiLinearModel) and module.use_sequence_parallel:
                runtime.register_model(
                    module,
                    pre_hook=_model_pre,
                    post_hook=_model_post,
                )
            elif (
                isinstance(module, KimiK3MultiTokenPredictorLayer)
                and module.mtp_block.use_sequence_parallel
            ):
                mtp_blocks.add(module.mtp_block)
                runtime.register_model(module, pre_hook=_mtp_pre)
                runtime.register_module(module.eh_proj, post_hook=_mtp_eh_proj_post)
                runtime.register_module(
                    module.mtp_block,
                    pre_hook=_decoder_pre,
                    post_hook=_mtp_block_post,
                )

        for module in model.modules():
            if not (
                isinstance(module, KimiDecoderLayer) and module.use_sequence_parallel
            ):
                continue
            if module not in mtp_blocks:
                runtime.register_model(module, pre_hook=_decoder_pre)
            module.self_attn.o_proj.reduce_results = False
            runtime.register_module(
                module.self_attn,
                pre_hook=_attention_pre,
                post_hook=_attention_post,
            )
            if isinstance(module.mlp, KimiMoE):
                shared_experts = module.mlp.shared_experts
                if (
                    shared_experts is not None
                    and shared_experts.shard_sequence_parallel
                ):
                    runtime.register_module(module.mlp, pre_hook=_moe_pre)

        for module in model.modules():
            if isinstance(module, KimiMLP) and module.shard_sequence_parallel:
                runtime.register_module(
                    module,
                    pre_hook=_mlp_pre,
                    post_hook=_mlp_post,
                )
