###############################################################################
# Copyright (c) 2021-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
###############################################################################

import copy
import os
from unittest import mock

import functorch
from habana_frameworks.torch.dynamo.compile_backend import config as hpu_backend_config
from habana_frameworks.torch.dynamo.debug_utils.graph_repro_utils import (
    map_hpu_backend_config_snapshot_to_dict,
    store_fx_graph_as_code,
)
from habana_frameworks.torch.dynamo.debug_utils.logger import get_compile_backend_logger, log_function_start_end
from habana_frameworks.torch.dynamo.utils import str_to_bool
from habana_frameworks.torch.utils.version_checker import is_pytorch_at_least

import torch
from torch._dynamo.utils import detect_fake_mode

from .freezing_passes import freeze
from .internal import (
    optimize_post_partitioner,
    optimize_pre_partitioner,
    optimize_pre_placement,
    partition_module,
)
from .random_utils import is_backward_checkpoint_op

logger = get_compile_backend_logger()


def _gen_graph_name():
    current_ordinal = _gen_graph_name.ordinal
    graph_name = f"graph_{current_ordinal:04d}_base_fx"
    _gen_graph_name.ordinal = current_ordinal + 1
    return graph_name


_gen_graph_name.ordinal = 0


def copy_graph_if_backward(original_graph_module, is_backward):
    # [SW-219941] / [https://github.com/pytorch/pytorch/pull/153827]
    # In backward, we need to use the copy of graph module
    # to avoid issues with the graph being modified in-place.
    # There was issue that creating fused modules and
    # input list caused problems with autograd graph.
    graph_module = copy.deepcopy(original_graph_module) if is_backward else original_graph_module

    return graph_module


def _is_rng_state_placeholder(node: torch.fx.Node) -> bool:
    """Returns whether a placeholder is the RNG state consumed by a checkpointed random op in backward."""
    return any(is_backward_checkpoint_op(user) and user.args[0] is node for user in node.users)


def bind_tensor_only_size_symbols(
    graph_module: torch.fx.GraphModule, example_inputs: list
) -> tuple[list, list[tuple[int, int]]]:
    """Adds SymInt placeholders for size symbols that are bound only by tensor dimensions.

    Since PyTorch 2.14 the AOTAutograd partitioner keys backward SymInt bindings by the
    unreplaced placeholder symbol, so a backward graph may receive only tensors (e.g.
    ``tangents_1: f32[s0]``) without the SymInt input that binds ``s0``. The HPU recipe
    resolves symbol values exclusively from SymInt graph inputs, so such a symbol stays
    unresolved at launch. Prepending a SymInt placeholder per such symbol restores the
    graph signature produced by earlier PyTorch versions.

    RNG-state placeholders (first argument of ``run_with_rng_state``, inserted by activation
    checkpointing) are never used as size sources: their fake metadata is the CPU generator
    state (e.g. ``u8[s0]``), which does not describe the runtime HPU seed tensor (0-dim).

    Args:
        graph_module: Graph to update in place.
        example_inputs: Example inputs matching the current graph placeholders.

    Returns:
        Example inputs extended with the new SymInt values, and the ``(input_index, dim)``
        pairs from which each new input is read at runtime, in placeholder order.
    """
    placeholders = list(graph_module.graph.find_nodes(op="placeholder"))
    bound_symbols = set()
    for node in placeholders:
        val = node.meta.get("val")
        if isinstance(val, torch.SymInt) and val.node.expr.is_Symbol:
            bound_symbols.add(val.node.expr)

    new_sym_sizes = []
    size_sources = []
    compound_sizes = []
    for input_idx, node in enumerate(placeholders):
        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor) or _is_rng_state_placeholder(node):
            continue
        for dim, size in enumerate(val.size()):
            if not isinstance(size, torch.SymInt):
                continue
            if not size.node.expr.is_Symbol:
                compound_sizes.append((node.name, dim, size.node.expr))
            elif size.node.expr not in bound_symbols:
                bound_symbols.add(size.node.expr)
                new_sym_sizes.append(size)
                size_sources.append((input_idx, dim))

    # Symbols appearing only inside expressions (e.g. ``2*s0``) cannot be read directly from a tensor dimension
    for name, dim, expr in compound_sizes:
        unbound = expr.free_symbols - bound_symbols
        if unbound:
            logger.warn(
                f"Backward graph input {name} dim {dim} has size {expr} with symbols {sorted(map(str, unbound))} "
                "not bound by any SymInt input; the HPU recipe may fail to resolve them"
            )

    if not new_sym_sizes:
        return example_inputs, size_sources

    with graph_module.graph.inserting_before(placeholders[0]):
        for size in new_sym_sizes:
            graph_module.graph.placeholder(f"sym_{size.node.expr}").meta["val"] = size
    graph_module.recompile()

    return new_sym_sizes + list(example_inputs), size_sources


@log_function_start_end
def hpu_freezing_compiler_inner(
    graph_module_org: torch.fx.GraphModule,
    dyn_graph_module: torch.fx.GraphModule,
    example_inputs: list[torch.Tensor],
    is_training: bool,
    is_backward: bool,
):
    """
    This function will be called for each input FX graph. This will only process
    inference graphs where we run inference specific passes and parameter freezing.
    """

    if is_training or is_backward:
        raise AssertionError("Incorrect mode")

    graph_module = copy_graph_if_backward(graph_module_org, is_backward)

    graph_name = _gen_graph_name()

    # Perform optimizations on a graph before running passes for preparing the partitioner.
    optimize_pre_placement(graph_module, graph_name, example_inputs, is_training, is_backward)

    # Perform optimizations on a graph before the partitioner.
    optimize_pre_partitioner(graph_module, graph_name, example_inputs, is_training, is_backward)

    graph_module, non_param_input_ids = freeze(
        dynamo_gm=dyn_graph_module, aot_autograd_gm=graph_module, example_inputs=example_inputs
    )
    optimized_example_inputs = [example_inputs[i] for i in non_param_input_ids]
    fake_mode = detect_fake_mode(optimized_example_inputs)

    if tracing_context := torch._guards.TracingContext.try_get():
        fw_metadata = tracing_context.fw_metadata
        params_flat = tracing_context.params_flat
        if fw_metadata is None or params_flat is None:
            raise AssertionError("Incorrect metadata or params")
        for i in range(len(params_flat)):
            if i not in non_param_input_ids:
                params_flat[i] = None

    with mock.patch.object(fake_mode, "allow_non_fake_inputs", True):
        # Partition the module based on propagated device placement data.
        partition_module(graph_module, graph_name, optimized_example_inputs, is_training, is_backward)

        # Perform optimizations on a graph after the partitioner.
        optimize_post_partitioner(graph_module, graph_name, optimized_example_inputs, is_training, is_backward)

        # Return the module in boxed format required by AOT Autograd.
        if not hpu_backend_config.use_boxed_input:
            boxed_function = functorch.compile.make_boxed_func(graph_module.forward)
        else:

            def wrapper(args: list):
                return graph_module.forward(args)

            wrapper._boxed_call = True
            boxed_function = wrapper

        def wrapper(args):
            args_new = [args[i] for i in non_param_input_ids]
            args.clear()
            return boxed_function(args_new)

        wrapper._boxed_call = True

        return wrapper


@log_function_start_end
def hpu_compiler_inner(
    graph_module_org: torch.fx.GraphModule, example_inputs: list[torch.Tensor], is_training: bool, is_backward: bool
):
    """
    This function will be called for each input FX graph. There will be at least
    three separate graphs for FWD, BWD and optimizer. Each of these phases can
    also generate multiple graphs and calls to this function.
    """
    graph_module = copy_graph_if_backward(graph_module_org, is_backward)

    size_sources = []
    if is_backward and is_pytorch_at_least("2.14"):
        example_inputs, size_sources = bind_tensor_only_size_symbols(graph_module, example_inputs)

    if not is_training and str_to_bool(os.environ.get("PT_HPU_USE_FUSE_SDPA_PASS", "False")):
        # optimize the module before partitioning it
        # we will fuse the attention module here
        from habana_frameworks.torch.dynamo.compile_backend._passes.fuse_attention import (
            hpu_recursive_joint_graph_passes,
        )

        hpu_recursive_joint_graph_passes(graph_module)

    if hpu_backend_config.enable_flex_attention:
        from habana_frameworks.torch.dynamo.compile_backend.flex_attention import (
            hpu_flex_attention_passes,
        )

        hpu_flex_attention_passes(graph_module, example_inputs, is_training, is_backward)

    graph_name = _gen_graph_name()

    if hpu_backend_config.dump_graph_repro:
        store_fx_graph_as_code(
            graph_module,
            example_inputs,
            graph_name,
            options=map_hpu_backend_config_snapshot_to_dict(hpu_backend_config),
        )
    # Perform optimizations on a graph before running passes for preparing the partitioner.
    optimize_pre_placement(graph_module, graph_name, example_inputs, is_training, is_backward)

    # Perform optimizations on a graph before the partitioner.
    optimize_pre_partitioner(graph_module, graph_name, example_inputs, is_training, is_backward)

    # Partition the module based on propagated device placement data.
    partition_module(graph_module, graph_name, example_inputs, is_training, is_backward)

    # Perform optimizations on a graph after the partitioner.
    optimize_post_partitioner(graph_module, graph_name, example_inputs, is_training, is_backward)

    # Return the module in boxed format required by AOT Autograd.
    if not hpu_backend_config.use_boxed_input:
        boxed_function = functorch.compile.make_boxed_func(graph_module.forward)
    else:

        def boxed_function(args: list):
            return graph_module.forward(args)

        boxed_function._boxed_call = True

    if not size_sources:
        return boxed_function

    def wrapper(args: list):
        # Feed the SymInt placeholders added by bind_tensor_only_size_symbols
        args[:0] = [args[input_idx].size(dim) for input_idx, dim in size_sources]
        return boxed_function(args)

    wrapper._boxed_call = True
    return wrapper


def hpu_training_compiler_fw(graph_module: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
    """
    Just passthrough for forward pass training compilation.
    """
    return hpu_compiler_inner(graph_module, example_inputs, True, False)


def hpu_training_compiler_bw(graph_module: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
    """
    Just passthrough for backward pass training compilation.
    """
    return hpu_compiler_inner(graph_module, example_inputs, True, True)


def hpu_inference_compiler(
    graph_module: torch.fx.GraphModule, example_inputs: list[torch.Tensor], dyn_graph_module: torch.fx.GraphModule
):
    """
    Just passthrough for forward inference compilation.
    """
    if torch._inductor.config.freezing:
        return hpu_freezing_compiler_inner(graph_module, dyn_graph_module, example_inputs, False, False)
    else:
        return hpu_compiler_inner(graph_module, example_inputs, False, False)
