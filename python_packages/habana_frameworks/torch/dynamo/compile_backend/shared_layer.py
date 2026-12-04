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

import operator

import habana_frameworks.torch.internal.bridge_config as bc
from habana_frameworks.torch.dynamo.compile_backend import config as hpu_backend_config
from habana_frameworks.torch.dynamo.debug_utils.logger import get_compile_backend_logger
from habana_frameworks.torch.utils.version_checker import is_pytorch_at_least

import torch
import torch.fx
from torch.fx.experimental.proxy_tensor import py_sym_types

from ._helpers import is_view_node
from ._shared_layer_C import shared_layer_validation
from .random_utils import HABANA_RANDOM_OPS

logger = get_compile_backend_logger()

hpu_supported_op_list = {
    "_to_copy",
    "alias",
    "as_strided",
    "as_strided_scatter",
    "clamp",
    "copy",
    "full",
    "getitem",
    "slice_scatter",
    "select_scatter",
    "_native_batch_norm_legit_functional",
    # instance_norm_backward needs to be explicitly added to that list because there
    # is no aten::instance_norm_backward that could be overridden by hpu implementation
    "instance_norm_backward",
    # Custom ops
    "block_softmax_adjustment",
    "block_softmax_staged_sum_max",
    "convert_from_int4",
    "convert_from_uint4",
    "dequantize_nf4",
    "quantize_nf4",
    "ctc_loss_custom",
    "ctc_loss_custom_backward",
    "in_place_interleave",
    "kv_reorder",
    "mamba_pscan",
    "mamba_pscan_update",
    "causal_conv1d_fwd",
    "causal_conv1d_update",
    "mixture_of_experts_fp8_measurement",
    "mixture_of_experts_fwd",
    "mixture_of_experts_bwd",
    "mixture_of_experts_recomp_fwd",
    "mixture_of_experts_recomp_bwd",
    "one_hot",
    "rotary_pos_embedding",
    "rotary_pos_embedding_backward",
    # Torchvision
    "roi_align",
    "_roi_align_backward",
    "nms",
    "deform_conv2d",
    "_deform_conv2d_backward",
    # Scaled Dot Product Attention
    "sdpa_recomp_fwd",
    "sdpa_recomp_fwd_dropout",
    "sdpa_recomp_fwd_non_dropout",
    "sdpa_recomp_fwd_dropout_seed",
    "sdpa_recomp_bwd",
    "sdpa_fwd",
    "sdpa_fwd_dropout",
    "sdpa_fwd_non_dropout",
    "sdpa_fwd_dropout_seed",
    "sdpa_bwd",
    "fp8_sdpa_fwd",
    "fp8_sdpa_fwd_dropout",
    "fp8_sdpa_fwd_non_dropout",
    "fp8_sdpa_fwd_dropout_seed",
    "fp8_sdpa_bwd",
    "fp8_sdpa_recomp_bwd",
    "fp8_sdpa_recomp_fwd",
    "fp8_sdpa_recomp_fwd_dropout",
    "fp8_sdpa_recomp_fwd_non_dropout",
    "fp8_sdpa_recomp_fwd_dropout_seed",
    "clone",
    "copy_",
    # view ops
    "view",
    "_unsafe_view",
    "slice",
    "squeeze",
    "split",
    "convolution",
    "convolution_backward",
    # G3
    "max_pool2d_with_indices_backward",
    "sum",
    # Quantization
    "quantize_per_tensor",
    "dequantize_per_tensor",
    "quantize_per_channel",
    "dequantize_per_channel",
    # Activation checkpoint
    "run_and_save_rng_state",
    "run_with_rng_state",
    "habana_seed_generator",
}

# When below flag is enabled, aten.linear and aten.matmul decompositions
# are overriden in eager and torch.compile.
if bc.get_pt_hpu_override_linear_matmul_eager():
    hpu_supported_op_list.update(["matmul_bwd", "linear", "linear_backward"])

hpu_supported_ops_restricted = {}

if bc.get_pt_hpu_wrap_random_ops_compile():
    hpu_supported_op_list.update(["rand", "randint", "randn", "uniform", "habana_random_wrapper"])
    hpu_supported_ops_restricted.update(
        {
            "randperm": ("dtype", {torch.long}),
        }
    )

hpu_fallback_op_list = {
    # Random OPs.
    "seed",
    "manual_seed",
    "initial_seed",
    "get_rng_state",
    "set_rng_state",
    # Other
    "slice_backward",  # SW-146680
    "addcmul",
    # Non-inferable
    "nonzero",
    "_unique2",
    "bincount",
}

hpu_conditional_fallback_op_list = {
    "index",  # SW-146773
}

# List of ops that do not support dynamic shape in torch.compile
# Ops added to this list will fallback to eager if DS is enabled
hpu_ds_fallback_list = {
    # SW-180608
    # Fallback for all FusedSDPA op variants
    "sdpa_fwd",
    "sdpa_fwd_dropout",
    "sdpa_fwd_non_dropout",
    "sdpa_fwd_dropout_seed",
    "sdpa_bwd",
    "sdpa_recomp_fwd",
    "sdpa_recomp_fwd_dropout",
    "sdpa_recomp_fwd_non_dropout",
    "sdpa_recomp_fwd_dropout_seed",
    "sdpa_recomp_bwd",
    "fp8_sdpa_recomp_fwd",
    "fp8_sdpa_bwd",
    "fp8_sdpa_recomp_bwd",
}


META_SHAPE_CHANGED_EXCEPTION = "Meta output shape changed."


def is_index_op_self_dim_upto_4d(node):
    indices_arg = node.args[1]
    shape = None
    tensor_meta = node.meta.get("val", node.meta.get("tensor_meta"))
    if tensor_meta is not None:
        if isinstance(tensor_meta, torch.Tensor):
            shape = tensor_meta.shape
        elif isinstance(tensor_meta, py_sym_types):
            shape = tensor_meta
    # if not shape or len(shape) != 2 or len(shape) != len(indices_arg):
    # Currently, we only handle 2D tensors
    return len(shape) <= 4 and len(shape) == len(indices_arg)


# Returns True when the index.hacked_twin op needs to fallback to eager
def check_for_conditional_eager_fallback(node, op_name, is_dynamic):
    if op_name not in hpu_conditional_fallback_op_list:
        return False, ""
    if is_dynamic:
        return True, "Dynamic shape is not supported for this op"
    if is_index_op_self_dim_upto_4d(node):
        return False, ""

    indices = node.args[1]
    for index in indices:
        # None indices or non-hpu indices are not supported inside graph
        if index is None or index.meta["output_device"].type != "hpu":
            return True, "Indices are None or not on HPU device"
    return False, ""


# Returns False when the index_put op needs to fallback to eager
def index_put_support_check(node, is_dynamic):
    # Dynamic shape is not supported
    if is_dynamic:
        return False
    t = node.args[0]
    # Note: Not adding pre-Gaudi2 related unsupported dtype fallbacks for t
    indices = node.args[1]
    accumulate = node.args[3] if len(node.args) == 4 else False

    def accumulate_support_check(accumulate, index, i, t):
        if accumulate:
            return True
        for output_dtype in index.meta["output_dtypes"]:
            if output_dtype == torch.bool:
                return True
        return True

    bool_indices_count = 0
    for i, index in enumerate(indices):
        # None indices are not supported
        if index is None:
            return False
        # Onlu HPU indices are supported
        if not (
            index.meta["output_device"] == torch.device("hpu") or index.meta["output_device"] == torch.device("hpu:0")
        ):
            return False
        # Long and Bool indices mix are supported
        # Check for cases with accumulate flag
        if not accumulate_support_check(accumulate, index, i, t):
            return False
        for output_dtype in index.meta["output_dtypes"]:
            if output_dtype == torch.bool:
                bool_indices_count = bool_indices_count + 1  # return True
        if bool_indices_count > 1:
            return False

    return True


def check_for_default_op_support(op_name, node, is_dynamic):
    if op_name == "index_put":
        supported = index_put_support_check(node, is_dynamic)
        reason = "Conditional graph support for index_put op" if supported else ""
        return supported, reason
    # mxfp4 ops use op_validator_exception: true in hpu_op.yaml because the
    # weights are packed uint8, which would fail the guid dtype check in the
    # shared-layer validator.  As a result no C++ validator is generated for
    # these ops, so shared_layer_validation() returns false and the op would
    # fall back to eager.  Bypass shared-layer validation here instead –
    # the same treatment applied to mixture_of_experts_fwd/bwd above.
    if node.target.__name__ in {
        "mixture_of_experts.mxfp4",
        "mixture_of_experts.mxfp4_fused_weights",
        "mixture_of_experts.bias_mxfp4_fused_weights",
        "mixture_of_experts.int4",
        "mixture_of_experts.int4_fused_weights",
    }:
        return True, "Graph support for mxfp4/int4 mixture_of_experts op"
    if op_name in hpu_supported_op_list:
        return True, "Graph support based on hpu_supported_op_list"
    if op_name in hpu_supported_ops_restricted:
        restrictions = hpu_supported_ops_restricted[op_name]
        parameter = node.val_kwargs.get(restrictions[0])
        if parameter in restrictions[1]:
            return True, "Graph support based on hpu_supported_ops_restricted"
    # Enable torch.compile for user's CustomOp API
    if hasattr(node.target, "namespace") and node.target.namespace == "custom_op":
        return True, "Graph support for user's CustomOp"
    return False, ""


def check_for_default_fallback(op_name, node, is_dynamic=False):
    if op_name in hpu_fallback_op_list:
        return True, "Default fallback based on hpu_fallback_op_list"
    # Support of activation checkpoint random ops is determined based on
    # the actual random op support.
    if op_name in ["run_and_save_rng_state", "run_with_rng_state"]:
        idx = 0 if op_name == "run_and_save_rng_state" else 1
        random_op = str(node.val_args[idx])
        do_fallback = random_op not in HABANA_RANDOM_OPS
        reason = f"Random op {random_op} not supported in activation_checkpoint flow" if do_fallback else ""
        return do_fallback, reason
    unsupported_types = {"permute": torch.int64}
    if op_name in unsupported_types:
        for output_dtype in node.meta["output_dtypes"]:
            if output_dtype == unsupported_types[op_name]:
                return True, f"Op not supported with dtype: {output_dtype}"

    # If op is in hpu_ds_fallback_list and dynamic shape is enabled,
    # eager fallback will take place
    if op_name in hpu_ds_fallback_list and is_dynamic:
        return True, "Op not supported in dynamic shapes flow"

    # representing scalar float value NaN in JIT fails, by being pasted as
    # literal nan and interpreted as reference to global variable nan imported
    # from math lib, rather than the value itself
    for arg in node.args:
        if torch.is_tensor(arg):
            continue

        if arg != arg:  # noqa PLR0124
            return True, "Scalar NaN is not supported in graph mode"

    return False, ""


def is_graph_output_leaf_view(node: torch.fx.Node) -> bool:
    """Checks whether a node is a view op that reaches graph outputs only through other views.

    Since torch 2.14 dynamo traces view attributes (e.g. ``x.T``) as aten ops, so a view
    of a graph input can be returned straight from the graph instead of being rebuilt
    from its source outside of it. Mirrors the chains eagerized by pass_eagerize_leaf_views,
    including ``getitem`` on a view op output (e.g. ``split``).

    Args:
        node: FX node to check.

    Returns:
        True if the node is a view op (or a getitem of one) and every path from it ends in
        an output node through view ops only.
    """
    is_getitem_of_view = (
        node.op == "call_function"
        and node.target is operator.getitem
        and isinstance(node.args[0], torch.fx.Node)
        and is_view_node(node.args[0])
    )
    if not (is_view_node(node) or is_getitem_of_view):
        return False
    return len(node.users) > 0 and all(user.op == "output" or is_graph_output_leaf_view(user) for user in node.users)


def is_eager_fallback_required(node: torch.fx.Node, is_dynamic=False) -> bool:
    """
    This function is supposed to ask shared layer whether specific
    node is supported by the device.
    """

    def execute_fallback(do_fallback, reason=""):
        if do_fallback:
            # This log line is used by the logging analysis tool. Please be cautious
            # when changing.
            logger.warn(
                "Fallback required. Node: {} Target: {} Meta: {}",
                node,
                node.target,
                node.meta,
            )
            logger.warn("Node.args: {}, Node.kwargs: {}", args, kwargs)
            logger.warn("Fallback reason: {}", reason)
        elif reason:
            logger.debug(
                "Node: {} Target: {}, added to graph without shared layer validation. Reason: {}",
                node,
                str(node.target),
                reason,
            )

        fallback_log = f"Node: {node} requires fallback: {do_fallback}"
        logger.debug(fallback_log)
        if do_fallback and is_pytorch_at_least("2.14") and is_graph_output_leaf_view(node):
            # A view chain feeding only graph outputs is eagerized anyway by pass_eagerize_leaf_views,
            # so its own fallback is intentional; see pass_check_eager_fallbacks.
            node.meta["eager_leaf_view"] = True
        elif not (hpu_backend_config.use_eager_fallback or do_fallback is False):
            raise AssertionError(fallback_log)

        return do_fallback

    if not node.op == "call_function":
        raise AssertionError("Incorrect op")
    output_device = node.meta["output_device"].type
    if output_device != "hpu":
        logger.debug(
            "Node: {} requires fallback: False, due to non-hpu output device: {}",
            node,
            output_device,
        )
        return False

    args, kwargs = node.val_args, node.val_kwargs
    op_name = node.target.__name__.split(".")[0]

    default_fallback, reason = check_for_default_fallback(op_name, node, is_dynamic)
    if default_fallback:
        return execute_fallback(True, reason)

    # some ops execute in eager mode, but if some conditions are satisfied
    # they can be part of the larger graph
    conditional_eager_fallback, reason = check_for_conditional_eager_fallback(node, op_name, is_dynamic)
    if conditional_eager_fallback:
        return execute_fallback(True, reason)

    conditional_graph_support, reason = check_for_default_op_support(op_name, node, is_dynamic)
    if conditional_graph_support:
        return execute_fallback(False, reason)

    arg_types = [type(arg) for arg in args]
    normalized_args = torch.fx.operator_schemas.normalize_function(node.target, args, kwargs, arg_types)

    if normalized_args is None:
        args = args[::-1]
        arg_types = arg_types[::-1]
        normalized_args = torch.fx.operator_schemas.normalize_function(node.target, args, kwargs, arg_types)

    if normalized_args is None:
        return execute_fallback(True, "Failed to normalize function")

    args, kwargs = normalized_args
    reason = ""
    try:
        # Extracts underlying values from sym nodes
        def convert(val):
            if isinstance(val, torch.SymInt | torch.SymFloat | torch.SymBool):
                return val.node.hint
            # if list, then check if it contains any sym node
            elif isinstance(val, list):
                return [convert(i) for i in val]
            return val

        concrete_args = tuple(convert(arg) for arg in args)
        concrete_kwargs = {key: convert(val) for key, val in kwargs.items()}
        # Sometimes we get only number, but tensor is required
        allow_numbers_as_tensors = torch._C._should_allow_numbers_as_tensors(
            node.target._schema.name.split("::")[-1].split(".")[0]
        )

        output_shapes = str(node.meta["output_shapes"])

        shared_meta = [
            (len(shape), dtype)
            for shape, dtype in zip(node.meta["output_shapes"], node.meta["output_dtypes"], strict=False)
        ]
        do_fallback = not shared_layer_validation(
            op_name,
            node.target._schema,
            allow_numbers_as_tensors,
            is_dynamic,
            shared_meta,
            *concrete_args,
            **concrete_kwargs,
        )
        if not str(node.meta["output_shapes"]) == output_shapes:
            raise AssertionError(META_SHAPE_CHANGED_EXCEPTION)
        if do_fallback:
            reason = "Shared layer validation failed"
            logger.debug(reason)
    except Exception as e:
        if str(e) == META_SHAPE_CHANGED_EXCEPTION:
            raise Exception(f"Shared layer modified node output shape in {node.target}. Aborting.") from e
        reason = f"Exception raised in shared layer validation. Exception: {str(e)}"
        logger.debug(reason)
        do_fallback = True

    return execute_fallback(do_fallback, reason)
