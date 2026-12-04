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

import pytest
import torch
from habana_frameworks.torch.dynamo.compile_backend.partition_fn import (
    constant_fold_joint_graph,
    remove_unnecessary_clone,
)
from habana_frameworks.torch.utils.version_checker import is_pytorch_older_than
from test_utils import compile_function_if_compile_mode
from torch.fx.experimental.proxy_tensor import make_fx


class ModuleWithUnnecessaryClone(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x):
        y = torch.relu(x)
        y_cloned = y.clone()
        z = y_cloned + y
        return z


class ModuleWithUnnecessaryCloneAndViews(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x):
        y = torch.relu(x)
        y_cloned = y.clone()
        y_trans = y_cloned.transpose(0, 1)
        z = torch.matmul(y, y_trans)
        return z


class ModuleWithNecessaryClone(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x):
        y = torch.relu(x)
        y_cloned = y.clone()
        # y_cloned is modified but y not
        y_modified = y_cloned.add_(3.0)
        z = y + y_modified
        return z


class ModuleWithNecessaryCloneAndViews(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x):
        y = torch.relu(x)
        y_cloned = y.clone()
        y_expanded = y_cloned.expand_as(x)
        # y_cloned is modified but y not
        y_modified = y_expanded.add_(3.0)
        z = torch.mul(y, y_modified)
        return z


def run_model_and_compare_results(model, no_clone=True):
    x = torch.randn(4, 4)
    cpu_ref = model(x)

    gm = make_fx(model)(x)
    optimized_gm = remove_unnecessary_clone(gm)

    if no_clone:
        for node in gm.graph.nodes:
            if node.op == "call_function" and node.target == torch.ops.aten.clone.default:
                return False

    hpu_output = optimized_gm(x.to("hpu"))
    return torch.allclose(cpu_ref, hpu_output.to(device=torch.device("cpu")), rtol=1e-6, atol=1e-6)


def test_remove_unnecessary_clone():
    model = ModuleWithUnnecessaryClone()
    assert run_model_and_compare_results(model, True)


def test_remove_unnecessary_clone_with_views():
    model = ModuleWithUnnecessaryCloneAndViews()
    assert run_model_and_compare_results(model, True)


def test_not_remove_necessary_clone():
    model = ModuleWithNecessaryClone()
    # if the necessary clone is removed, the correctness check will fail
    assert run_model_and_compare_results(model, False)


def test_not_remove_necessary_clone_with_views():
    model = ModuleWithNecessaryCloneAndViews()
    # if the necessary clone is removed, the correctness check will fail
    assert run_model_and_compare_results(model, False)


def select_add_zero(x):
    return torch.select(x, 1, 1).add(0)


@pytest.mark.skipif(is_pytorch_older_than("2.14"), reason="add(0) is folded away only since PyTorch 2.14")
def test_constant_fold_keeps_view_output_materialized():
    """
    Since torch 2.14 constant folding removes identity ops with a scalar operand (e.g. add(0)),
    which would return the select view straight from the graph. The output must stay materialized
    and the view must keep its own metadata.
    """
    x = torch.randn(6, 10)
    # Joint graphs return a tuple of outputs
    gm = make_fx(lambda x: (select_add_zero(x),), tracing_mode="fake")(x)

    gm = constant_fold_joint_graph(gm)

    (output,) = gm.graph.output_node().args[0]
    assert output.target == torch.ops.aten.clone.default
    select = output.args[0]
    assert select.target == torch.ops.aten.select.int
    assert select.meta["val"].stride() == (10,)
    assert output.meta["val"].stride() == (1,)
    assert torch.equal(gm(x)[0], select_add_zero(x))


@pytest.mark.skipif(is_pytorch_older_than("2.14"), reason="add(0) is folded away only since PyTorch 2.14")
def test_constant_fold_multiple_outputs_folding_to_one_view():
    """
    Several outputs folding to the same view must each get a clone with contiguous metadata,
    not the metadata of the view they were folded to.
    """
    x = torch.randn(6, 10)

    def fn(x):
        v = torch.select(x, 1, 1)
        return (v.add(0), v.mul(1))

    gm = make_fx(fn, tracing_mode="fake")(x)

    gm = constant_fold_joint_graph(gm)

    outputs = gm.graph.output_node().args[0]
    assert len(outputs) == 2
    for output in outputs:
        assert output.target == torch.ops.aten.clone.default
        assert output.meta["val"].stride() == (1,)
        assert output.meta["val"].storage_offset() == 0
    assert outputs[0].meta is not outputs[1].meta
    ref = fn(x)
    for out, expected in zip(gm(x), ref, strict=True):
        assert torch.equal(out, expected)


def test_compile_select_add_zero_fwd_bwd_no_eager_fallback():
    x = torch.randn(6, 10, requires_grad=True)
    hx = x.detach().to("hpu").requires_grad_()

    compiled_fn = compile_function_if_compile_mode(select_add_zero, options={"use_eager_fallback": False})

    # cpu
    ref_out = select_add_zero(x)
    ref_out.sum().backward()

    # hpu
    hpu_out = compiled_fn(hx)
    hpu_out.sum().backward()

    assert torch.allclose(hpu_out.to("cpu"), ref_out)
    assert torch.allclose(hx.grad.to("cpu"), x.grad)
