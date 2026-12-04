###############################################################################
# Copyright (c) 2026 Intel Corporation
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

# torch.compile Dynamic Shapes test code for backward graphs with tensor-only size symbols
# Set environment variable PT_HPU_LAZY_MODE to 0

import pytest
import torch
from test_utils import compile_function_if_compile_mode, cpu, hpu


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_add_alpha_fwd_bwd_dynamic(dtype):
    """
    Since torch 2.14 the backward graph of add with alpha receives only ``tangents_1: [s0]``
    without a SymInt input binding ``s0``, which the HPU recipe needs to resolve the size.
    The inputs are passed as a dict, which makes dynamo lift a size placeholder whose symbol
    (``s1``) is later replaced by ``s0``.
    """

    def fn(inputs):
        return torch.add(**inputs)

    compiled_fn = compile_function_if_compile_mode(fn)

    for i, size in enumerate([64, 96, 128, 160]):
        a = torch.randn(size, dtype=dtype, requires_grad=True)
        b = torch.randn(size, dtype=dtype, requires_grad=True)
        ha = a.detach().to(hpu).requires_grad_()
        hb = b.detach().to(hpu).requires_grad_()
        if i > 0:
            # First iteration compiles a static graph, as in the single op dynamic min/max tests
            torch._dynamo.mark_dynamic(hb, 0, min=2, max=1024)
            torch._dynamo.mark_dynamic(ha, 0, min=2, max=1024)

        # cpu
        ref_out = fn({"other": b, "alpha": -2.5e-06, "input": a})
        ref_out.backward(torch.ones_like(ref_out))

        # hpu
        hpu_out = compiled_fn({"other": hb, "alpha": -2.5e-06, "input": ha})
        hpu_out.backward(torch.ones_like(hpu_out))

        assert torch.allclose(hpu_out.to(cpu), ref_out, atol=0.001, rtol=0.001)
        assert torch.allclose(ha.grad.to(cpu), a.grad, atol=0.001, rtol=0.001)
        # The grad of ``other`` is scaled by alpha (~2.5e-6), so atol must stay well below that magnitude
        assert torch.allclose(hb.grad.to(cpu), b.grad, atol=1e-7, rtol=0.01)
