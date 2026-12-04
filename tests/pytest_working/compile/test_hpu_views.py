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
import habana_frameworks.torch.internal._bridge_config_C as bc
import pytest
import torch
import torch.nn.functional as F
from habana_frameworks.torch.utils.version_checker import is_pytorch_older_than
from test_utils import (
    compile_function_if_compile_mode,
)


def test_hpu_multilevel_noncontiguous_views():
    def fn(a):
        b = a[::2]
        c = torch.add(b, 1.0)
        d = b.view(-1)
        return c, d

    # CPU
    x = torch.randn([10])
    hx = x.to("hpu")

    result1, result2 = fn(x)

    # HPU
    compiled_fn = compile_function_if_compile_mode(fn)

    hresult1, hresult2 = compiled_fn(hx)
    assert torch.allclose(result1, hresult1.cpu(), atol=0.001, rtol=0.001)
    assert torch.allclose(result2, hresult2.cpu(), atol=0.001, rtol=0.001)


def test_hpu_multilevel_noncontiguous_views_inplace():
    def fn(a):
        b = a[::2]
        b.mul_(2.0)
        d = b.view(-1)
        return b, d

    # CPU
    x = torch.randn([10])
    hx = x.to("hpu")

    result1, result2 = fn(x)

    # HPU
    compiled_fn = compile_function_if_compile_mode(fn)

    hresult1, hresult2 = compiled_fn(hx)
    assert torch.allclose(result1, hresult1.cpu(), atol=0.001, rtol=0.001)
    assert torch.allclose(result2, hresult2.cpu(), atol=0.001, rtol=0.001)


def test_hpu_multilevel_noncontiguous_views2():
    def fn(x):
        a = x.t()
        b = a[:, ::2]
        c = torch.sum(b)
        d = b.reshape(-1)
        return c, d

    # CPU
    x = torch.randn([5, 10])
    hx = x.to("hpu")

    result1, result2 = fn(x)

    # HPU
    compiled_fn = compile_function_if_compile_mode(fn)

    hresult1, hresult2 = compiled_fn(hx)
    hresult1_cpu = hresult1.cpu()
    assert torch.allclose(result1, hresult1_cpu, atol=0.001, rtol=0.001)
    assert torch.allclose(result2, hresult2.cpu(), atol=0.001, rtol=0.001)


def test_hpu_multilevel_views_inplace():
    def fn(a):
        b = a[::2]
        b.mul_(2.0)
        d = b.view(-1)
        d.add_(2.0)
        return d[:]

    # CPU
    x = torch.randn([10])
    hx = x.to("hpu")

    res = fn(x)

    # HPU
    compiled_fn = compile_function_if_compile_mode(fn)

    hres = compiled_fn(hx)
    assert torch.allclose(res, hres.cpu(), atol=0.001, rtol=0.001)


def test_hpu_leaf_views_test():
    def fn(x, y, z):
        hx = x.to("hpu")
        hy = y.to("hpu")
        hz = z.to("hpu")

        tmp00 = F.relu(hx)
        tmp01 = hx + hy
        tmp02 = hy + hz
        tmp10 = tmp00.t()
        tmp11 = tmp01.t()
        tmp12 = tmp01 + tmp02

        tmp20 = tmp10.t()
        tmp21 = tmp11.t()
        tmp22 = tmp11 + tmp12

        return tmp20.to("cpu"), tmp21.to("cpu"), tmp22.to("cpu")

    compiled_fn = compile_function_if_compile_mode(fn)

    x = torch.randn([5, 5])
    y = torch.randn([5, 5])
    z = torch.randn([5, 5])

    res0, res1, res2 = fn(x, y, z)

    hres0, hres1, hres2 = compiled_fn(x, y, z)

    assert torch.allclose(res0, hres0)
    assert torch.allclose(res1, hres1)
    assert torch.allclose(res2, hres2)


def test_hpu_eagerize_split_getitem():
    def fn(a):
        b = a.split(2)
        return b[0]

    # CPU
    x = torch.randn([10, 10])
    hx = x.to("hpu")

    res = fn(x)

    # HPU
    compiled_fn = compile_function_if_compile_mode(fn)

    hres = compiled_fn(hx)
    assert torch.allclose(res, hres.cpu(), atol=0.001, rtol=0.001)


def test_hpu_t_with_1D_input():
    def fn(a):
        b = a.t()
        b.add_(1.0)
        d = b.view(-1)
        d.add_(2.0)
        return d[:]

    # CPU
    x = torch.randn([10])
    hx = x.to("hpu")

    res = fn(x)

    # HPU
    compiled_fn = compile_function_if_compile_mode(fn)

    hres = compiled_fn(hx)
    assert torch.allclose(res, hres.cpu(), atol=0.001, rtol=0.001)


def test_hpu_multilevel_view_dtype():
    def fn(a):
        a = a.view(torch.float)
        return a.view(-1)

    x = torch.randn(8)
    y = x.view(torch.bool)
    res_ref = fn(y)

    y_hpu = y.to("hpu")
    compiled_fn = compile_function_if_compile_mode(fn)
    res_hpu = compiled_fn(y_hpu)

    assert torch.allclose(res_ref, res_hpu.cpu(), atol=0.001, rtol=0.001)


@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16, torch.int16, torch.int8])
def test_hpu_view_dtype(out_dtype):
    def fn(a):
        b = a.to(torch.bfloat16)
        return b.view(out_dtype)

    x = torch.arange(8, dtype=torch.float32)

    res_ref = fn(x)

    compiled_fn = compile_function_if_compile_mode(fn)
    res_hpu = compiled_fn(x.to("hpu"))

    assert res_ref.dtype == res_hpu.dtype
    assert torch.allclose(res_ref, res_hpu.cpu(), atol=0.001, rtol=0.001)


def fn(a):
    b = a.t()
    c = b.mul(1.0)
    return c


def fn2(a):
    b = a.t()
    b.mul_(1.0)
    return b


def fn3(a):
    b = a.t()
    c = b.mul(1.0)
    return c.t()


def fn4(a):
    b = a.t()
    b.mul_(1.0)
    return b.t()


def fn5(a):
    b = torch.as_strided(a, (3, 2), (1, 3), 0)
    c = b.mul(1.0)
    return c


def fn6(a):
    b = torch.as_strided(a, (3, 2), (1, 3), 0)
    c = b.mul(1.0)
    return c


def fn7(a):
    b = a.transpose(0, 1)
    c = b.mul(1.0)
    return c


def fn8(a):
    b = a.transpose(0, 1)
    c = b.mul(1.0)
    return c.transpose(0, 1)


def fn9(a):
    b = a.transpose(0, 1)
    c = b.mul(1.0)
    d = c.transpose(0, 1)
    e = d.mul(1.0)
    return e


def fn10(a):
    b = a.transpose(0, 1)
    c = b.transpose(0, 1)
    d = c.mul(1.0)
    return d


def fn12(a):
    b = a.permute((1, 0))
    c = b.mul(1.0)
    return c


def fn13(a):
    b = a.permute((1, 0))
    c = b.permute((0, 1))
    d = c.mul(1.0)
    return d


@pytest.mark.parametrize("func", [fn, fn2, fn3, fn4, fn5, fn6, fn7, fn8, fn9, fn10, fn12, fn13])
def test_hpu_non_contiguous_outputs(func):
    import habana_frameworks.torch.core as htcore  # noqa

    def inner_compiler(fx_module: torch.fx.GraphModule, example_inputs):
        from functorch.compile import make_boxed_func

        return make_boxed_func(fx_module.forward)

    from torch._dynamo.backends.common import aot_autograd

    aot_backend = aot_autograd(fw_compiler=inner_compiler)

    compiled_func_hpu = compile_function_if_compile_mode(func)
    compiled_func_cpu = torch.compile(func, backend=aot_backend)

    x = torch.randn([2, 3])
    hx = x.to("hpu")

    res_eager_cpu = func(x)
    res_eager_cpu2 = compiled_func_cpu(x)
    res_eager_hpu = compiled_func_hpu(hx)

    assert torch.allclose(res_eager_cpu, res_eager_cpu2, atol=0.001, rtol=0.001)
    assert torch.allclose(res_eager_cpu, res_eager_hpu.cpu(), atol=0.001, rtol=0.001)
    assert res_eager_cpu.size() == res_eager_hpu.size()


def fn_multi(a):
    b = a.t()
    c = b.mul(1.0)
    return c, c.t()


def fn_multi2(a):
    b = a.t()
    c = b.mul(1.0)
    d = c.mul(2.0)
    return d, c, c.t()


def fn_multi3(a):
    b = a.t()
    c = b.mul(1.0)
    return b, c.t()


def fn_multi4(a):
    b = a.t()
    c = b.mul(1.0)
    z1 = c.t()
    z2 = z1.t()
    return z1, z2


@pytest.mark.parametrize("func", [fn_multi, fn_multi2, fn_multi3, fn_multi4])
def test_hpu_non_contiguous_more_outputs(func):
    import habana_frameworks.torch.core as htcore  # noqa

    def inner_compiler(fx_module: torch.fx.GraphModule, example_inputs):
        from functorch.compile import make_boxed_func

        return make_boxed_func(fx_module.forward)

    from torch._dynamo.backends.common import aot_autograd

    aot_backend = aot_autograd(fw_compiler=inner_compiler)

    compiled_func_hpu = compile_function_if_compile_mode(func)
    compiled_func_cpu = torch.compile(func, backend=aot_backend)

    x = torch.randn([2, 3])
    hx = x.to("hpu")

    res_eager_cpu = func(x)
    res_eager_cpu2 = compiled_func_cpu(x)
    res_eager_hpu = compiled_func_hpu(hx)

    for i in range(len(res_eager_cpu)):
        assert torch.allclose(res_eager_cpu[i], res_eager_cpu2[i], atol=0.001, rtol=0.001)
        assert torch.allclose(res_eager_cpu[i], res_eager_hpu[i].cpu(), atol=0.001, rtol=0.001)
        assert res_eager_cpu[i].size() == res_eager_hpu[i].size()


# add cases for SW-172609
@pytest.mark.parametrize("shape", [(5,), (1, 2)])
@pytest.mark.parametrize("dtype", [torch.float, torch.bfloat16, torch.int32])
def test_t_compilation(shape, dtype):
    def fn(input):
        input = torch.ops.aten.t(input)
        return input.add(0)

    torch._dynamo.reset()
    cpu_input = (
        torch.randn(shape, dtype=dtype)
        if dtype.is_floating_point
        else torch.randint(low=-128, high=127, size=shape, dtype=dtype)
    )
    hpu_input = cpu_input.to("hpu")
    hpu_compiled_fn = compile_function_if_compile_mode(fn)

    cpu_output = fn(cpu_input)
    hpu_output = hpu_compiled_fn(hpu_input)

    assert torch.allclose(hpu_output.cpu(), cpu_output, atol=0.001, rtol=0.001)


@pytest.mark.parametrize("shape", [(5,), (3, 2)])
@pytest.mark.parametrize("dtype", [torch.float, torch.bfloat16])
def test_inplace_add_with_view_inputs_keepinputmutations(shape, dtype):
    def fn(input):
        input = input.t()
        return input.add_(3)

    torch._dynamo.reset()
    cpu_input = (
        torch.randn(shape, dtype=dtype)
        if dtype.is_floating_point
        else torch.randint(low=-128, high=127, size=shape, dtype=dtype)
    )
    hpu_input = cpu_input.to("hpu")
    hpu_compiled_fn = compile_function_if_compile_mode(fn, options={"keep_input_mutations": True})

    cpu_output = fn(cpu_input)
    hpu_output = hpu_compiled_fn(hpu_input)

    assert torch.allclose(hpu_output.cpu(), cpu_output, atol=0.001, rtol=0.001)


def test_output_alias_of_intermidate_base_tensor():
    input_shape = [1, 8, 8]

    def raw_function(x):
        y = torch.nn.AvgPool1d(
            kernel_size=[5],
            stride=[5],
            padding=0,
            ceil_mode=False,
            count_include_pad=True,
        )(x)
        return y

    compiled_fn = compile_function_if_compile_mode(raw_function)

    a = torch.randn(input_shape, dtype=torch.bfloat16, requires_grad=True)

    result_ref = raw_function(a)

    a_h = a.to("hpu")
    result_hpu = compiled_fn(a_h)
    assert torch.allclose(result_hpu.to("cpu"), result_ref, atol=0.001, rtol=0.001)


def test_leaf_views_post_fx_partitions():
    """
    In this example, the "unsafe_index" gets executed eagerly causing a fx
    graph break. Beacuse of which, the "view" becomes a leaf node in the first
    submodule created during the front end partition passes,
    leading to incorrect final results.
    """

    def raw_function(t1, t2):
        mul = torch.ops.aten.mul.Tensor(t2, 0.5)
        view = torch.ops.aten.view.default(mul, [4])  # <-- becomes leaf node
        to_copy = torch.ops.aten._to_copy.default(view, dtype=torch.int64)
        unsafe_index = torch.ops.aten._unsafe_index.Tensor(t1, [None, None, to_copy])
        sub = torch.ops.aten.sub.Tensor(view, to_copy)
        add = torch.ops.aten.add.Tensor(unsafe_index, sub)
        return add

    t1 = torch.tensor([[[1, 2]]], dtype=torch.float32)
    t2 = torch.arange(start=0, end=4, dtype=torch.float32, layout=torch.strided, pin_memory=False)

    # cpu
    ref_out = raw_function(t1, t2)

    # hpu
    hpu_model = compile_function_if_compile_mode(raw_function, options={"use_eager_fallback": True})
    hpu_out = hpu_model(t1.to("hpu"), t2.to("hpu"))

    assert torch.allclose(hpu_out.to("cpu"), ref_out, atol=0.001, rtol=0.001)


def test_leaf_unsqueeze_post_partition():
    """
    In this test, the "unsafe_index" gets executed eagerly causing
    a graph break. The "unsqueeze" becomes a leaf node in the first
    submodule and returned for used by the second submodule.
    """

    def fn(input):
        x = input * 3
        # unsqueeze becomes a leaf node and returns from the first module.
        y = torch.ops.aten.unsqueeze(input, 0)
        z = y / 3
        idx = torch.arange(64, device=input.device).to(torch.int64)
        v = torch.ops.aten._unsafe_index(z, [None, idx])
        w = y + v
        return w

    compiled_fn = compile_function_if_compile_mode(fn, options={"use_eager_fallback": True})

    t = torch.rand(64, dtype=torch.float32)

    # cpu
    ref_out = fn(t)

    # hpu
    hpu_out = compiled_fn(t.to("hpu"))

    assert torch.allclose(hpu_out.to("cpu"), ref_out, atol=0.001, rtol=0.001)


def test_leaf_slice_post_partition():
    """
    In this test, the "unsafe_index" gets executed eagerly causing
    a graph break. The "slice" becomes a leaf node in the first
    submodule and returned for used by the second submodule.
    """

    def fn(input):
        x = input * 3
        # slice becomes a leaf node and returns from the first module.
        y = x[0:64]
        z = y / 3
        idx = torch.arange(64, device=input.device).to(torch.int64)
        v = torch.ops.aten._unsafe_index(z, [idx])
        w = y + v
        return w

    compiled_fn = compile_function_if_compile_mode(fn, options={"use_eager_fallback": True})

    t = torch.rand(128, dtype=torch.float32)

    # cpu
    ref_out = fn(t)

    # hpu
    hpu_out = compiled_fn(t.to("hpu"))

    assert torch.allclose(hpu_out.to("cpu"), ref_out, atol=0.001, rtol=0.001)


@pytest.mark.skipif(is_pytorch_older_than("2.14"), reason="Leaf view graph outputs are exempted since torch 2.14")
@pytest.mark.parametrize("attr", ["T", "mT", "H", "mH"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int32, torch.int64])
def test_view_attr_graph_output_no_eager_fallback(attr, dtype):
    """
    Since torch 2.14 dynamo traces view attributes (e.g. x.T) as aten ops, so the
    view of the input is returned straight from the graph. Its intentional
    eagerization as a leaf view must not be reported as an eager fallback.
    """

    def fn(x):
        return getattr(x, attr)

    compiled_fn = compile_function_if_compile_mode(fn, options={"use_eager_fallback": False})

    t = torch.arange(6).reshape(2, 3).to(dtype)

    # cpu
    ref_out = fn(t)

    # hpu
    hpu_out = compiled_fn(t.to("hpu"))

    assert hpu_out.shape == ref_out.shape
    assert hpu_out.stride() == ref_out.stride()
    assert torch.equal(hpu_out.to("cpu"), ref_out)


@pytest.mark.skipif(is_pytorch_older_than("2.14"), reason="Leaf view graph outputs are exempted since torch 2.14")
@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x.mT.unsqueeze(0),
        lambda x: x.permute(2, 0, 1)[0],
        lambda x: x.permute(2, 0, 1).split(2)[0],
    ],
    ids=["mT_unsqueeze", "permute_select", "permute_split_getitem"],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_view_chain_graph_output_no_eager_fallback(fn, dtype):
    """
    A chain of views of the input returned from the graph is eagerized as a whole,
    so a view in the middle of the chain that requires a fallback (e.g. int64 permute)
    must not be reported as an eager fallback either.
    """
    compiled_fn = compile_function_if_compile_mode(fn, options={"use_eager_fallback": False})

    t = torch.arange(24).reshape(2, 3, 4).to(dtype)

    # cpu
    ref_out = fn(t)

    # hpu
    hpu_out = compiled_fn(t.to("hpu"))

    assert hpu_out.shape == ref_out.shape
    assert hpu_out.stride() == ref_out.stride()
    assert torch.equal(hpu_out.to("cpu"), ref_out)


@pytest.mark.skipif(
    not bc.get_pt_hpu_use_jit_fork(), reason="Those tests should only be executed when PT_HPU_USE_JIT_FORK == True"
)
@pytest.mark.parametrize("shape", [(4,), (4, 8)])
@pytest.mark.parametrize("dtype", [torch.float, torch.bfloat16, torch.float16, torch.uint8])
def test_view_dtype(shape, dtype):
    def fn(x):
        x = x.view(torch.float16).float()
        return x

    # CPU
    x = torch.randint(128, shape, dtype=dtype)
    hx = x.to("hpu")
    res = fn(x)

    # HPU
    compiled_fn = compile_function_if_compile_mode(fn)
    hres = compiled_fn(hx)

    assert torch.allclose(hres.cpu(), res, atol=0.001, rtol=0.001)


@pytest.mark.skipif(is_pytorch_older_than("2.14"), reason="Leaf view graph outputs are exempted since torch 2.14")
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_multiple_view_chains_graph_output_no_eager_fallback(dtype):
    """
    Several independent view chains returned from the graph may be fused and batched into
    a single batch_as_strided node, which must keep the eager fallback exemption.
    """

    def fn(x, y):
        # Chains start from computed (HPU cluster) tensors so that they get fused into as_strided and batched.
        a = x + 1
        b = y * 2
        return a.permute(2, 0, 1)[0], b.permute(2, 0, 1)[1], a.mT.unsqueeze(0)

    compiled_fn = compile_function_if_compile_mode(fn, options={"use_eager_fallback": False})

    x = torch.arange(24).reshape(2, 3, 4).to(dtype)
    y = (torch.arange(24).reshape(2, 3, 4) + 1).to(dtype)

    ref_outs = fn(x, y)
    hpu_outs = compiled_fn(x.to("hpu"), y.to("hpu"))

    for hpu_out, ref_out in zip(hpu_outs, ref_outs, strict=True):
        assert hpu_out.shape == ref_out.shape
        assert hpu_out.stride() == ref_out.stride()
        assert torch.equal(hpu_out.to("cpu"), ref_out)
