import pytest
import torch

from mergekit.merge_methods import merge_tensors, numerics

LOW_PRECISION = [torch.float16, torch.bfloat16]
# Method, number of inputs, index of the base, parameters
CASES = [
    ("nuslerp", 2, None, {"weight": [0.3, 0.7]}),
    ("nuslerp", 3, 0, {"weight": {1: 0.3, 2: 0.7}}),
    ("nuslerp", 2, None, {"weight": [0.3, 0.7], "nuslerp_flatten": False}),
    (
        "nuslerp",
        2,
        None,
        {"weight": [0.3, 0.7], "nuslerp_flatten": False, "nuslerp_row_wise": True},
    ),
    ("multislerp", 2, None, {"weight": [0.3, 0.7]}),
    ("multislerp", 3, 0, {"weight": {1: 0.3, 2: 0.7}}),
    ("karcher", 3, None, {}),
    ("model_stock", 3, 0, {}),
    ("model_stock", 3, 0, {"filter_wise": True}),
]


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ]
)
def device(request):
    return request.param


def _similar_weights(count, shape, delta, dtype, device):
    """Weights at the scale of a language model's, `delta` apart from each other."""
    generator = torch.Generator().manual_seed(0)
    base = 0.02 * torch.randn(shape, generator=generator)
    shared = torch.randn(shape, generator=generator)
    tensors = [base]
    for _ in range(count - 1):
        own = torch.randn(shape, generator=generator)
        tensors.append(base + delta * (shared + own))
    return [tensor.to(device=device, dtype=dtype) for tensor in tensors]


@pytest.mark.parametrize("dtype", LOW_PRECISION)
@pytest.mark.parametrize("method,count,base_index,parameters", CASES)
@pytest.mark.parametrize(
    "shape,delta",
    [
        # Products of normalized elements underflow in float16
        ((2048, 2048), 2e-3),
        # Products of small changes underflow in float16
        ((64, 64), 5e-5),
    ],
)
def test_low_precision_matches_float32(
    device, dtype, method, count, base_index, parameters, shape, delta
):
    tensors = _similar_weights(count, shape, delta, dtype, device)
    kwargs = {"parameters": parameters, "base_index": base_index}
    result = merge_tensors(tensors, method, **kwargs)
    expected = merge_tensors([x.float() for x in tensors], method, **kwargs)
    assert result.dtype == dtype
    # Only the output is rounded
    eps = torch.finfo(dtype).eps
    torch.testing.assert_close(result.float(), expected, rtol=eps, atol=1e-7)


@pytest.mark.parametrize("method,count,base_index,parameters", CASES)
def test_chunks_do_not_change_values_or_gradients(
    monkeypatch, method, count, base_index, parameters
):
    generator = torch.Generator().manual_seed(1)
    tensors = [
        torch.randn(3, 5, generator=generator, dtype=torch.float64, requires_grad=True)
        for _ in range(count)
    ]

    def merge(*inputs):
        return merge_tensors(
            inputs, method, parameters=parameters, base_index=base_index
        )

    expected = merge(*tensors)
    monkeypatch.setattr(numerics, "_CHUNK_ELEMENTS", 4)
    assert len(numerics.last_dim_chunks(tensors[0].reshape(-1))) == 4
    torch.testing.assert_close(merge(*tensors), expected)
    assert torch.autograd.gradcheck(merge, tensors)


@pytest.mark.parametrize("shape", [(), (1,), (0,), (0, 4), (4, 0)])
@pytest.mark.parametrize("method,count,base_index,parameters", CASES)
def test_small_and_empty_shapes(method, count, base_index, parameters, shape):
    tensors = [torch.full(shape, 1.0 + index) for index in range(count)]
    result = merge_tensors(
        tensors, method, parameters=parameters, base_index=base_index
    )
    assert result.shape == shape
    assert result.isfinite().all()


def test_chunked_norm_is_accurate(device):
    x = torch.randn(1 << 22, generator=torch.Generator().manual_seed(0)).to(device)
    norm = numerics.chunked_norm(x[c] for c in numerics.last_dim_chunks(x))
    torch.testing.assert_close(
        norm.double(), x.double().norm()[None], rtol=1e-6, atol=0
    )

    zero = torch.zeros(4, device=device, requires_grad=True)
    numerics.chunked_norm([zero]).sum().backward()
    torch.testing.assert_close(zero.grad, torch.zeros_like(zero))
