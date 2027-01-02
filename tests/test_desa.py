import pytest
import torch
from pydantic import ValidationError

from mergekit.merge_methods import merge_tensors


@pytest.mark.parametrize(
    "parameters,energy",
    [
        ({}, [4.0, 1.0]),
        ({"beta": 1.5}, [5 / 3, 10 / 3]),
        ({"beta": 1.5, "floor": [0.75, 0.0]}, [3.0, 2.0]),
        ({"beta": 1.0, "energy_preserve": False}, [1.0, 1.0]),
    ],
)
def test_desa_allocates_energy_by_expert(parameters, energy):
    # Each expert keeps one direction. With beta=1.5 the energies 4 and 1
    # are split in a 1:2 ratio, unless a 75% floor reserves 3 for the first.
    base = torch.ones(3, 3)
    first = base + torch.diag(torch.tensor([1.0, 0.0, 0.5]))
    second = base + torch.diag(torch.tensor([0.0, 1.0, 0.5]))
    result = merge_tensors(
        [first, base, second],
        "desa",
        base_index=1,
        parameters={"weight": [2.0, 1.0], "scaling_coefficient": 0.5, **parameters},
    )
    expected = torch.diag(torch.tensor([*energy, 0.0]).sqrt())
    torch.testing.assert_close(result, base + 0.5 * expected)


def test_desa_gates_overlapping_directions():
    # The orthogonalized left directions have alignment 3/sqrt(10) each.
    first = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    second = torch.tensor([[0.0, 0.6], [0.0, 0.8]])
    result = merge_tensors(
        [torch.zeros_like(first), first, second],
        "desa",
        base_index=0,
        parameters={"gate_p": 1.0, "energy_preserve": False},
    )
    torch.testing.assert_close(result, torch.tensor([[0.9, 0.3], [-0.3, 0.9]]))


def test_desa_preserves_shared_rank_one_update():
    expert = torch.diag(torch.tensor([2.0, 0.0]))
    result = merge_tensors(
        [torch.zeros_like(expert), expert, expert], "desa", base_index=0
    )
    torch.testing.assert_close(result, expert)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_desa_low_precision_preserves_shape_and_dtype(dtype):
    base = torch.zeros(2, 2, 1, dtype=dtype)
    first, second = base.clone(), base.clone()
    first[0, 0] = 2
    second[1, 1] = 1
    result = merge_tensors([base, first, second], "desa", base_index=0)
    torch.testing.assert_close(result, first + second)


@pytest.mark.parametrize("shape", [(), (3,), (1, 3)])
def test_desa_averages_weighted_deltas_when_directions_are_insufficient(shape):
    base = torch.ones(shape)
    result = merge_tensors(
        [base, base + 2, base - 1],
        "desa",
        base_index=0,
        parameters={"weight": [2.0, 1.0]},
    )
    torch.testing.assert_close(result, base + 1.5)


def test_desa_zero_updates_leave_base_unchanged():
    base = torch.ones(3, 3)
    result = merge_tensors(
        [base, base, base],
        "desa",
        base_index=0,
        parameters={"beta": 1.5, "floor": [0.75, 0.0]},
    )
    torch.testing.assert_close(result, base)


def test_desa_requires_base():
    with pytest.raises(ValueError, match="requires a base input"):
        merge_tensors([torch.ones(2)] * 2, "desa")


@pytest.mark.parametrize(
    "parameters", [{"floor": [0, -0.1]}, {"floor": [0, 1.1]}, {"gate_p": -1.0}]
)
def test_desa_rejects_invalid_parameters(parameters):
    with pytest.raises(ValidationError):
        merge_tensors([torch.ones(2)] * 3, "desa", base_index=0, parameters=parameters)
