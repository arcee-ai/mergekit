import torch

from mergekit.architecture import WeightInfo
from mergekit.scripts.extract_lora import TaskVectorDecompositionTask


def decompose(task_vector, **kwargs):
    task = TaskVectorDecompositionTask.model_construct(
        weight_info=WeightInfo(name="model.layers.0.mlp.up_proj.weight"),
        input_task=None,
        max_rank=8,
        distribute_scale=True,
        transpose=False,
        **kwargs,
    )
    return task.execute(task_vector)


def test_sv_epsilon_keeps_rank_positive_for_unchanged_weight():
    weight_a, weight_b = decompose(torch.zeros(16, 32), sv_epsilon=1e-6)
    assert weight_a.shape == (1, 32)
    assert weight_b.shape == (16, 1)
    torch.testing.assert_close(weight_b @ weight_a, torch.zeros(16, 32))


def test_sv_epsilon_zeroes_update_below_threshold():
    task_vector = torch.diag(torch.tensor([1e-8, 0.0, 0.0, 0.0]))
    weight_a, weight_b = decompose(task_vector, sv_epsilon=1e-6)
    assert weight_a.shape == (1, 4)
    torch.testing.assert_close(weight_b @ weight_a, torch.zeros(4, 4), atol=0, rtol=0)


def test_sv_epsilon_drops_small_singular_values():
    task_vector = torch.diag(torch.tensor([3.0, 2.0, 1e-8, 0.0]))
    weight_a, weight_b = decompose(task_vector, sv_epsilon=1e-6)
    assert weight_a.shape == (2, 4)
    torch.testing.assert_close(weight_b @ weight_a, task_vector, atol=1e-6, rtol=0)
