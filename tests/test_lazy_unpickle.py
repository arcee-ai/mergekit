import pytest
import torch

from mergekit.io import LazyTensorLoader


class TestLazyUnpickle:
    def test_lazy_unpickle(self, tmp_path):
        data = {
            "a": torch.tensor([1, 2, 3]),
            "b": torch.tensor([4, 5, 6]),
        }
        path = tmp_path / "pytorch_model.bin"
        torch.save(data, path)
        loader = LazyTensorLoader.from_disk(tmp_path)
        for name in data:
            assert name in loader.index.tensor_paths
            tensor = loader.get_tensor(name)
            assert torch.equal(tensor, data[name])

    @pytest.mark.parametrize(
        "dtype", [torch.bool, torch.float16, torch.bfloat16, torch.int8, torch.int64]
    )
    def test_lazy_unpickle_dtypes(self, tmp_path, dtype):
        # A tensor after the first one checks that the byte offset is right too.
        data = {
            "a": torch.ones(2, 3).to(dtype),
            "b": (torch.arange(6).reshape(2, 3) % 2).to(dtype),
        }
        torch.save(data, tmp_path / "pytorch_model.bin")
        loader = LazyTensorLoader.from_disk(tmp_path)
        for name, expected in data.items():
            tensor = loader.get_tensor(name)
            assert tensor.dtype == dtype
            assert torch.equal(tensor, expected)

    def test_lazy_unpickle_scalar_tensor(self, tmp_path):
        data = {
            "scalar_float": torch.tensor(1.0),
            "scalar_int": torch.tensor(42, dtype=torch.int64),
            "scalar_bool": torch.tensor(True),
            "vec": torch.tensor([1.0, 2.0]),
        }
        torch.save(data, tmp_path / "pytorch_model.bin")
        loader = LazyTensorLoader.from_disk(tmp_path)
        for name, expected in data.items():
            tensor = loader.get_tensor(name)
            assert tensor.shape == expected.shape
            assert tensor.dtype == expected.dtype
            assert torch.equal(tensor, expected)
