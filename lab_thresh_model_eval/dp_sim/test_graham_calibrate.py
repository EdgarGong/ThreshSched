import importlib.util
import sys
import types
import unittest
from pathlib import Path


class FakeSeries(list):
    def __ge__(self, other):
        return [v >= other for v in self]


class FakeFrame:
    def __init__(self, rows):
        self.rows = rows
        self.columns = set(rows[0]) if rows else set()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        if isinstance(key, str):
            return FakeSeries([row[key] for row in self.rows])
        if isinstance(key, list):
            return FakeFrame([row for row, keep in zip(self.rows, key) if keep])
        raise TypeError(key)

    def reset_index(self, drop=False):
        return self


def load_graham_calibrate():
    for name in [
        "numpy",
        "pandas",
        "torch",
        "flashinfer",
        "flashinfer.testing",
        "flashinfer.testing.utils",
    ]:
        sys.modules.pop(name, None)

    numpy = types.ModuleType("numpy")
    numpy.ndarray = object
    pandas = types.ModuleType("pandas")
    pandas.DataFrame = object
    torch = types.ModuleType("torch")
    torch.bfloat16 = object()
    flashinfer = types.ModuleType("flashinfer")
    flashinfer.testing = types.ModuleType("flashinfer.testing")
    flashinfer.testing.utils = types.ModuleType("flashinfer.testing.utils")
    flashinfer.testing.utils.bench_gpu_time = lambda *args, **kwargs: None

    sys.modules["numpy"] = numpy
    sys.modules["pandas"] = pandas
    sys.modules["torch"] = torch
    sys.modules["flashinfer"] = flashinfer
    sys.modules["flashinfer.testing"] = flashinfer.testing
    sys.modules["flashinfer.testing.utils"] = flashinfer.testing.utils

    path = Path(__file__).with_name("graham_calibrate.py")
    spec = importlib.util.spec_from_file_location("graham_calibrate_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MinBatchSizeFilterTest(unittest.TestCase):
    def test_filter_min_bs_keeps_only_rows_at_or_above_threshold(self):
        module = load_graham_calibrate()
        df = FakeFrame([
            {"BS": 1, "T": 0.01},
            {"BS": 39, "T": 0.02},
            {"BS": 40, "T": 0.03},
            {"BS": 52, "T": 0.04},
        ])

        filtered = module.filter_min_bs(df, min_bs=40, dataset_name="train")

        self.assertEqual([row["BS"] for row in filtered.rows], [40, 52])

    def test_filter_min_bs_can_be_disabled_with_zero(self):
        module = load_graham_calibrate()
        df = FakeFrame([{"BS": 1, "T": 0.01}])

        filtered = module.filter_min_bs(df, min_bs=0, dataset_name="train")

        self.assertIs(filtered, df)

    def test_filter_min_bs_rejects_empty_result(self):
        module = load_graham_calibrate()
        df = FakeFrame([
            {"BS": 1, "T": 0.01},
            {"BS": 39, "T": 0.02},
        ])

        with self.assertRaisesRegex(ValueError, "BS >= 40"):
            module.filter_min_bs(df, min_bs=40, dataset_name="train")


if __name__ == "__main__":
    unittest.main()
