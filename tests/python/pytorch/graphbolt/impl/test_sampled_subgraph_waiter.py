import importlib.util
import os
import sys
import types
from unittest.mock import MagicMock

import numpy as np


def _load_sampled_subgraph_module():
    try:
        import dgl.graphbolt.sampled_subgraph as mod

        return mod, False
    except ImportError:
        repo_root = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__), "..", "..", "..", "..", ".."
            )
        )
        gb_dir = os.path.join(repo_root, "python", "dgl", "graphbolt")

        class _FakeTensor:
            def __init__(self, data):
                self.data = np.asarray(data)

            def __getitem__(self, idx):
                if isinstance(idx, _FakeTensor):
                    idx = idx.data
                return _FakeTensor(self.data[idx])

            def __eq__(self, other):
                if isinstance(other, _FakeTensor):
                    return np.array_equal(self.data, other.data)
                return False

        class _FakeCSC:
            def __init__(self, indptr, indices):
                self.indptr = indptr
                self.indices = indices

        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = _FakeTensor
        torch_mod.device = object
        torch_mod.searchsorted = lambda seq, vals: _FakeTensor(
            np.searchsorted(seq.data, vals.data)
        )

        pkg_dgl = types.ModuleType("dgl")
        pkg_gb = types.ModuleType("dgl.graphbolt")
        pkg_gb.__path__ = [gb_dir]
        base_mod = types.ModuleType("dgl.graphbolt.base")
        base_mod.apply_to = lambda *a, **kw: None
        base_mod.CSCFormatBase = _FakeCSC
        base_mod.etype_str_to_tuple = lambda s: tuple(s.split(":"))
        base_mod.expand_indptr = lambda *a, **kw: None
        base_mod.is_object_pinned = lambda *a, **kw: False
        base_mod.isin = lambda *a, **kw: None

        iu_mod = types.ModuleType("dgl.graphbolt.internal_utils")
        iu_mod.recursive_apply = lambda *a, **kw: None

        stubs = {
            "torch": torch_mod,
            "dgl": pkg_dgl,
            "dgl.graphbolt": pkg_gb,
            "dgl.graphbolt.base": base_mod,
            "dgl.graphbolt.internal_utils": iu_mod,
        }
        saved = {k: sys.modules.get(k) for k in stubs}
        sys.modules.update(stubs)
        try:
            spec = importlib.util.spec_from_file_location(
                "dgl.graphbolt.sampled_subgraph",
                os.path.join(gb_dir, "sampled_subgraph.py"),
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod, True
        finally:
            for k, old in saved.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old


def test_exclude_edges_waiter_hetero_with_none_etype():
    mod, is_stub = _load_sampled_subgraph_module()
    if is_stub:
        tensor_cls = mod.torch.Tensor
        csc_cls = mod.CSCFormatBase
    else:
        import dgl.graphbolt as gb
        import torch

        tensor_cls = torch.tensor
        csc_cls = gb.CSCFormatBase

    class _FakeSubgraph:
        def __init__(
            self,
            sampled_csc,
            original_column_node_ids,
            original_row_node_ids,
            original_edge_ids,
        ):
            self.sampled_csc = sampled_csc
            self.original_column_node_ids = original_column_node_ids
            self.original_row_node_ids = original_row_node_ids
            self.original_edge_ids = original_edge_ids

    sampled_csc = {
        "A:r1:B": csc_cls(
            indptr=tensor_cls([0, 1, 2]),
            indices=tensor_cls([0, 1]),
        ),
        "A:r2:B": csc_cls(
            indptr=tensor_cls([0, 1, 2]),
            indices=tensor_cls([2, 3]),
        ),
    }
    original_edge_ids = {
        "A:r1:B": tensor_cls([10, 11]),
        "A:r2:B": tensor_cls([20, 21]),
    }
    subgraph = _FakeSubgraph(sampled_csc, None, None, original_edge_ids)

    future = MagicMock()
    future.wait.return_value = tensor_cls([1])
    index = {"A:r1:B": future, "A:r2:B": None}

    waiter = mod._ExcludeEdgesWaiter(subgraph, index)
    result = waiter.wait()

    future.wait.assert_called_once()
    assert result.sampled_csc["A:r2:B"] is sampled_csc["A:r2:B"]
    assert result.original_edge_ids["A:r2:B"] is original_edge_ids["A:r2:B"]
    if is_stub:
        assert np.array_equal(result.sampled_csc["A:r1:B"].indices.data, [1])
        assert np.array_equal(result.original_edge_ids["A:r1:B"].data, [11])
    else:
        import torch

        assert torch.equal(
            result.sampled_csc["A:r1:B"].indices, torch.tensor([1])
        )
        assert torch.equal(
            result.original_edge_ids["A:r1:B"], torch.tensor([11])
        )
