import importlib.util
import os
import sys
import types

import numpy as np


def _load_sparse_emb_module():
    try:
        import dgl.nn.pytorch.sparse_emb as mod
        import torch as th

        return mod, th, False
    except ImportError:
        repo_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
        )
        nn_dir = os.path.join(repo_root, "python", "dgl", "nn", "pytorch")

        class _FakeDevice:
            def __init__(self, dev):
                self.type = (
                    dev.type if isinstance(dev, _FakeDevice) else str(dev)
                )

            def __eq__(self, other):
                return (
                    isinstance(other, _FakeDevice) and self.type == other.type
                )

        class _FakeTensor:
            def __init__(self, arr):
                self.arr = np.array(arr, dtype=np.float32)

            def __getitem__(self, key):
                return self.arr[key]

            def __setitem__(self, key, val):
                if isinstance(val, _FakeTensor):
                    val = val.arr
                self.arr[key] = val

            def to(self, device):
                return self

        th_mod = types.ModuleType("torch")
        th_mod.float32 = np.float32
        th_mod.device = _FakeDevice
        th_mod.distributed = types.SimpleNamespace(
            is_initialized=lambda: False,
            barrier=lambda: None,
        )

        f_mod = types.ModuleType("dgl.backend.pytorch")
        f_mod.context = lambda t: _FakeDevice("cpu")
        f_mod.copy_to = lambda t, ctx=None: t

        backend_mod = types.ModuleType("dgl.backend")
        backend_mod.pytorch = f_mod

        cuda_mod = types.ModuleType("dgl.cuda")
        cuda_mod.nccl = object()

        partition_mod = types.ModuleType("dgl.partition")
        partition_mod.NDArrayPartition = object

        utils_mod = types.ModuleType("dgl.utils")
        utils_mod.create_shared_mem_array = lambda name, shape, dtype: (
            _FakeTensor(np.zeros(shape, dtype=dtype))
        )
        utils_mod.get_shared_mem_array = lambda name, shape, dtype: None

        dgl_mod = types.ModuleType("dgl")
        dgl_mod.__path__ = [os.path.join(repo_root, "python", "dgl")]
        nn_pkg = types.ModuleType("dgl.nn")
        nn_pkg.__path__ = [os.path.join(repo_root, "python", "dgl", "nn")]
        nn_pt_pkg = types.ModuleType("dgl.nn.pytorch")
        nn_pt_pkg.__path__ = [nn_dir]

        stubs = {
            "torch": th_mod,
            "dgl": dgl_mod,
            "dgl.backend": backend_mod,
            "dgl.backend.pytorch": f_mod,
            "dgl.cuda": cuda_mod,
            "dgl.partition": partition_mod,
            "dgl.utils": utils_mod,
            "dgl.nn": nn_pkg,
            "dgl.nn.pytorch": nn_pt_pkg,
        }
        saved = {k: sys.modules.get(k) for k in stubs}
        sys.modules.update(stubs)
        try:
            spec = importlib.util.spec_from_file_location(
                "dgl.nn.pytorch.sparse_emb",
                os.path.join(nn_dir, "sparse_emb.py"),
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod, th_mod, True
        finally:
            for k, old in saved.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old


def test_node_embedding_all_set_embedding_cpu_uninitialized_dist():
    mod, th, is_stub = _load_sparse_emb_module()
    emb = mod.NodeEmbedding(3, 4, "test_cpu_set_emb", device=th.device("cpu"))
    assert emb.rank == -1

    if is_stub:
        expected = np.arange(12, dtype=np.float32).reshape(3, 4) + 1.0
        emb.all_set_embedding(expected)
        actual = emb.all_get_embedding()
        assert np.allclose(actual.arr, expected)
    else:
        expected = th.arange(12, dtype=th.float32).reshape(3, 4) + 1.0
        emb.all_set_embedding(expected)
        actual = emb.all_get_embedding()
        assert th.allclose(actual, expected)
