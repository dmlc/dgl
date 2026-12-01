import importlib.util
import json
import os
import sys
import tempfile
import types

import numpy as np


def _load_tools_modules():
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..")
    )
    tools_dir = os.path.join(repo_root, "tools")
    part_dir = os.path.join(tools_dir, "partition_algo")

    for p in (tools_dir, part_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    try:
        import chunk_graph as cg_mod
        import dgl
        import random_partition as rp_mod
        import torch

        return cg_mod, rp_mod, dgl, torch, False
    except ImportError:

        class _FakeTensor:
            def __init__(self, arr):
                self._arr = np.asarray(arr)

            def numpy(self):
                return self._arr

        dgl_mod = types.ModuleType("dgl")
        dgl_mod.DGLError = RuntimeError

        torch_mod = types.ModuleType("torch")
        torch_mod.stack = lambda seq, dim=0: _FakeTensor(
            np.stack([np.asarray(x) for x in seq], axis=dim)
        )

        stubs = {"dgl": dgl_mod, "torch": torch_mod}
        saved = {k: sys.modules.get(k) for k in stubs}
        sys.modules.update(stubs)
        try:
            cg_spec = importlib.util.spec_from_file_location(
                "chunk_graph", os.path.join(tools_dir, "chunk_graph.py")
            )
            cg_mod = importlib.util.module_from_spec(cg_spec)
            cg_spec.loader.exec_module(cg_mod)

            rp_spec = importlib.util.spec_from_file_location(
                "random_partition",
                os.path.join(part_dir, "random_partition.py"),
            )
            rp_mod = importlib.util.module_from_spec(rp_spec)
            rp_spec.loader.exec_module(rp_mod)

            return cg_mod, rp_mod, dgl_mod, torch_mod, True
        finally:
            for k, old in saved.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old


def test_chunk_graph_metadata_contains_per_type_counts(monkeypatch):
    cg_mod, rp_mod, dgl_mod, torch_mod, is_stub = _load_tools_modules()

    if os.name == "nt":
        orig_get_parser = cg_mod.array_readwriter.get_array_parser

        def _win_safe_parser(**fmt_meta):
            parser = orig_get_parser(**fmt_meta)
            orig_write = parser.write

            def _safe_write(path, arr):
                if ":" in os.path.basename(path):
                    return None
                return orig_write(path, arr)

            parser.write = _safe_write
            return parser

        monkeypatch.setattr(
            cg_mod.array_readwriter, "get_array_parser", _win_safe_parser
        )

    if is_stub:

        class _FakeHeteroGraph:
            ntypes = ["author", "paper"]
            canonical_etypes = [
                ("author", "writes", "paper"),
                ("paper", "cites", "paper"),
            ]
            etypes = ["writes", "cites"]

            def __init__(self):
                self._num_nodes = {"author": 4, "paper": 5}
                self._edges = {
                    ("author", "writes", "paper"): (
                        np.array([0, 1, 2, 3]),
                        np.array([0, 1, 2, 3]),
                    ),
                    ("paper", "cites", "paper"): (
                        np.array([0, 1]),
                        np.array([2, 3]),
                    ),
                }

            def num_nodes(self, ntype):
                return self._num_nodes[ntype]

            def num_edges(self, etype):
                return len(self._edges[etype][0])

            def to_canonical_etype(self, etype):
                for c_etype in self.canonical_etypes:
                    if etype == c_etype or etype == c_etype[1]:
                        return c_etype
                raise KeyError(etype)

            def edges(self, etype):
                return self._edges[etype]

        g = _FakeHeteroGraph()
    else:
        g = dgl_mod.heterograph(
            {
                ("author", "writes", "paper"): (
                    torch_mod.tensor([0, 1, 2, 3]),
                    torch_mod.tensor([0, 1, 2, 3]),
                ),
                ("paper", "cites", "paper"): (
                    torch_mod.tensor([0, 1]),
                    torch_mod.tensor([2, 3]),
                ),
            },
            num_nodes_dict={"author": 4, "paper": 5},
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        feat_path = os.path.join(tmpdir, "paper_feat.npy")
        np.save(feat_path, np.zeros((5, 2), dtype=np.float32))
        out_dir = os.path.join(tmpdir, "chunked")
        part_dir = os.path.join(tmpdir, "parts")

        cg_mod.chunk_graph(
            g,
            "test_mag",
            {"paper": {"feat": feat_path}},
            {},
            2,
            out_dir,
        )

        with open(os.path.join(out_dir, "metadata.json")) as f:
            metadata = json.load(f)

        assert metadata["num_nodes_per_type"] == [4, 5]
        assert metadata["num_edges_per_type"] == [4, 2]

        rp_mod.random_partition(metadata, 2, part_dir)
        assert os.path.isfile(os.path.join(part_dir, "author.txt"))
        assert os.path.isfile(os.path.join(part_dir, "paper.txt"))
