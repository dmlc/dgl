import importlib.util
import os
import sys
import types
from unittest.mock import MagicMock


def _load_dist_dataloader_module():
    try:
        import dgl
        import dgl.distributed.dist_dataloader as mod

        return mod, dgl, False
    except ImportError:
        repo_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
        )
        dist_dir = os.path.join(repo_root, "python", "dgl", "distributed")

        dgl_mod = types.ModuleType("dgl")
        dgl_mod.__path__ = [os.path.join(repo_root, "python", "dgl")]
        dgl_mod.backend = MagicMock()
        dgl_mod.transforms = MagicMock()
        dgl_mod.utils = MagicMock()

        base_mod = types.ModuleType("dgl.base")
        base_mod.EID = "_E"
        base_mod.NID = "_N"

        convert_mod = types.ModuleType("dgl.convert")
        convert_mod.heterograph = MagicMock()

        dist_pkg = types.ModuleType("dgl.distributed")
        dist_pkg.__path__ = [dist_dir]

        dist_ctx_mod = types.ModuleType("dgl.distributed.dist_context")
        dist_ctx_mod.get_sampler_pool = MagicMock(return_value=None)

        stubs = {
            "dgl": dgl_mod,
            "dgl.backend": dgl_mod.backend,
            "dgl.transforms": dgl_mod.transforms,
            "dgl.utils": dgl_mod.utils,
            "dgl.base": base_mod,
            "dgl.convert": convert_mod,
            "dgl.distributed": dist_pkg,
            "dgl.distributed.dist_context": dist_ctx_mod,
        }
        saved = {k: sys.modules.get(k) for k in stubs}
        sys.modules.update(stubs)
        try:
            spec = importlib.util.spec_from_file_location(
                "dgl.distributed.dist_dataloader",
                os.path.join(dist_dir, "dist_dataloader.py"),
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod, dgl_mod, True
        finally:
            for k, old in saved.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old


def test_collator_add_edge_attribute_without_use_graphbolt():
    mod, dgl_mod, is_stub = _load_dist_dataloader_module()
    if is_stub:

        class _PlainGraph:
            etypes = ["_E"]
            ntypes = ["_N"]

        g = _PlainGraph()
    else:
        g = dgl_mod.graph(([0, 1], [1, 2]))

    assert not hasattr(g, "_use_graphbolt")

    sampler = types.SimpleNamespace(prob=None)
    collator = mod.EdgeCollator(g, [0, 1], sampler)
    assert collator.g is g

    mod.Collator.add_edge_attribute_to_graph(g, "prob", 1)


def test_collator_add_edge_attribute_dist_graph_with_use_graphbolt():
    mod, _, _ = _load_dist_dataloader_module()

    dist_gb = MagicMock()
    dist_gb._use_graphbolt = True
    mod.Collator.add_edge_attribute_to_graph(dist_gb, "prob", 0)
    dist_gb.add_edge_attribute.assert_called_once_with("prob", 0)

    dist_non_gb = MagicMock()
    dist_non_gb._use_graphbolt = False
    mod.Collator.add_edge_attribute_to_graph(dist_non_gb, "prob", 0)
    dist_non_gb.add_edge_attribute.assert_not_called()
