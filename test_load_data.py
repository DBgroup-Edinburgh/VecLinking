import sys
import types

import numpy as np


def _install_test_stubs():
    """Provide minimal stand-ins for optional dependencies used at import time."""
    def module(name):
        existing = sys.modules.get(name)
        if existing is not None:
            return existing
        created = types.ModuleType(name)
        sys.modules[name] = created
        return created

    module("pandas")

    loguru = module("loguru")

    class _Logger:
        def debug(self, *args, **kwargs):
            pass

        def info(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

        def error(self, *args, **kwargs):
            pass

    loguru.logger = _Logger()

    scipy = module("scipy")
    spatial = module("scipy.spatial")
    distance = module("scipy.spatial.distance")
    distance.cdist = lambda *args, **kwargs: None
    scipy.spatial = spatial
    spatial.distance = distance

    torch = module("torch")
    torch.Tensor = type("Tensor", (), {})
    torch.nn = module("torch.nn")
    module("torch.nn.functional")

    datasets = module("datasets")
    datasets.load_dataset = lambda *args, **kwargs: None
    datasets.concatenate_datasets = lambda *args, **kwargs: None

    sklearn = module("sklearn")
    decomposition = module("sklearn.decomposition")
    manifold = module("sklearn.manifold")
    decomposition.PCA = type("PCA", (), {})
    manifold.MDS = type("MDS", (), {})
    sklearn.decomposition = decomposition
    sklearn.manifold = manifold

    module("umap")

    clustering = module("utils.clustering")
    clustering.find_max_overlapped_cluster = lambda *args, **kwargs: None


_install_test_stubs()

from utils.load_data import DataPartitioner


def test_random_partition_does_not_fall_through():
    np.random.seed(0)
    total_ind = np.arange(10, dtype=np.int32)

    partitioner = DataPartitioner(
        labels=None,
        total_ind=total_ind,
        partition_type="random",
        overlap_ratio=0.3,
    )

    overlap = np.intersect1d(partitioner.ind_emb1_unique, partitioner.ind_emb2_unique)

    assert partitioner.nonref_cluser_size == 3
    assert partitioner.emb1_nclu == 1
    assert partitioner.emb2_nclu == 1
    assert len(overlap) == 3
    assert abs(len(partitioner.ind_emb1_unique) - len(partitioner.ind_emb2_unique)) <= 1
    assert np.array_equal(np.sort(overlap), np.sort(partitioner.ind_emb1_nonref))
    assert np.array_equal(np.sort(overlap), np.sort(partitioner.ind_emb2_nonref))


if __name__ == "__main__":
    test_random_partition_does_not_fall_through()
    print("test_random_partition_does_not_fall_through: ok")
