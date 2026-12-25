"""The build-time guard for empty diarization embeddings.

With no training embeddings, the clustering branch computed the mean
of an empty array, producing warnings and a centroid of NaN values.
The patcher keeps the mean for a single embedding and uses a finite
zero centroid when there are no embeddings.
"""

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
PATCHER_PATH = ROOT / "patches" / "patch_pyannote_vbx.py"

ORIGINAL = """\
class VBxClustering:
    def __call__(self, embeddings, train_embeddings):
        if train_embeddings.shape[0] < 2:
            # do NOT apply clustering when the number of training embeddings is less than 2
            num_chunks, num_speakers, _ = embeddings.shape
            hard_clusters = np.zeros((num_chunks, num_speakers), dtype=np.int8)
            soft_clusters = np.ones((num_chunks, num_speakers, 1))
            centroids = np.mean(train_embeddings, axis=0, keepdims=True)
            return hard_clusters, soft_clusters, centroids
"""


def load_patcher():
    spec = importlib.util.spec_from_file_location(
        "patch_pyannote_vbx_under_test", PATCHER_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def patcher():
    return load_patcher()


def test_patch_adds_zero_centroid_and_keeps_single_row_mean(patcher, tmp_path):
    target = tmp_path / "clustering.py"
    target.write_text(ORIGINAL)

    patcher.patch_file(target)

    patched = target.read_text()
    compile(patched, str(target), "exec")
    assert "train_embeddings.shape[0] == 0" in patched
    assert (
        "np.zeros((1, train_embeddings.shape[1]), dtype=train_embeddings.dtype)"
        in patched
    )
    assert "centroids = np.mean(train_embeddings, axis=0, keepdims=True)" in patched
    assert "hard_clusters = np.zeros((num_chunks, num_speakers), dtype=np.int8)" in patched
    assert "soft_clusters = np.ones((num_chunks, num_speakers, 1))" in patched


def test_patch_rejects_text_without_the_anchor(patcher, tmp_path):
    target = tmp_path / "clustering.py"
    target.write_text("value = 1\n")

    with pytest.raises(patcher.PatchError):
        patcher.patch_file(target)
    assert patcher.main([str(target)]) == 1
    assert target.read_text() == "value = 1\n"


def test_patch_rejects_already_patched_text(patcher, tmp_path):
    target = tmp_path / "clustering.py"
    target.write_text(ORIGINAL)
    patcher.patch_file(target)

    with pytest.raises(patcher.PatchError):
        patcher.patch_file(target)
    assert patcher.main([str(target)]) == 1


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "Dockerfile.spark"])
def test_dockerfiles_pin_pyannote_and_apply_the_patch(dockerfile):
    text = (ROOT / dockerfile).read_text()
    assert "ARG PYANNOTE_VERSION=4.0.7" in text
    assert "pyannote.audio==${PYANNOTE_VERSION}" in text
    assert "python3 patches/patch_pyannote_vbx.py" in text
    assert "--upgrade pyannote.audio" not in text
    assert "COPY patches /workspace/patches" in text
