"""Apply a temporary local guard to the diarization clustering code.

With no training embeddings, the clustering code in the
``shape[0] < 2`` branch computed the mean of an empty array. That
produced runtime warnings and a centroid filled with NaN values.
The guard keeps the mean for a single embedding and uses a finite
zero centroid when there are no embeddings. Hard and soft cluster
assignments are left exactly as upstream sets them.

This patch is temporary. Remove this patcher, its call sites, and
the version pin together once upstream ships its own guard for the
empty case.
"""

import importlib.util
import pathlib
import sys

OLD_SNIPPET = """\
        if train_embeddings.shape[0] < 2:
            # do NOT apply clustering when the number of training embeddings is less than 2
            num_chunks, num_speakers, _ = embeddings.shape
            hard_clusters = np.zeros((num_chunks, num_speakers), dtype=np.int8)
            soft_clusters = np.ones((num_chunks, num_speakers, 1))
            centroids = np.mean(train_embeddings, axis=0, keepdims=True)
            return hard_clusters, soft_clusters, centroids
"""

NEW_SNIPPET = """\
        if train_embeddings.shape[0] < 2:
            # do NOT apply clustering when the number of training embeddings is less than 2
            num_chunks, num_speakers, _ = embeddings.shape
            hard_clusters = np.zeros((num_chunks, num_speakers), dtype=np.int8)
            soft_clusters = np.ones((num_chunks, num_speakers, 1))
            if train_embeddings.shape[0] == 0:
                centroids = np.zeros((1, train_embeddings.shape[1]), dtype=train_embeddings.dtype)
            else:
                centroids = np.mean(train_embeddings, axis=0, keepdims=True)
            return hard_clusters, soft_clusters, centroids
"""

_MODULE_NAMES = (
    "pyannote.audio.pipelines.clustering",
    "pyannote.audio.clustering",
)


class PatchError(Exception):
    """Raised when the target cannot be patched safely."""


def patch_text(text, label="<text>"):
    if NEW_SNIPPET in text:
        raise PatchError(f"{label}: patch already applied")
    count = text.count(OLD_SNIPPET)
    if count != 1:
        raise PatchError(
            f"{label}: expected the target snippet exactly once, found {count}"
        )
    return text.replace(OLD_SNIPPET, NEW_SNIPPET, 1)


def patch_file(path):
    target = pathlib.Path(path)
    text = target.read_text()
    patched = patch_text(text, label=str(target))
    compile(patched, str(target), "exec")
    target.write_text(patched)
    return target


def default_path():
    for module_name in _MODULE_NAMES:
        try:
            spec = importlib.util.find_spec(module_name)
        except (ImportError, AttributeError, ValueError):
            spec = None
        if spec is not None and spec.origin:
            return pathlib.Path(spec.origin)
    raise PatchError(
        "could not locate the diarization clustering module "
        "(pyannote.audio.pipelines.clustering); "
        "install pyannote.audio first or pass the file path explicitly"
    )


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) > 1:
        print(
            "error: usage: python3 patches/patch_pyannote_vbx.py [path]",
            file=sys.stderr,
        )
        return 1
    try:
        target = pathlib.Path(args[0]) if args else default_path()
        patch_file(target)
    except (PatchError, OSError, SyntaxError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
