"""The request parameters are the same in simple mode and Ray Serve mode.

app.serve_app imports ray, which the stand-in packages do not provide, so the
signatures are read from the source.
"""

import ast
import pathlib

import pytest

APP = pathlib.Path(__file__).resolve().parents[2] / "app"
UPLOAD_PATHS = ("/asr", "/jobs", "/v1/audio/transcriptions", "/v1/audio/translations")


def parameters(*files):
    """{path: {parameter: (type, default)}} of the POST endpoints."""
    found = {}
    for name in files:
        for node in ast.walk(ast.parse((APP / name).read_text())):
            if not isinstance(node, ast.AsyncFunctionDef):
                continue
            for decorator in node.decorator_list:
                if not (isinstance(decorator, ast.Call) and decorator.args
                        and getattr(decorator.func, "attr", "") == "post"):
                    continue
                # The router in openai_compat.py has the prefix /v1/audio.
                prefix = "/v1/audio" if name == "openai_compat.py" else ""
                path = prefix + decorator.args[0].value
                args = [a for a in node.args.args if a.arg != "self"]
                defaults = [None] * (len(args) - len(node.args.defaults)) + node.args.defaults
                found[path] = {a.arg: (ast.unparse(a.annotation), default_of(d))
                               for a, d in zip(args, defaults)}
    return found


def default_of(node):
    """The default as source text, without the description."""
    if isinstance(node, ast.Call):
        node.keywords = [k for k in node.keywords if k.arg != "description"]
    return ast.unparse(node) if node else None


@pytest.mark.parametrize("path", UPLOAD_PATHS)
def test_the_parameters_are_the_same_in_both_modes(path):
    simple = parameters("main.py", "openai_compat.py")
    ray = parameters("serve_app.py")
    assert simple[path] == ray[path]
