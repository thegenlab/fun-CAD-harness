"""Python import scope of an independent project, to avoid a same-named source_laws.py being shared across multiple designs."""

from pathlib import Path
from contextlib import contextmanager
import importlib.util, sys, itertools

_counter = itertools.count()


class SourceScope:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.names = {p.stem for p in self.folder.glob("*.py") if p.stem != "__init__"}
        self.names.update(
            p.name for p in self.folder.iterdir() if p.is_dir() and (p / "__init__.py").exists()
        )
        self.modules = {}

    def belongs(self, name):
        return name.split(".", 1)[0] in self.names

    @contextmanager
    def activate(self):
        # Called sequentially in the same process; concurrent simulations use independent processes and do not share the Python global import table.
        saved = {k: v for k, v in tuple(sys.modules.items()) if self.belongs(k)}
        old_path = sys.path[:]
        try:
            for key in saved:
                sys.modules.pop(key, None)
            sys.modules.update(self.modules)
            sys.path.insert(0, str(self.folder))
            yield
        finally:
            current = {k: v for k, v in tuple(sys.modules.items()) if self.belongs(k)}
            self.modules.update(current)
            for key in current:
                sys.modules.pop(key, None)
            sys.modules.update(saved)
            sys.path[:] = old_path

    def wrap(self, callback):
        def call(*args, **kwargs):
            with self.activate():
                return callback(*args, **kwargs)

        return call


def _call_source(entry_path, entrypoint, *args, **kwargs):
    path = Path(entry_path).resolve(strict=True)
    scope = SourceScope(path.parent)
    name = "_benchmark_authored_" + str(next(_counter))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with scope.activate():
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
            result = getattr(module, entrypoint)(*args, **kwargs)
        finally:
            sys.modules.pop(name, None)
    return result, scope, module


def _attach_scope(model, scope, module):
    for hook in ("before_step", "after_step", "commit_inputs"):
        callback = getattr(model, hook, None)
        if callback is not None:
            setattr(model, hook, scope.wrap(callback))
    # The original callback may keep reading and writing keepalive, and even the container type is preserved as it is.
    scopes = getattr(model, "_authored_python_scopes", [])
    scopes.append((scope, module))
    model._authored_python_scopes = scopes
    return model


def build_authored_model(entry_path, entrypoint, *args, **kwargs):
    """Calls the original model factory (it must return model), isolating the project modules of the factory and subsequent callbacks."""
    model, scope, module = _call_source(entry_path, entrypoint, *args, **kwargs)
    if model is None:
        raise ValueError("The source factory did not return a model; to install internal forces in place, use install_authored_laws")
    return _attach_scope(model, scope, module)


def install_authored_laws(entry_path, entrypoint, model, *args, **kwargs):
    """Calls the original internal-force installer on the already loaded model; the original installer is not required to return model.

    This is an explicit in-place installation contract and does not guess the meaning of the factory. Additional objects returned by the original installer also keep their references.
    """
    result, scope, module = _call_source(entry_path, entrypoint, model, *args, **kwargs)
    _attach_scope(model, scope, module)
    if result is not None and result is not model:
        retain_objects(model, result)
    return model


def retain_objects(model, *objects):
    """Keeps the judge/common observer objects and does not change the keepalive container of the source project itself or its access semantics."""
    retained = getattr(model, "_benchmark_retained_objects", [])
    retained.extend(objects)
    model._benchmark_retained_objects = retained
