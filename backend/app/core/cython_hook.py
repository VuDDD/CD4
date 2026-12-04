"""Small Windows compatibility hook for optional Cython generated modules."""
import importlib.abc
import sys


class CythonModuleFallback(importlib.abc.MetaPathFinder):
    """Do not block normal imports; this hook exists for legacy .pyx packages."""

    def find_spec(self, fullname, path=None, target=None):
        return None


if not any(isinstance(finder, CythonModuleFallback) for finder in sys.meta_path):
    sys.meta_path.append(CythonModuleFallback())

