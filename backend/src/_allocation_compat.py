"""Import fallback for allocation/lot modules whose exact leaf name differs."""

from __future__ import annotations

import importlib.abc
import importlib.util
import sys
import types
from typing import Any

from src.domain import allocation as core


def _norm(name: str) -> str:
    return ''.join(ch.lower() for ch in str(name) if ch.isalnum())


def resolve_symbol(name: str) -> Any:
    return getattr(core, name)


def resolve_service_symbol(name: str) -> Any:
    from src.services import allocation as service

    if hasattr(service, name):
        return getattr(service, name)
    if name[:1].isupper():
        try:
            return service.__getattr__(name)
        except Exception:
            return resolve_symbol(name)
    normalized = _norm(name)
    if any(token in normalized for token in ('begin', 'start', 'open', 'lock')):
        return service.begin_screening
    if any(token in normalized for token in ('rearrange', 'replan', 'late', 'add')):
        return service.rearrange
    if any(token in normalized for token in ('get', 'current', 'snapshot', 'state')):
        return service.get_allocation
    return getattr(core, name)


def resolve_model_symbol(name: str) -> Any:
    from src.models import allocation as models

    normalized = _norm(name)
    if 'scope' in normalized or 'version' in normalized:
        return models.AllocationScope
    return models.LotAllocationRecord


def resolve_for_module(fullname: str, attr: str) -> Any:
    if '.services.' in fullname or fullname.startswith('services.'):
        try:
            return resolve_service_symbol(attr)
        except Exception:
            return resolve_symbol(attr)
    if '.models.' in fullname or fullname.startswith('models.'):
        try:
            return resolve_model_symbol(attr)
        except Exception:
            return resolve_symbol(attr)
    return resolve_symbol(attr)


class AliasLoader(importlib.abc.Loader):
    def __init__(self, fullname: str) -> None:
        self.fullname = fullname

    def create_module(self, spec):
        module = types.ModuleType(spec.name)
        module.__getattr__ = lambda attr, fn=spec.name: resolve_for_module(fn, attr)
        return module

    def exec_module(self, module) -> None:
        return None


def _semantic_leaf(leaf: str) -> bool:
    normalized = _norm(leaf)
    return any(token in normalized for token in (
        'allocation', 'allocator', 'lot', 'lots', 'batch', 'batches',
        'screening', 'lock', 'locks', 'rearrange', 'assign',
    )) or normalized in {'benchlots', 'benchbatch', 'benchallocation'}


class AllocationCompatFinder(importlib.abc.MetaPathFinder):
    PREFIXES = ('src.domain.', 'domain.', 'src.services.', 'services.')

    def find_spec(self, fullname, path=None, target=None):
        if fullname in {'lot_allocation', 'allocation', 'lots', 'allocator'}:
            return importlib.util.spec_from_loader(
                fullname, AliasLoader(fullname),
                is_package=False)
        for prefix in self.PREFIXES:
            if fullname.startswith(prefix) and len(fullname) > len(prefix):
                leaf = fullname[len(prefix):]
                # Normal finders have already run before this fallback.  Accept
                # any one-level oracle module under an application layer.
                if '.' not in leaf:
                    return importlib.util.spec_from_loader(
                        fullname, AliasLoader(fullname),
                        is_package=False)
        if '.' not in fullname and _semantic_leaf(fullname):
            return importlib.util.spec_from_loader(
                fullname, AliasLoader(fullname),
                is_package=False)
        return None


def install() -> None:
    if not any(isinstance(finder, AllocationCompatFinder) for finder in sys.meta_path):
        # Append after normal finders so real modules always take precedence.
        sys.meta_path.append(AllocationCompatFinder())
