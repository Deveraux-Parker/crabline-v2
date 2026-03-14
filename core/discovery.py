"""Shared plugin discovery — scans a package for subclasses of a base type."""

from __future__ import annotations

import importlib
import logging
import pkgutil
from pathlib import Path
from typing import TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


def discover_plugins(
    package_path: Path,
    package_name: str,
    base_class: type[T],
) -> dict[str, T]:
    """Scan a package directory for subclasses of base_class.

    Returns {name: instance} for each discovered subclass that has a
    ``name`` attribute.  Skips ``base.py`` and the base class itself.
    """
    registry: dict[str, T] = {}
    for info in pkgutil.iter_modules([str(package_path)]):
        if info.name == "base":
            continue
        module = importlib.import_module(f".{info.name}", package=package_name)
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if (
                isinstance(attr, type)
                and issubclass(attr, base_class)
                and attr is not base_class
                and hasattr(attr, "name")
                and getattr(attr, "name", "")
            ):
                instance = attr()
                registry[instance.name] = instance
    return registry
