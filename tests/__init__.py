"""Test support package.

This file exists for a specific, non-obvious reason: ``agnost`` (a transitive dependency of
``neatlogs``) ships a **top-level ``tests`` package** into site-packages. Without an
``__init__.py`` here, the repository's ``tests/`` directory is only a namespace package, a
regular package beats a namespace package, and ``from tests.conftest import ...`` resolves
into ``site-packages/tests/`` instead -- which fails with a confusing
``ModuleNotFoundError: No module named 'tests.conftest'``.

Making this a regular package, combined with ``pythonpath = ["."]`` in ``pyproject.toml``
(which pytest prepends to ``sys.path``), makes the repository's copy win deterministically
rather than by luck of resolution order.
"""
