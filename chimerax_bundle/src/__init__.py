"""ChimeraX bundle entry point sharing the exact `mtgeom` v6.1 numerical core."""

from __future__ import annotations

import importlib
import sys


def _ensure_mtgeom_importable() -> None:
    """Guarantee `import mtgeom` resolves to the bundled core when not installed separately."""
    if "mtgeom" in sys.modules:
        return
    try:
        importlib.import_module("mtgeom")
    except ImportError:
        bundled = importlib.import_module(__name__ + "._mtgeom")
        sys.modules["mtgeom"] = bundled


_ensure_mtgeom_importable()

try:
    from chimerax.core.toolshed import BundleAPI  # type: ignore
except ImportError:  # Allow offline unit testing outside ChimeraX
    class BundleAPI:  # type: ignore
        pass


class _MtgeomBundleAPI(BundleAPI):
    api_version = 1

    @staticmethod
    def register_command(bi, ci, logger):
        from .cmd import register_commands

        register_commands(ci, logger)

    @staticmethod
    def start_tool(session, bi, ti):
        from .tool import MtgeomTool

        return MtgeomTool(session, ti.name)


bundle_api = _MtgeomBundleAPI()
