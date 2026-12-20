"""ChimeraX bundle entry point for mtgeom."""

from __future__ import annotations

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
