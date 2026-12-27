from __future__ import annotations

from typing import Protocol

from studiolink.models import (
    ImportResult,
    LinkMode,
    LMStudioModel,
    OllamaScanReport,
)


class OllamaPort(Protocol):
    def scan_report(self) -> OllamaScanReport: ...


class LMStudioPort(Protocol):
    def get_version(self) -> str | None: ...

    def get_import_capabilities(self) -> set[LinkMode]: ...

    def list_models(self) -> tuple[LMStudioModel, ...]: ...

    def import_model(
        self,
        source_path: str,
        *,
        user_repo: str,
        link_mode: LinkMode,
        filename: str | None = None,
    ) -> ImportResult: ...
