"""Optional peer capability discovery via entry points and JSON manifest dirs.

Missing peers always resolve cleanly to ``PeerStatus.COULD_NOT_LOOK`` without
raising errors or fabricating synthetic peer data.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from importlib import metadata
from pathlib import Path
from typing import Any, Final

from boylenet_ecosystem.contracts import (
    CapabilityManifest,
    ContractValidationError,
    validate_capability,
)
from boylenet_ecosystem.opsec import OpsecViolationError
from boylenet_ecosystem.strict_json import StrictJSONError, strict_loads

DEFAULT_ENTRY_POINT_GROUP: Final[str] = "boylenet.ecosystem.v1"
DEFAULT_EXPECTED_PEERS: Final[tuple[str, ...]] = (
    "boylenet-atlas",
    "boylenet-grid",
    "boylenet-bench",
    "boylenet-observatory-pub",
    "fabric",
    "triad",
    "boylenet-multipath",
    "boylenet-turing",
    "bulk-downloader",
)


class PeerStatus(StrEnum):
    """Explicit tri-state discovery outcome for an optional ecosystem peer."""

    DISCOVERED = "DISCOVERED"
    COULD_NOT_LOOK = "COULD_NOT_LOOK"
    REJECTED = "REJECTED"


@dataclass(frozen=True, slots=True)
class DiscoveryRecord:
    """Discovery result for a single ecosystem peer."""

    project_id: str
    status: PeerStatus
    source: str
    capability: CapabilityManifest | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "status": str(self.status),
            "source": self.source,
            "capability": self.capability.to_dict() if self.capability else None,
            "reason": self.reason,
        }


def _default_entry_points(group: str) -> Iterable[Any]:
    return metadata.entry_points(group=group)


def _load_entry_point_capability(ep: Any) -> CapabilityManifest:
    loaded = ep.load()
    raw = loaded() if callable(loaded) else loaded
    return validate_capability(raw)


def discover_capabilities(
    *,
    expected_peers: Iterable[str] = DEFAULT_EXPECTED_PEERS,
    manifest_dir: str | Path | None = None,
    entry_point_group: str = DEFAULT_ENTRY_POINT_GROUP,
    entry_points_fn: Callable[[str], Iterable[Any]] | None = None,
) -> list[DiscoveryRecord]:
    """Discover optional ecosystem peer capabilities without requiring sibling installs."""
    records: dict[str, DiscoveryRecord] = {}
    ep_loader = entry_points_fn or _default_entry_points

    try:
        entries = list(ep_loader(entry_point_group))
    except Exception as exc:
        entries = []
        ep_error = f"entry_point_enumeration_failed:{type(exc).__name__}"
    else:
        ep_error = ""

    for ep in entries:
        ep_name = getattr(ep, "name", "unknown")
        try:
            cap = _load_entry_point_capability(ep)
        except (ContractValidationError, OpsecViolationError, StrictJSONError) as exc:
            records[str(ep_name)] = DiscoveryRecord(
                project_id=str(ep_name),
                status=PeerStatus.REJECTED,
                source="entry_point",
                capability=None,
                reason=f"validation_failed:{exc}",
            )
            continue
        except (ImportError, ModuleNotFoundError) as exc:
            records[str(ep_name)] = DiscoveryRecord(
                project_id=str(ep_name),
                status=PeerStatus.COULD_NOT_LOOK,
                source="entry_point",
                capability=None,
                reason=f"optional_import_unavailable:{type(exc).__name__}",
            )
            continue
        except Exception as exc:
            records[str(ep_name)] = DiscoveryRecord(
                project_id=str(ep_name),
                status=PeerStatus.REJECTED,
                source="entry_point",
                capability=None,
                reason=f"entry_point_load_failed:{type(exc).__name__}",
            )
            continue

        records[cap.project_id] = DiscoveryRecord(
            project_id=cap.project_id,
            status=PeerStatus.DISCOVERED,
            source="entry_point",
            capability=cap,
            reason="ok",
        )

    if manifest_dir is not None:
        mpath = Path(manifest_dir)
        if mpath.is_dir():
            for json_file in sorted(mpath.glob("*.json")):
                stem = json_file.stem
                try:
                    raw = strict_loads(json_file.read_bytes())
                    cap = validate_capability(raw)
                except (
                    OSError,
                    ContractValidationError,
                    OpsecViolationError,
                    StrictJSONError,
                ) as exc:
                    if stem not in records:
                        records[stem] = DiscoveryRecord(
                            project_id=stem,
                            status=PeerStatus.REJECTED,
                            source="manifest_dir",
                            capability=None,
                            reason=f"manifest_validation_failed:{exc}",
                        )
                    continue
                if cap.project_id not in records:
                    records[cap.project_id] = DiscoveryRecord(
                        project_id=cap.project_id,
                        status=PeerStatus.DISCOVERED,
                        source="manifest_dir",
                        capability=cap,
                        reason="ok",
                    )

    for peer in expected_peers:
        if peer not in records:
            reason = ep_error or "peer_not_installed_or_manifest_absent"
            records[peer] = DiscoveryRecord(
                project_id=peer,
                status=PeerStatus.COULD_NOT_LOOK,
                source="absent",
                capability=None,
                reason=reason,
            )

    return [records[key] for key in sorted(records)]


def resolve_peer(project_id: str, records: Iterable[DiscoveryRecord]) -> DiscoveryRecord:
    """Lookup ``project_id`` in discovery results, returning ``COULD_NOT_LOOK`` if absent."""
    for rec in records:
        if rec.project_id == project_id:
            return rec
    return DiscoveryRecord(
        project_id=project_id,
        status=PeerStatus.COULD_NOT_LOOK,
        source="absent",
        capability=None,
        reason="peer_not_in_discovery_set",
    )
