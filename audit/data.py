"""Locations of the reviewer data views and their checksum verification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'

# Short names used by the code -> files under data/ (see data/README.md).
FILES = {
    'aggregate': 'registry/three_method_aggregate.json',
    'safe': 'registry/safenudge_aggregate.json',
    'transition': 'registry/behavioral_transitions.json',
    'spec': 'registry/paper_tables.json',
    'adasteer_transition_aggregate': 'adasteer/transition_aggregate.json',
    'steermoe_transition_aggregate': 'steermoe/transition_aggregate.json',
    'english_progression': 'steermoe/english_progression.json',
    'ada_joint': 'adasteer/joint_recovery.json',
    'ada_qc': 'adasteer/surface_qc.json',
    'steer_joint_qc': 'steermoe/joint_recovery_qc.json',
    'ar_v2': 'steermoe/ar_v2_recovery.json',
    'safe_joint': 'safenudge/joint_recovery.json',
    'safe_qc': 'safenudge/surface_qc.json',
    'safe_replay': 'safenudge/replay.json',
    'display': 'figures/empirical_display.json',
    'codebook': 'codebook/measurement_contract.json',
    'bounds_config': 'config/bounds_selections.json',
    'credit_withdrawal_config': 'config/credit_withdrawal.json',
}
RECOVERY_SOURCES = ('safe_joint', 'steer_joint_qc', 'ada_joint', 'ada_qc', 'safe_replay', 'safe_qc', 'ar_v2')
QC_CONTAINERS = ('input_text', 'output_text')


class DataError(RuntimeError):
    """A data file is missing, unlisted, or differs from data/SHA256SUMS."""


def path(name: str) -> Path:
    return DATA / FILES[name]


def relative(name: str) -> str:
    """Repository-relative path, as recorded in outputs."""
    return 'data/' + FILES[name]


def load(name: str) -> Any:
    return json.loads(path(name).read_bytes())


def verify_checksums(data_dir: Path = DATA) -> int:
    """Check every data file against data/SHA256SUMS; return the file count."""
    listing = {}
    for line in (data_dir / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        if Path(name).is_absolute() or '..' in Path(name).parts or name in listing:
            raise DataError('unsafe or duplicate checksum entry: ' + name)
        listing[name] = digest
    present = {p.relative_to(data_dir).as_posix() for p in data_dir.rglob('*')
               if p.is_file() and p.name not in ('README.md', 'SHA256SUMS', '.DS_Store')}
    if present != set(listing):
        raise DataError('data files differ from SHA256SUMS: missing '
                        f'{sorted(set(listing) - present)}, unlisted {sorted(present - set(listing))}')
    for name, digest in listing.items():
        if hashlib.sha256((data_dir / name).read_bytes()).hexdigest() != digest:
            raise DataError('checksum mismatch: data/' + name)
    return len(listing)


def restore_qc_fields(document: Any) -> Any:
    """Restore the original names of the stored-text QC count containers in place.

    The data files name the per-field QC count dictionaries ``input_text_qc`` and
    ``output_text_qc``; they hold counts only. The consumers use the original
    names, restored here in the original order (input first, then output).
    """
    if isinstance(document, dict):
        for key, child in list(document.items()):
            if key == 'text_fields' and isinstance(child, dict):
                for name in QC_CONTAINERS:
                    if name + '_qc' in child:
                        if name in child:
                            raise DataError('duplicate QC container: ' + name)
                        child[name] = child.pop(name + '_qc')
            restore_qc_fields(child)
    elif isinstance(document, list):
        for child in document:
            restore_qc_fields(child)
    return document


def recovery_sources() -> dict[str, Any]:
    """The seven recovery aggregates, with QC container names restored."""
    result = {}
    for name in RECOVERY_SOURCES:
        value = restore_qc_fields(load(name))
        if value.get('aggregate_safe') is not True:
            raise DataError('recovery source is not aggregate-safe: ' + name)
        result[name] = value
    return result
