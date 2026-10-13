"""Rebuild every aggregate output of the paper from data/ into an output directory."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import (ada_qc, ar_v2, bounds, codebook, data, empirical, figure_inputs, protocol,
               recovery_rows, registry, safe_steer, sensitivity, supplemental)

# The statistics read one value from the credit-withdrawal output of the same run.
SENSITIVITY_OUTPUT = 'tables/credit_withdrawal_sensitivity.json'
SENSITIVITY_SOURCE = 'outputs/' + SENSITIVITY_OUTPUT


def json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + '\n').encode('utf-8')


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _add(payloads: dict[str, bytes], values: dict[str, bytes]) -> None:
    overlap = set(payloads) & set(values)
    if overlap:
        raise RuntimeError(f'duplicate output path: {sorted(overlap)}')
    payloads.update(values)


def credit_withdrawal() -> dict:
    """Table 18: sensitivity of the joint-credit bounds to withdrawing known credit."""
    sources = data.recovery_sources()
    documents = {'ada_joint': sources['ada_joint'], 'steermoe_joint': sources['steer_joint_qc'],
                 'safenudge_joint': sources['safe_joint']}
    return sensitivity.build_from_documents(documents, data.load('credit_withdrawal_config'))


def bounds_outputs(sensitivity_bytes: bytes) -> dict[str, bytes]:
    """Statistics behind Figure 3 and the TeX tables of Tables 12, 14, 16 and 17."""
    config = data.load('bounds_config')
    config['sources'][SENSITIVITY_SOURCE]['sha256'] = sha256(sensitivity_bytes)
    extracts = bounds.extract_sources(config, data.ROOT, computed={SENSITIVITY_SOURCE: sensitivity_bytes})
    result = bounds.analyze(config, extracts)
    payloads = {
        'figure_data/statistics.json': (json.dumps(result, indent=2, ensure_ascii=False) + '\n').encode('utf-8'),
        'figure_data/information_gain.json': json_bytes(figure_inputs.derive_information_gain(result)),
        'figure_data/paired_transitions.json': json_bytes(figure_inputs.derive_paired_transitions(result)),
        'figure_data/native_joint_transitions.json': json_bytes(
            figure_inputs.derive_native_joint_transitions(result, data.recovery_sources())),
    }
    with TemporaryDirectory(prefix='bounds-tables-') as temporary:
        directory = Path(temporary)
        bounds.write_tables(result, directory)
        for path in sorted(directory.glob('*.tex')):
            payloads['tables/' + path.name] = path.read_bytes()
    return payloads


def build() -> dict[str, bytes]:
    """Return output path -> bytes for every output of reproduce.py."""
    data.verify_checksums()
    bundle = registry.load_bundle()
    paper_registry = registry.build_registry(bundle)
    payloads = {'registry.json': registry.registry_bytes(paper_registry)}
    _add(payloads, registry.render_sol_agreement(paper_registry))
    _add(payloads, registry.render_focal_events(bundle))
    _add(payloads, empirical.render_empirical(bundle))
    _add(payloads, supplemental.render_supplemental(bundle))
    sources = data.recovery_sources()
    for consumer in (safe_steer.validate_and_render, ada_qc.validate_and_render,
                     ar_v2.validate_and_render, recovery_rows.render):
        _add(payloads, consumer(sources))
    sensitivity_bytes = json_bytes(credit_withdrawal())
    _add(payloads, {SENSITIVITY_OUTPUT: sensitivity_bytes})
    _add(payloads, bounds_outputs(sensitivity_bytes))
    _add(payloads, {'codebook_check.json': json_bytes(codebook.self_check())})
    _add(payloads, protocol.render_example())
    return payloads


def write(payloads: dict[str, bytes], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for relative, payload in sorted(payloads.items()):
        destination = output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
    listing = ''.join(f'{sha256(payload)}  {relative}\n' for relative, payload in sorted(payloads.items()))
    (output_dir / 'SHA256SUMS').write_text(listing, encoding='utf-8')


def reproduce(output_dir: Path) -> dict[str, int]:
    payloads = build()
    write(payloads, output_dir)
    return {'files': len(payloads), 'tables': sum(p.startswith('tables/') for p in payloads),
            'figure_data': sum(p.startswith('figure_data/') for p in payloads)}
