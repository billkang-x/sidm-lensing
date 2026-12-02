"""Merge exact finite-state partitions and profile positive source/finite gain.

Coverage is checked against the original cell counts and weights before fitting.
One finite state is fixed throughout; this is neither amplitude optimization nor
marginal evidence. No job is submitted by this program.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from phase3_c3_finite_full_worker_v1 import sha, read, restore, checkpoint, atomic_json
from phase3_c3_finite_profile_core_v1 import Moments, profile
from phase3_c3_exact_finite_gain_inference_v2 import likelihood


def relative(actual, expected):
    return float(np.linalg.norm(actual-expected)/max(1., np.linalg.norm(expected)))


def merge_partitions(directories, identities, assigned, expected_counts,
                     expected_raw_weights, scale, Dgroup, theta, gain):
    """identities/assigned are constructed from the frozen design, not receipts."""
    if (not directories or len(directories) != len(identities) or len(directories) != len(assigned)
            or len({str(Path(p).resolve()) for p in directories}) != len(directories)):
        raise ValueError('Missing or duplicate finite-state partition directory')
    tasks = [v['task'] for v in identities]
    flat = [int(s) for a in assigned for s in a]
    if sorted(tasks) != list(range(len(directories))) or len(flat) != len(set(flat)):
        raise ValueError('Missing or overlapping registered finite-state partitions')
    expected_counts, expected_raw_weights = map(np.asarray, (expected_counts, expected_raw_weights))
    cells = 2*len(Dgroup)
    if (expected_counts.shape != (cells,) or expected_raw_weights.shape != (cells,)
            or not np.isfinite(scale) or scale <= 0):
        raise ValueError('Original cell count/weight layout required')
    merged = Moments(cells)
    raw_sum, direct_Q = np.zeros(cells), np.zeros((theta.shape[1], 2))
    records, inputs = [], []
    for directory, identity, starts in zip(directories, identities, assigned):
        directory = Path(directory)
        meta = read(directory/'completion.json')
        expected = {**identity, 'worker_sha256': sha(Path(__file__).with_name('phase3_c3_finite_full_worker_v1.py'))}
        starts = list(map(int, starts))
        if (not meta['all_checks_passed'] or meta['identity'] != expected
                or meta['assigned_starts'] != starts or meta['completed_starts'] != starts
                or sha(directory/'moments.npz') != meta['artifact_sha256']):
            raise ValueError('Finite-state partition receipt or artifact mismatch')
        part, raw, direct, state = restore(directory/'moments.npz', expected, starts, cells, theta.shape[1])
        if (state['completed_starts'] != starts or meta['paired_rows'] != int(part.counts.sum())
                or state['chunk_records'] != meta['chunk_records']):
            raise ValueError('Finite-state checkpoint coverage differs from completion')
        merged.merge(part)
        raw_sum += raw
        direct_Q += direct
        records += state['chunk_records']
        inputs.append(dict(task=identity['task'], completion_sha256=sha(directory/'completion.json'),
            artifact_sha256=meta['artifact_sha256']))
        del part
    records.sort(key=lambda r: r['start'])
    errors = []
    for j in range(theta.shape[1]):
        for fold in (0, 1):
            ids = np.flatnonzero((merged.counts > 0) & (np.arange(cells) % 2 == fold))
            value, _ = likelihood(theta[:, j], gain[:, j], Dgroup[ids//2],
                merged.G[ids], merged.h[ids], merged.c[ids])
            expected_Q = float(direct_Q[j, fold])
            errors.append(dict(reference=j, fold=fold, compressed_Q=value, direct_Q=expected_Q,
                relative_error=abs(value-expected_Q)/max(1., abs(expected_Q))))
    checks = dict(exact_registered_starts=[r['start'] for r in records] == sorted(flat),
        original_cell_counts=bool(np.array_equal(merged.counts, expected_counts)),
        original_raw_weights=relative(raw_sum, expected_raw_weights) < 1e-11,
        original_normalized_weights=relative(merged.weight_sum, expected_raw_weights/scale**2) < 1e-11,
        raw_residual_controls=max(r['relative_error'] for r in errors) < 1e-10)
    report = dict(checks=checks, all_checks_passed=all(checks.values()), inputs=inputs,
        paired_rows=int(merged.counts.sum()), raw_residual_controls=errors,
        chunk_records=records, raw_weight_relative_error=relative(raw_sum, expected_raw_weights),
        normalized_weight_relative_error=relative(merged.weight_sum, expected_raw_weights/scale**2))
    if not report['all_checks_passed']:
        raise ValueError('Merged finite state differs from original row/cell/weight contract: '+json.dumps(report))
    return merged, raw_sum, direct_Q, report


def fit_state(moments, Dgroup, prior, initial_theta, initial_gain, gain_sigma=.05, maxiter=200):
    """Use each original split's warm start; evaluation never optimizes again."""
    records, arrays = [], {}
    for j, fold in enumerate((None, 0, 1)):
        label = 'all' if fold is None else 'train'+str(fold)
        answer = profile(moments, Dgroup, prior, initial_theta[:, j], training_fold=fold,
            initial_gain=initial_gain[:, j], gain_sigma=gain_sigma, maxiter=maxiter)
        records.append(dict(fit=label, training_fold=fold, evaluation_fold=None if fold is None else 1-fold,
            **answer['summary'], data_Q_by_fold=answer['data_Q_by_fold'], fold_rows=answer['fold_rows'],
            finite_lens_state_fixed=True, structure_amplitude_optimized=False,
            evaluation_optimized=False))
        for key in ('source_and_knot', 'gain', 'scale'):
            arrays[label+'_'+key] = answer[key]
        print(json.dumps(records[-1]), flush=True)
    return records, arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--design', type=Path, required=True)
    args = parser.parse_args()
    dp = args.design.resolve()
    root, design = dp.parent, read(dp)
    if design['scope'] != 'full_data_fixed_finite_state':
        raise ValueError('A released full finite-state design is required')
    if design['gain_sigma'] != .05:
        raise ValueError('This experiment keeps the existing gain prior sigma=0.05')
    required = [design[k] for k in ('layout', 'uv_weights', 'observed', 'mapping',
        'reference_fits', 'source_prior', 'physical_transfer_receipt')]
    if not set(required).issubset(design['inputs']):
        raise ValueError('Every consumed finite-state input requires a hash')
    required_modules = {Path(__file__).name, 'phase3_c3_finite_full_worker_v1.py',
        'phase3_c3_finite_profile_core_v1.py', 'phase3_c3_exact_finite_gain_inference_v1.py',
        'phase3_c3_exact_finite_gain_inference_v2.py', 'phase3_c3_sparse_pixel_operator_v1.py'}
    if not required_modules.issubset(design['modules']):
        raise ValueError('Every finite-state numerical dependency requires a hash')
    for name, digest in design['inputs'].items():
        if sha(root/name) != digest:
            raise ValueError('Finite-state input changed: '+name)
    for name, digest in design['modules'].items():
        if sha(Path(__file__).resolve().parent/name) != digest:
            raise ValueError('Finite-state implementation changed: '+name)
    if not read(root/design['physical_transfer_receipt'])['all_checks_passed']:
        raise ValueError('Full physical transfer must precede finite-state inference')
    with np.load(root/design['layout'], allow_pickle=False) as z:
        D, counts, raw_weights = z['Dgroup'], z['rows'].T.ravel(), z['weight_sum'].T.ravel()
    with np.load(root/design['uv_weights'], allow_pickle=False) as z:
        groups, scale = len(z['uvw']), float(z['scale'])
    if int(counts.sum()) != design['paired_rows']:
        raise ValueError('Full finite-state row count changed')
    with np.load(root/design['reference_fits'], allow_pickle=False) as z:
        theta = np.column_stack([z[n+'_m30_source_and_knot'] for n in ('all', 'train0', 'train1')])
        gain = np.column_stack([z[n+'_m30_gain'] for n in ('all', 'train0', 'train1')])
    with np.load(root/design['source_prior'], allow_pickle=False) as z:
        prior = np.zeros((316, 316))
        prior[:315, :315] = z['prior0.01_mean1e-06_pixel_precision']
        prior[-1, -1] = 1/.01**2
    starts = list(range(0, groups, design['group_chunk']))
    identities = [dict(design_sha256=sha(dp), task=t, mapping_sha256=sha(root/design['mapping']),
        scope=design['scope']) for t in range(design['partitions'])]
    assigned = [starts[t::design['partitions']] for t in range(design['partitions'])]
    base = root/design['output']
    output = base/'aggregate'
    output.mkdir(parents=True, exist_ok=True)
    if any((output/n).exists() for n in ('moments.npz', 'fits.npz', 'completion.json')):
        raise ValueError('Finite-state aggregate output already exists')
    merged, raw_sum, direct_Q, merge = merge_partitions([base/f'task{t:02d}' for t in range(design['partitions'])],
        identities, assigned, counts, raw_weights, scale, D, theta, gain)
    aggregate_state = dict(identity=dict(design_sha256=sha(dp), reducer_sha256=sha(__file__)),
        assigned_starts=starts, completed_starts=starts, chunk_records=merge['chunk_records'],
        accumulated_compute_seconds=sum(r['seconds'] for r in merge['chunk_records']))
    checkpoint(output/'moments.npz', merged, raw_sum, direct_Q, aggregate_state)
    records, arrays = fit_state(merged, D, prior, theta, gain, gain_sigma=design['gain_sigma'])
    np.savez_compressed(output/'fits.npz', **arrays)
    result = dict(design_sha256=sha(dp), reducer_sha256=sha(__file__), merge=merge, records=records,
        all_checks_passed=merge['all_checks_passed'] and all(r['stationary'] for r in records),
        artifact_sha256={n: sha(output/n) for n in ('moments.npz', 'fits.npz')},
        paired_rows=int(merged.counts.sum()), structure_amplitude_optimized=False,
        finite_lens_state_fixed=True, is_marginal_evidence=False, mass_interval_established=False,
        source_and_gain_scope='All three fits and fixed evaluation at one registered finite lens state')
    atomic_json(output/'completion.json', result)
    if not result['all_checks_passed']:
        raise ValueError('Finite-state source/gain fitting has not reached the registered stationarity requirement')


if __name__ == '__main__':
    main()
