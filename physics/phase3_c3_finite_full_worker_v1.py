"""Fixed finite-lens 316-column moments, streamed with exact checkpoint resume.

This prepares the minimum finite-state experiment after full physical transfer.
It neither chooses a structure amplitude nor submits a job. Production consumes
an explicit, hashed finite-state design and the original whole-UV-group folds.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from phase3_c3_finite_profile_core_v1 import Moments
from phase3_c3_exact_finite_gain_inference_v2 import likelihood
from phase3_c3_sparse_pixel_operator_v1 import SparsePixelOperator


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path, value):
    temporary = path.with_suffix('.writing')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temporary, path)


def checkpoint(path, moments, raw_weights, direct_Q, state):
    """The symmetric real Gram needs only its upper triangle on disk."""
    tri = np.triu_indices(316)
    temporary = path.with_suffix('.writing')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, G_upper=moments.G[:, tri[0], tri[1]],
            h=moments.h, c=moments.c, counts=moments.counts,
            weight_sum=moments.weight_sum, raw_weight_sum=raw_weights,
            direct_control_Q=direct_Q, state_json=np.asarray(json.dumps(state)))
    os.replace(temporary, path)


def restore(path, identity, assigned, cells, controls):
    moments = Moments(cells)
    raw_weights = np.zeros(cells)
    direct_Q = np.zeros((controls, 2))
    state = dict(identity=identity, assigned_starts=assigned, completed_starts=[],
        chunk_records=[], accumulated_compute_seconds=0.)
    if path.exists():
        with np.load(path, allow_pickle=False) as arrays:
            previous = json.loads(str(arrays['state_json']))
            if previous['identity'] != identity or previous['assigned_starts'] != assigned:
                raise ValueError('Checkpoint identity or assigned UV-group partition changed')
            upper = arrays['G_upper']
            if upper.shape != (cells, 316*317//2):
                raise ValueError('Checkpoint real-Gram dimensions changed')
            tri = np.triu_indices(316)
            moments.G[:, tri[0], tri[1]] = upper
            moments.G[:, tri[1], tri[0]] = upper
            for name in ('h', 'c', 'counts', 'weight_sum'):
                value = arrays[name]
                if value.shape != getattr(moments, name).shape:
                    raise ValueError('Checkpoint moment shape changed: '+name)
                getattr(moments, name)[:] = value
            raw_weights = arrays['raw_weight_sum']
            direct_Q = arrays['direct_control_Q']
            if raw_weights.shape != (cells,) or direct_Q.shape != (controls, 2):
                raise ValueError('Checkpoint control dimensions changed')
            state = previous
    completed = state['completed_starts']
    records = state['chunk_records']
    if (completed != assigned[:len(completed)] or len(records) != len(completed)
            or [r['start'] for r in records] != completed
            or int(moments.counts.sum()) != sum(r['rows'] for r in records)):
        raise ValueError('Checkpoint coverage is not an exact prefix of this partition')
    if not all(np.isfinite(v).all() for v in (moments.G, moments.h, moments.c,
            moments.weight_sum, raw_weights, direct_Q)) or np.any(moments.counts < 0):
        raise ValueError('Nonfinite or invalid checkpoint statistics')
    return moments, raw_weights, direct_Q, state


def stream(output, identity, assigned, cells, Dgroup, theta, gain, provider,
           max_new_chunks=None, emit=True):
    """provider(start) supplies actual rows; cached real rows serve IO controls.

    theta/gain are fixed reference predictions for raw-residual checks, never
    fits or amplitude choices made while accumulating. A successful completed
    partition can be verified again without computing a row a second time.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    assigned = list(map(int, assigned))
    if len(set(assigned)) != len(assigned) or not assigned:
        raise ValueError('A nonempty unique chunk partition is required')
    theta, gain, Dgroup = map(np.asarray, (theta, gain, Dgroup))
    if (theta.ndim != 2 or theta.shape[0] != 316 or np.any(theta < 0)
            or gain.shape != (Dgroup.shape[1], theta.shape[1]) or cells != 2*len(Dgroup)):
        raise ValueError('Reference source/gain or registered cells changed')
    identity = {**identity, 'worker_sha256': sha(__file__)}
    target, done = output/'moments.npz', output/'completion.json'
    if done.exists():
        result = read(done)
        if (result['identity'] != identity or result['assigned_starts'] != assigned
                or not result['all_checks_passed'] or sha(target) != result['artifact_sha256']):
            raise ValueError('Completed finite-state partition identity changed')
        return result
    moments, raw_weights, direct_Q, state = restore(target, identity, assigned, cells, theta.shape[1])
    multiplier = np.exp(Dgroup@gain)
    new_chunks = 0
    for start in assigned[len(state['completed_starts']):]:
        if max_new_chunks is not None and new_chunks >= max_new_chunks:
            break
        began = time.monotonic()
        rows = provider(start)
        A, y, w, cell, rw = [np.asarray(rows[k]) for k in ('A', 'y', 'weight', 'cell', 'raw_weight')]
        if rw.shape != y.shape or np.any(rw <= 0) or not np.isfinite(rw).all():
            raise ValueError('Invalid original weights')
        moments.add(A, y, w, cell)
        raw_weights += np.bincount(cell, weights=rw, minlength=cells)
        for j in range(theta.shape[1]):
            prediction = (A@theta[:, j])*multiplier[cell//2, j]
            for fold in (0, 1):
                take = cell % 2 == fold
                direct_Q[j, fold] += np.dot(w[take], abs(prediction[take]-y[take])**2)
        record = dict(start=start, stop=int(rows['stop']), rows=len(y), seconds=time.monotonic()-began)
        state['completed_starts'].append(start)
        state['chunk_records'].append(record)
        state['accumulated_compute_seconds'] += record['seconds']
        checkpoint(target, moments, raw_weights, direct_Q, state)
        new_chunks += 1
        if emit:
            print(json.dumps(dict(completed_chunks=len(state['completed_starts']),
                assigned_chunks=len(assigned), **record)), flush=True)
    if state['completed_starts'] != assigned:
        return dict(state='checkpointed_partial_partition', identity=identity,
            completed_starts=state['completed_starts'], full_partition_complete=False)
    comparisons = []
    for j in range(theta.shape[1]):
        for fold in (0, 1):
            ids = np.flatnonzero((moments.counts > 0) & (np.arange(cells) % 2 == fold))
            value, _ = likelihood(theta[:, j], gain[:, j], Dgroup[ids//2],
                moments.G[ids], moments.h[ids], moments.c[ids])
            expected = float(direct_Q[j, fold])
            comparisons.append(dict(reference=j, fold=fold, compressed_Q=value,
                direct_Q=expected, relative_error=abs(value-expected)/max(1., abs(expected))))
    checks = dict(exact_partition=state['completed_starts'] == assigned,
        row_count=int(moments.counts.sum()) == sum(r['rows'] for r in state['chunk_records']),
        finite=all(np.isfinite(v).all() for v in (moments.G, moments.h, moments.c, moments.weight_sum)),
        raw_residual_controls=max(r['relative_error'] for r in comparisons) < 1e-10)
    result = dict(**state, checks=checks, all_checks_passed=all(checks.values()),
        paired_rows=int(moments.counts.sum()), raw_residual_controls=comparisons,
        artifact_sha256=sha(target), artifact_bytes=target.stat().st_size,
        structure_amplitude_selected=False, mass_interval_established=False)
    atomic_json(done, result)
    if not result['all_checks_passed']:
        raise ValueError('Finite-state partition failed its raw-row controls')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--design', type=Path, required=True)
    parser.add_argument('--task', type=int, required=True)
    args = parser.parse_args()
    path = args.design.resolve()
    root, design = path.parent, read(path)
    if design['scope'] != 'full_data_fixed_finite_state':
        raise ValueError('An explicit released full finite-state design is required')
    required_inputs = [design[k] for k in ('layout', 'uv_weights', 'observed',
        'mapping', 'reference_fits', 'physical_transfer_receipt')]
    if not set(required_inputs).issubset(design['inputs']):
        raise ValueError('Every consumed data or selection input must have a frozen hash')
    required_modules = {Path(__file__).name, 'phase3_c3_finite_profile_core_v1.py',
        'phase3_c3_exact_finite_gain_inference_v1.py', 'phase3_c3_exact_finite_gain_inference_v2.py',
        'phase3_c3_sparse_pixel_operator_v1.py'}
    if not required_modules.issubset(design['modules']):
        raise ValueError('Finite-state numerical dependencies must have frozen hashes')
    for name, digest in design['inputs'].items():
        if sha(root/name) != digest:
            raise ValueError('Finite-state input changed: '+name)
    for name, digest in design['modules'].items():
        if sha(Path(__file__).resolve().parent/name) != digest:
            raise ValueError('Finite-state implementation changed: '+name)
    transfer_name = design['physical_transfer_receipt']
    if transfer_name not in design['inputs'] or not read(root/transfer_name)['all_checks_passed']:
        raise ValueError('Full physical transfer must precede finite-state production')
    if args.task not in range(design['partitions']):
        raise ValueError('Unregistered partition')
    layout = np.load(root/design['layout'], allow_pickle=False)
    compact = np.load(root/design['uv_weights'], allow_pickle=False)
    observed = np.load(root/design['observed'], mmap_mode='r', allow_pickle=False)
    uvw, weights, frequency = compact['uvw'], compact['weight'], compact['frequency']
    scale = float(compact['scale'])
    labels, folds, offsets, D = [layout[k] for k in ('group_labels', 'fold', 'row_offsets', 'Dgroup')]
    if (not np.isfinite(scale) or scale <= 0 or len(offsets) != len(uvw)+1
            or int(offsets[-1]) != len(observed) or len(observed) != design['paired_rows']):
        raise ValueError('Full observed-row registration changed')
    operator = SparsePixelOperator(root/design['mapping'], dict(operator=design['operator']), field_batch=8)
    if operator.nfields != 316:
        raise ValueError('A complete finite-state 316-column map is required')
    with np.load(root/design['reference_fits'], allow_pickle=False) as arrays:
        theta = np.column_stack([arrays[n+'_m30_source_and_knot'] for n in ('all', 'train0', 'train1')])
        gain = np.column_stack([arrays[n+'_m30_gain'] for n in ('all', 'train0', 'train1')])
    chunk = int(design['group_chunk'])
    if chunk <= 0:
        raise ValueError('Positive whole-UV-group chunk size required')
    assigned = np.arange(0, len(uvw), chunk)[args.task::design['partitions']]

    def provider(start):
        stop = min(start+chunk, len(uvw))
        group_offset, IF = np.nonzero(weights[start:stop] > 0)
        raw = start+group_offset
        y = np.asarray(observed[int(offsets[start]):int(offsets[stop])], complex)
        if len(y) != len(raw) or np.any(labels[raw] < 0) or np.any(folds[raw] < 0):
            raise ValueError('Whole-UV-group paired-IF order changed')
        A = operator.forward(uvw[raw], frequency[IF]) if len(raw) else np.empty((0, 316), complex)
        rw = weights[raw, IF]
        return dict(A=A, y=y, weight=rw/scale**2, raw_weight=rw,
            cell=2*labels[raw]+folds[raw], stop=stop)

    identity = dict(design_sha256=sha(path), task=args.task,
        mapping_sha256=sha(root/design['mapping']), scope=design['scope'])
    result = stream(root/design['output']/f'task{args.task:02d}', identity, assigned,
        2*len(D), D, theta, gain, provider)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
