"""Convert audited MCX absorption grids to unit-power fluence-rate supervision."""
import argparse
import csv
import io
import hashlib
import json
import re
from pathlib import Path

import numpy as np

TARGETS = ('M1', 'DLPFC')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
        return h.hexdigest()


def safe(name):
    check(re.fullmatch(r'[A-Za-z0-9_-]+', name), 'unsafe identifier')
    return name


def convert(q, head, power, target, f, absorbed):
    labels, props = head['labels'], head['props']
    check(q.shape == labels.shape and q.dtype == np.float32, 'grid mismatch')
    check(np.isfinite(q).all() and q.min() >= 0 and power > 0, 'invalid power')
    volume = abs(np.linalg.det(head['affine_mm'][:3, :3])) * 1e-9
    integral = q.sum(dtype=np.float64) * volume
    check(0 < integral <= power * 1.00001 and abs(integral - absorbed) < power * 1e-7,
          'absorbed power mismatch')
    mu = props[:, 0][labels] * 1000.0
    valid = (labels != 0) & (mu > 0)
    check(not q[~valid].any(), "absorption outside supervised tissues")
    roi = head['roi_' + target]
    check(roi.any() and valid[roi].all(), 'unsupervised ROI')
    phi = np.zeros_like(q)
    np.divide(q, mu * power, out=phi, where=valid)
    actual = phi[roi].mean(dtype=np.float64)
    error = abs(actual - f) / max(abs(f), 1e-30)
    check(np.isfinite(phi).all() and f > 0 and error < 1e-6, 'ROI mismatch')
    return phi, dict(integrated_w=integral, reference_w=absorbed,
                     roi_reference=f, roi_recovered=actual, roi_relative_error=error,
                     supervised_voxels=int(valid.sum()))


def load_head(path, plan):
    if isinstance(plan, list):
        project = plan[0]['project']
        model, mats = project['model'], project['materials']
        affine = np.eye(4)
        affine[:3, :3] = np.asarray(model['direction']) @ np.diag(model['spacing_mm'])
        affine[:3, 3] = model['origin_mm']
        check(all(p['project']['model'] == model and p['project']['materials'] == mats
                  for p in plan), 'head changed during acquisition')
        expected = plan
    else:
        affine, mats = np.array(plan['affine'], dtype=float), plan['materials']
        expected = [dict(target=t, labels_sha256=plan['labels_sha256'],
                         roi_sha256=plan['roi_sha256'][t]) for t in TARGETS]
    check(affine.shape == (4, 4) and np.isfinite(affine).all() and
          abs(np.linalg.det(affine[:3, :3])) > 0 and
          np.array_equal(affine[3], [0, 0, 0, 1]), 'bad voxel affine')
    ids = [mat['label'] for mat in mats]
    check(len(ids) == len(set(ids)) and min(ids) >= 0 and max(ids) <= 255,
          'invalid optical table')
    props = np.zeros((1 + max(ids), 4))
    for mat in mats:
        props[mat['label']] = [mat[k] for k in ('mua_mm', 'mus_mm', 'g', 'n')]
    check(np.isfinite(props).all() and (props[:, :2] >= 0).all() and
          (np.abs(props[:, 2]) <= 1).all() and (props[ids, 3] > 0).all(),
          'invalid optical parameters')
    wavelengths = {float(mat['wavelength_nm']) for mat in mats}
    check(len(wavelengths) == 1, 'inconsistent wavelengths')
    with np.load(path, allow_pickle=False) as raw:
        labels = raw['labels']
        head = dict(labels=labels, affine_mm=affine, props=props,
                    roi_M1=raw['M1'], roi_DLPFC=raw['DLPFC'])
    check(labels.dtype == np.uint8 and labels.ndim == 3 and
          set(np.unique(labels)).issubset({0, *ids}), 'invalid labels')
    for t in TARGETS:
        roi = head['roi_' + t]
        check(roi.dtype == np.bool_ and roi.shape == labels.shape and roi.any(),
              'missing or invalid ROI')
    hashes = {k: digest(v) for k, v in head.items()}
    check({p['target'] for p in expected} == set(TARGETS), 'both ROI hashes required')
    for p in expected:
        check(p['labels_sha256'] == hashes['labels'] and
              p['roi_sha256'] == hashes['roi_' + p['target']], 'head digest mismatch')
    return head, hashes, wavelengths.pop()


def seeds(args, plan):
    for p in plan:
        job = safe(p['job_id'])
        base = args.timing / job
        path = base / 'seed_00.npy'
        data = json.loads((base / 'seed_00.json').read_bytes())
        src = p['project']['source']
        check(data['seed'] == p['timing_seed'] and data['job_id'] == job and
              data['plan_sha256'] == sha(args.plan) and data['q_sha256'] == sha(path)
              and data['roi_sha256'] == p['roi_sha256'] and data['study'] == 'timing'
              and data['power_w'] == src['power_w'] and data['photons'] > 0
              and abs(data['absorbed_power_w'] - data['integrated_w']) < 1e-7,
              'seed mismatch')
        yield job, p['target'], src, np.load(path, allow_pickle=False), data


def archives(args, subject, head, hashes):
    """Use physical IDs for identity checks and actual job IDs for Q lookup."""
    roots = dict(item.split('=', 1) for item in args.root)
    check(roots and len(roots) == len(args.root), 'missing or duplicate archive roots')
    with args.index.open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['subject_id'] == subject]
    check(rows and len({r['host'] for r in rows}) == 1 and rows[0]['host'],
          'empty index or mixed hosts')
    check(len({r['physical_job_id'] for r in rows}) == len(rows), 'duplicate physical poses')
    check(len({(r['target'], r['d_mm'], r['angle_mdeg']) for r in rows}) == len(rows),
          'duplicate pose keys')
    zeros = {r['target']: r['q_sha256'] for r in rows if int(r['d_mm']) == 0}
    check(all(r['zero_q_sha256'] == zeros[r['target']] for r in rows), 'zero mismatch')
    if args.job:
        rows = [r for r in rows if r['job_id'] in args.job]
        check(len(rows) == len(args.job), 'missing or duplicate selected jobs')
    for r in rows:
        job, target = safe(r['job_id']), r['target']
        check(target in TARGETS and r['roi_sha256'] == hashes['roi_' + target] and
              r['labels_sha256'] == hashes['labels'], 'index/head mismatch')
        root = Path(roots[r['phase']])
        folder = root / 'jobs' / subject / target / job
        path = root / 'fields' / subject / target / (job + '.npz')
        pose = json.loads((folder / 'pose.json').read_bytes())
        result = json.loads((folder / 'result.json').read_bytes())
        check(sha(path) == r['q_sha256'] == result['q_sha256'] and
              job == pose['job_id'] == result['job_id'] and
              pose.get('original_job_id', job) == r['physical_job_id'] and
              pose['subject_id'] == subject and pose['target'] == target and
              pose['qc_pass'] and pose['roi_sha256'] == r['roi_sha256'] and
              pose['mesh_sha256'] == r['mesh_sha256'], 'archive identity mismatch')
        distance = int(r['d_mm'])
        check(pose['radius_on_scalp_mm'] == distance and
              (pose['angle_deg'] * 1000 == int(r['angle_mdeg']) if distance else
               pose['angle_deg'] is None and r['angle_mdeg'] == ''), 'pose mismatch')
        check(result['n_seeds'] == int(r['n_seeds']) == len(set(result['seeds'])) and
              result['photons'] > 0 and
              np.isclose(result['F'], float(r['F']), rtol=1e-10, atol=0) and
              abs(result['absorbed_power_w'] - float(r['source_W'])) < 1e-7,
              'archive batch mismatch')
        with np.load(path, allow_pickle=False) as z:
            expected = dict(axes='XYZ', units='W/m^3', job_id=job, signature=result['sig'],
                            affine_ras_mm=head['affine_mm'], mesh_sha256=r['mesh_sha256'],
                            labels_sha256=hashes['labels'], roi_sha256=r['roi_sha256'],
                            seeds=result['seeds'], photons=result['photons'],
                            position_mm=pose['position_mm'], direction=pose['direction'],
                            disk_radius_mm=pose['radius_mm'], power_w=pose['power_w'],
                            wavelength_nm=pose['wavelength_nm'])
            for key, value in expected.items():
                check(np.array_equal(z[key], value), f'{job}: {key} mismatch')
            volume = abs(np.linalg.det(head['affine_mm'][:3, :3])) * 1e-9
            check(abs(z['voxel_volume_m3'].item() / volume - 1) < 1e-8, 'voxel volume mismatch')
            q = z['absorption_w_m3']
        data = dict(q_sha256=r['q_sha256'], seed=result['seeds'], photons=result['photons'],
                    F=float(r['F']), absorbed_power_w=result['absorbed_power_w'],
                    physical_job_id=r['physical_job_id'], pose_sha256=sha(folder / 'pose.json'),
                    result_sha256=sha(folder / 'result.json'))
        yield job, target, dict(pose, type='disk'), q, data


def publish(path, content):
    """Reuse identical completed files and never replace conflicting files."""
    if path.exists():
        if path.suffix in {'.json', '.jsonl'} and path.read_bytes().replace(b'\r\n', b'\n') == content:
            return
        check(sha(path) == hashlib.sha256(content).hexdigest(),
              f'{path.name} differs, choose a new output directory')
        return
    with path.open('xb') as f:
        f.write(content)


def as_bytes(array=None, **arrays):
    stream = io.BytesIO()
    if array is not None:
        np.save(stream, array, allow_pickle=False)
    else:
        np.savez_compressed(stream, **arrays)
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject', required=True, action='append')
    parser.add_argument('--scope', required=True, choices=['development'])
    for name in ('out', 'input', 'plan'):
        parser.add_argument('--' + name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--timing', type=Path)
    source.add_argument('--index', type=Path)
    parser.add_argument('--root', action='append', default=[], metavar='PHASE=PATH')
    parser.add_argument('--job', action='append', help='Select an archived job, repeat as needed')
    args = parser.parse_args()
    check(len(set(args.subject)) == len(args.subject), 'duplicate subjects')
    if args.timing or args.job:
        check(len(args.subject) == 1, 'one subject required for timing or specific jobs')
    check(args.index or not (args.job or args.root), 'index required for job or root')
    if len(args.subject) > 1:
        check(args.input.is_dir() and args.plan.is_dir(), 'provide per-subject input directories')
    if args.timing:
        check(args.plan.is_file(), 'timing requires a single plan file')

    out = args.out
    (out / 'heads').mkdir(exist_ok=True, parents=True)
    (out / 'fields').mkdir(exist_ok=True)
    rows, audits, heads, seen = [], [], {}, set()
    for subject in map(safe, args.subject):
        path = args.input / (subject + '.npz') if args.input.is_dir() else args.input
        meta = args.plan / (subject + '.json') if args.plan.is_dir() else args.plan
        plan = json.loads(meta.read_bytes())
        if isinstance(plan, list):
            plan = [p for p in plan if p['subject_id'] == subject]
        check(plan, 'subject missing')
        head, hashes, wavelength = load_head(path, plan)
        head_name = 'heads/' + subject + '.npz'
        publish(out / head_name, as_bytes(**head))
        heads[subject] = dict(plan_sha256=sha(meta), input_sha256=sha(path),
                              head_sha256=sha(out / head_name))
        if args.timing:
            check(isinstance(plan, list) and meta == args.plan, 'provide a single job plan file')
            items = seeds(args, plan)
        else:
            items = archives(args, subject, head, hashes)
        for job, target, src, q, data in items:
            check(job not in seen, 'duplicate job')
            seen.add(job)
            check(src['type'] == 'disk' and src['wavelength_nm'] == wavelength and
                  src['radius_mm'] > 0 and np.shape(src['position_mm']) == (3,) and
                  np.isfinite(src['position_mm']).all() and np.shape(src['direction']) == (3,) and
                  abs(np.linalg.norm(src['direction']) - 1) < 1e-6, 'bad source')
            phi, qc = convert(q, head, src['power_w'], target, data['F'], data['absorbed_power_w'])
            name = 'fields/' + job + '.npy'
            publish(out / name, as_bytes(phi))
            rows.append(dict(subject=subject, id=job, head=head_name, field=name,
                             position_mm=src['position_mm'], direction=src['direction'],
                             radius_mm=src['radius_mm'], wavelength_nm=src['wavelength_nm'],
                             power_w=1.0, photons=data['photons'], target=target, split='train'))
            audit = dict(id=job, q_sha256=data['q_sha256'], seed=data['seed'],
                         field_sha256=sha(out / name), **qc)
            if args.index:
                audit.update(data)
            audits.append(audit)
            print(job, json.dumps(qc), flush=True)
    if args.timing:
        report = dict(**heads[args.subject[0]], checks=audits)
    else:
        report = dict(index_sha256=sha(args.index), heads=heads, checks=audits)
    publish(out / 'audit.json', json.dumps(report, indent=2, allow_nan=False).encode())
    manifest = ''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows)
    publish(out / 'manifest.jsonl', manifest.encode())


if __name__ == '__main__':
    main()
