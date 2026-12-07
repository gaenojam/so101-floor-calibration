"""Analyze the published sweeps against the original local MuJoCo binary."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OFFSETS = np.array([4.953957308760843, -5.049010289230081, 3.778730174982702])
MASKS = [''.join(bits) for bits in itertools.product('01', repeat=3)]


def load_sweep(name):
    header, *rows = map(json.loads, (HERE.parent / name).read_text().splitlines())
    return header['joint_order'], np.array([row['q_rad'] for row in rows]), np.array([row['segment'] for row in rows])


def unique_poses(q):
    return np.sort(np.unique(np.rint(np.rad2deg(q[:, :5])), axis=0, return_index=True)[1])


def jacobian(heights, q, axes, step_deg):
    columns = []
    for axis in axes:
        delta = np.zeros(q.shape[1])
        delta[axis] = np.deg2rad(step_deg)
        columns.append((heights(q + delta) - heights(q - delta)) / (2 * step_deg))
    return np.column_stack(columns)


def compute(model_path):
    import mujoco as mj

    names, q, segments = load_sweep('validation_sweep.jsonl')
    fit_names, fit, fit_segments = load_sweep('fit_sweep.jsonl')
    assert names == fit_names and len(q) == 496 and len(fit) == 578
    model = mj.MjModel.from_binary_path(str(model_path))
    data = mj.MjData(model)
    addresses = [model.joint(name).qposadr.item() for name in names]
    floor = model.geom('floor').id
    base = model.joint('shoulder_pan').id
    fingers = [i for i in range(model.ngeom)
               if model.geom(i).name.startswith(('fixed_jaw_box', 'fixed_rubber_pad'))
               and (model.geom_contype[i] | model.geom_conaffinity[i])]
    assert fingers

    def evaluate(poses):
        results = []
        for pose in poses:
            data.qpos[addresses] = pose
            mj.mj_kinematics(model, data)
            candidates = []
            for finger in fingers:
                pair = np.zeros(6)
                height = mj.mj_geomDistance(model, data, finger, floor, 1., pair)
                radius = np.linalg.norm(pair[:2] - data.xanchor[base, :2])
                candidates.append((height, radius))
            height, radius = min(candidates, key=lambda pair: pair[0])
            results.append((height * 1000, radius * 100))
        return np.array(results)

    def heights(poses):
        return evaluate(poses)[:, 0]

    errors = []
    for mask in MASKS:
        delta = np.zeros(6)
        delta[1:4] = np.deg2rad(OFFSETS * np.array(list(mask), dtype=int))
        errors.append(heights(q + delta))
    errors = np.column_stack(errors)
    keep = unique_poses(q)
    assert len(keep) == 323
    assert np.allclose(np.abs(errors[keep][:, [0, -1]]).mean(axis=0), [7.61, 3.24], atol=.01)
    corrected = q.copy()
    corrected[:, 1:4] += np.deg2rad(OFFSETS)
    before = jacobian(heights, q, range(5), .1)
    after = jacobian(heights, corrected, range(5), .1)
    radius = evaluate(q)[:, 1]
    with (HERE / 'validation_samples.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sample', 'segment', 'kept_1deg', 'radius_cm']
                        + [f'{name}_deg' for name in names]
                        + ['before_mm', 'after_mm']
                        + [f'{phase}_{name}_mm_per_deg' for phase in ('before', 'after') for name in names[:5]]
                        + [f'offset_{mask}_mm' for mask in MASKS])
        flags = np.isin(np.arange(len(q)), keep)
        for i in range(len(q)):
            writer.writerow([i+1, segments[i], int(flags[i]), radius[i], *np.rad2deg(q[i]),
                             errors[i, 0], errors[i, -1], *before[i], *after[i], *errors[i]])

    # Recreate the optimizer's per-pass degree bins, cap and residual weights.
    weighted_rows = []
    dedup_rows = []
    for segment in np.unique(fit_segments):
        group = fit[fit_segments == segment]
        group = group[unique_poses(group)]
        dedup_rows.extend(group)
        if len(group) >= 5:
            selected = group[np.linspace(0, len(group)-1, min(60, len(group)), dtype=int)]
            weighted_rows.extend(zip(selected, np.full(len(selected), 1 / np.sqrt(len(selected)))))
    identification = []
    for label, poses, weights in [
        ('optimizer', np.array([row for row, _ in weighted_rows]), np.array([w for _, w in weighted_rows])),
        ('dedup_per_pass', np.array(dedup_rows), None), ('all', fit, None),
    ]:
        poses = poses.copy()
        poses[:, 1:4] += np.deg2rad(OFFSETS)
        residual = heights(poses)
        step = .0001
        # The original solver used a forward difference in radians.
        jac = np.column_stack([(heights(poses + delta) - residual) / step
                               for delta in np.eye(6)[1:4] * step])
        if weights is not None:
            jac *= weights[:, None]
        _, singular, vt = np.linalg.svd(jac, full_matrices=False)
        identification.append(dict(dataset=label, n=len(jac), singular=singular.tolist(),
                                   condition=float(singular[0]/singular[-1]), rank=int(np.linalg.matrix_rank(jac)),
                                   correlation=np.corrcoef(jac.T).tolist(), right_vectors=vt.tolist()))
    (HERE / 'identification.json').write_text(json.dumps(dict(
        model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        mujoco_version=mj.__version__, results=identification), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='Original model.mjb')
    compute(parser.parse_args().model)
