"""Retiming study using the notebook's selected optimized impulse, unchanged.

The earlier three cases clear the 10 m mean-geometry threshold; they are not
all claimed to meet the notebook's 1e-4 probabilistic planning target.
"""

import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from collision_probability.model import rtn_basis, design
from collision_probability.probability import collision_probability

NOTEBOOK = REPO / 'notebooks/check_in.ipynb'
SUMMARY = REPO / 'experiments/encounter_train_test/summary.json'
FORECAST = REPO / 'experiments/encounter_train_test/forecast_trajectories.csv'
ALIGNED = REPO / 'datasets/swarm_ac_shifted_v1/aligned_trajectories.csv'


def acceleration(r):
    mu, rearth, j2 = 3.986004418e14, 6378137., 1.08263e-3
    radius = np.linalg.norm(r)
    assert radius > rearth
    z2 = r[2] ** 2 / radius ** 2
    return (-mu * r / radius ** 3 + 1.5 * j2 * mu * rearth ** 2 / radius ** 5 *
            r * np.array([5 * z2 - 1, 5 * z2 - 1, 5 * z2 - 3]))


def propagate(state, begin, end):
    sol = solve_ivp(lambda t, y: np.r_[y[3:], acceleration(y[:3])], (begin, end), state,
                    method='DOP853', rtol=2e-11, atol=np.array([1e-3] * 3 + [1e-7] * 3),
                    max_step=20., dense_output=True)
    assert sol.success
    return sol


def main():
    summary = json.loads(SUMMARY.read_text())
    result = summary['encounter_results']['corrected_projected']
    tc = result['closest_approach']['elapsed_seconds']
    q = np.array(result['encounter_plane_basis'])
    b = np.array(result['plane_mean_m'])
    covariance = np.array(result['plane_covariance_m2'])
    notebook = json.loads(NOTEBOOK.read_text())
    selected = next(cell for cell in notebook['cells']
                    if 'Selected impulsive maneuver:' in ''.join(str(o.get('text', '')) for o in cell.get('outputs', [])))
    output = '\n'.join(''.join(o.get('text', [])) for o in selected['outputs'])
    match = re.search(r'Delta-v vector:\s*\[([^\]]+)\]', output)
    assert match
    dv = np.fromstring(match.group(1), sep=' ')
    assert dv.shape == (3,) and abs(np.linalg.norm(dv) - 0.16116839) < 1e-8

    with FORECAST.open() as file:
        rows = list(csv.DictReader(file))
    with ALIGNED.open() as file:
        origin = next(row for row in csv.DictReader(file) if float(row['elapsed_seconds']) == -180)
    times = np.r_[-180., [float(row['elapsed_seconds']) for row in rows]]
    curves = []
    for letter, name in [('a', 'Swarm-A'), ('c', 'Swarm-C')]:
        r = np.array([float(origin[f'swarm_{letter}_sgp4_{axis}_m']) for axis in 'xyz'])
        v = np.array([float(origin[f'swarm_{letter}_sgp4_v{axis}_m_s']) for axis in 'xyz'])
        model = summary['models'][name]
        x = design(model['fit_origin_shift_hours'])
        mean = x @ np.array(model['mean_coefficients_about_training_start']).T
        sigma = x @ np.array(model['sigma_coefficients_about_training_start']).T
        correction = mean ** 2 / (mean ** 2 + sigma ** 2) * mean
        initial = r + rtn_basis(r, v) @ correction
        positions = np.array([[float(row[f'swarm_{letter}_corrected_projected_{axis}_m'])
                               for axis in 'xyz'] for row in rows])
        curves.append(CubicSpline(times, np.vstack((initial, positions)), extrapolate=False))
    ca, cc = curves
    relative = ca(tc) - cc(tc)
    velocity = ca(tc, 1) - cc(tc, 1)
    assert np.linalg.norm(q.T @ relative - b) < 1e-5
    xaxis = velocity / np.linalg.norm(velocity)
    cases = []
    for label, burn in [('180 s', -180.), ('120 s', -120.), ('60 s', -60.), ('1 s', tc - 1)]:
        initial = np.r_[ca(burn), ca(burn, 1)]
        nominal = propagate(initial, burn, tc + 1.5)
        maneuvered = propagate(initial + np.r_[np.zeros(3), dv], burn, tc + 1.5)

        def displacement(t):
            return (maneuvered.sol(t)[:3] - nominal.sol(t)[:3]).T

        def new_relative(t):
            return ca(t) - cc(t) + displacement(t)

        fit = minimize_scalar(lambda t: float(np.linalg.norm(new_relative(t)) ** 2),
                              bounds=(tc - 0.5, tc + 0.5), method='bounded')
        miss = float(np.sqrt(fit.fun))
        delta = displacement(tc)
        mean_after = b + q.T @ delta
        pc = collision_probability(mean_after, covariance, summary['combined_radius_m'],
                                   rtol=2e-6, atol=1e-13)['pc']
        grid = np.unique(np.r_[np.linspace(burn, tc + 1.5,
                                           int(math.ceil((tc + 1.5 - burn) * 4)) + 1), tc])
        cases.append(dict(label=label, burn_time_s=burn, lead_time_s=tc - burn,
                          times_s=grid.tolist(), displacement_gcrs_m=displacement(grid).tolist(),
                          displacement_at_original_tca_m=delta.tolist(),
                          mean_after_m=mean_after.tolist(), predicted_pc_at_original_tca=pc,
                          minimum_separation_m=miss, new_tca_s=float(fit.x),
                          collision=miss <= summary['combined_radius_m']))
        print(label, 'miss', miss, 'Pc', pc, 'shift', delta, flush=True)
    assert [case['collision'] for case in cases] == [False, False, False, True]
    assert abs(cases[0]['predicted_pc_at_original_tca'] - 1e-4) < 2e-6

    # A separate linear-model bound: even the whole component-wise 0.5 m/s box
    # cannot clear 10 m with just one second left. Do not infer this from failed optimization.
    burn = tc - 1
    initial = np.r_[ca(burn), ca(burn, 1)]
    step = 1e-4
    phi = []
    for axis in range(3):
        perturbation = np.zeros(6); perturbation[3 + axis] = step
        plus = propagate(initial + perturbation, burn, tc).y[:3, -1]
        minus = propagate(initial - perturbation, burn, tc).y[:3, -1]
        phi.append((plus - minus) / (2 * step))
    phi = np.column_stack(phi)
    upper = np.linalg.norm(relative) + np.linalg.norm(phi, ord=2) * math.sqrt(3) * 0.5
    assert upper < summary['combined_radius_m']

    offset = np.array(cases[0]['displacement_at_original_tca_m'])
    yaxis = offset - np.dot(offset, xaxis) * xaxis
    yaxis /= np.linalg.norm(yaxis)
    basis = np.column_stack((xaxis, yaxis, np.cross(xaxis, yaxis)))
    assert np.allclose(basis.T @ basis, np.eye(3), atol=1e-12)
    data = dict(source='Retiming of the selected optimized impulse in notebooks/check_in.ipynb',
                sources={str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [NOTEBOOK, SUMMARY, FORECAST, ALIGNED]},
                delta_v_gcrs_m_s=dv.tolist(), delta_v_norm_m_s=float(np.linalg.norm(dv)),
                original_tca_s=tc, original_relative_gcrs_m=relative.tolist(),
                original_relative_velocity_m_s=velocity.tolist(), display_basis=basis.tolist(),
                combined_collision_distance_m=summary['combined_radius_m'],
                one_second_linear_upper_separation_bound_m=float(upper),
                cases=cases,
                interpretation='Same selected impulse retimed, not separately optimized at each epoch. '
                               'Three mean paths clear the 10 m geometry criterion; only the earliest '
                               'case reaches the original 1e-4 planning target. Maneuver response is '
                               'differential two-body+J2 propagation around the saved corrected '
                               'trajectory. Uncertainty and encounter plane are frozen. The one-second '
                               'case is an added what-if, not one of the notebook\'s nine scan epochs.')
    (HERE / 'maneuver-results.json').write_text(json.dumps(data, indent=2) + '\n')
    print('1 s component-bounded linear maximum-separation upper bound:', upper, flush=True)


if __name__ == '__main__':
    main()
