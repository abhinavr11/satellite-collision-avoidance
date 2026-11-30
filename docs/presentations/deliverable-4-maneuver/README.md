# Deliverable 4 — the same burst, different burn times

Open `index.html` and press **F** for fullscreen, or insert `burn-timing.gif`
into the slide. The silent 1600×900 animation loops every 12 seconds.

Four synchronized views show the **same selected optimized impulse** applied to
Swarm A at four different epochs. A common countdown drives the views. Each burn
gets a brief thruster plume; the green deflected path develops afterward.
The
animation holds at the encounter so the final separations are easy to compare.
There is no overall slide heading.

| Burn epoch | Closest separation | Mean geometry with a 10 m collision distance | Pc at the original TCA |
| --- | ---: | --- | ---: |
| 180 s before the reference crossing | 33.7851 m | Miss | 0.0001000001 |
| 120 s before the reference crossing | 23.8605 m | Miss | 0.00609587 |
| 60 s before the reference crossing | 14.1258 m | Miss | 0.0723251 |
| 1 s before corrected TCA | 4.78120 m | Collision | 0.215575 |

The first three burn labels are relative to the saved reference crossing. The
corrected closest approach is at elapsed -0.007622 s, so the actual leads are
179.9924, 119.9924, and 59.9924 seconds. These differences are visually negligible.

The impulse is read from the saved selected result in `notebooks/check_in.ipynb`:
`[-0.00598031, 0.00503139, -0.16097879] m/s` in GCRS,
with magnitude approximately `0.16116839 m/s`. Its original optimum is the earliest
burn in the notebook's scan. This animation **retimes that same impulse**; it does
not claim four separately optimized maneuvers.

Only the first case meets the notebook's `Pc <= 1e-4` planning target. The 120 s and
60 s cases avoid collision in mean-path geometry but retain larger modeled
collision probabilities. Neither a geometric miss nor the original probability
target is a guarantee of safety.

The 1-second case is an added timing illustration, rather than one of the
notebook's nine scan epochs. Failed notebook optimizations at 48.76 or 30.01 s
are not treated as evidence of impact. An independent one-second linear-model
bound shows that even the full component-wise 0.5 m/s impulse box can produce at
most 5.4953 m separation at the original encounter, below the 10 m criterion.

## Calculations and visual framing

`compute_maneuvers.py` reconstructs the saved corrected curves, reads the selected
impulse from the notebook, and propagates paired nominal/perturbed states with
the same two-body + J2 model used there. Their difference supplies the maneuver
response, which is added to the saved corrected nominal path. Closest separation
is refined numerically near the original encounter. Covariance and encounter
plane remain fixed when recomputing Pc, matching the notebook's simplification.
The original selected burn reproduces `Pc = 1e-4` to numerical precision.

For clear animation, the displayed nominal encounter is locally linear in
relative position. The full maneuver response is retained. The long approach
along relative velocity is compressed using `4.5 asinh(x / 4.5)`; the lateral
coordinates are not rescaled. The camera and scale are shared by all four views.
The source geometry is therefore used for numerical readouts, while the displayed
approach is a schematic. The floor is a depth cue, not an Earth surface.

Compact gold and silver satellite marker vertices fit inside the illustrative
5 m per-object radii. Plumes symbolize instantaneous velocity impulses; they are
not finite-duration propulsion simulations. Contact rings indicate the geometric
collision criterion; no impact/breakup dynamics are modeled.

This remains a constructed Swarm A/C case study and a prototype maneuver model,
not an observed avoidance maneuver or a flight-ready planning result.

Rebuild using numpy, scipy, and Pillow:

```sh
python docs/presentations/deliverable-4-maneuver/compute_maneuvers.py
python docs/presentations/deliverable-4-maneuver/generate_maneuver.py
```

The renderer imports shared helpers from the adjacent deliverable 1 and 2
folders; keep those folders in the repo. `maneuver-results.json` records the
source hashes, impulse, trajectories, probabilities, and late-case bound.
`provenance.json` records the animation framing and timing.
