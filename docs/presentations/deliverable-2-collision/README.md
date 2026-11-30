# Deliverable 2 — 3D collision comparison

Open `index.html` and press **F** for fullscreen, or insert
`collision-comparison.gif` into your slide. The silent 1280×720 animation loops
every 10 seconds. There is no large heading.


The cinematic rendering adds beveled gold and silver spacecraft, individually
shaded solar cells, soft projected shadows, extruded stages, subtle glowing trails,
spatial contact rings, and a lower camera angle with a gentle orbit and dolly.
Satellite centers and numerical results remain data-derived.

Three side-by-side views show the original SGP4 mean paths, our gated corrected
mean paths, and the GPS-based reference paths. Two procedural 3D satellites
approach, then freeze at closest approach. The baseline remains separated;
contact indicators highlight overlapping collision envelopes in the other views.

| View | Closest separation | Geometry under the 10 m threshold |
| --- | ---: | --- |
| SGP4 | 107.794009 m | Miss |
| Ours | 4.629264 m | Collision |
| GPS reference | 0.286440 m | Collision |

The 10 m threshold is the sum of the illustrative 5 m radius per object. It is
not a measured spacecraft dimension. The decorative satellite meshes are
stylized and enlarged; their visual shapes do not determine the outcome.

The source is the same selected three-minute-lead experiment used in deliverable
1: `experiments/encounter_train_test/forecast_trajectories.csv` and `summary.json`.
Cubic splines reconstruct the saved positions. The renderer verifies their
continuous closest approaches against the saved numerical results before
rendering. No trajectories are invented or adjusted to force contact.

Each view subtracts its moving pair midpoint and applies the same fixed rigid
rotation, preserving the complete three-dimensional relative geometry. All
panels share camera parameters and spatial scale. The camera moves gently to
make depth visible. The floor is a visual depth grid, not an Earth surface.

Playback aligns each method to its own closest approach: the physical interval
from 0.9 seconds before closest approach to closest approach is slowed down,
then held. The SGP4 closest approach occurs at elapsed +1.735485 s; ours at
-0.007622 s; the reference at approximately 0 s. Panel times therefore differ
slightly at matched animation frames. Live distances use the displayed positions.
The contact highlight indicates the threshold condition; no impact physics,
breakup, or post-collision motion is simulated. Faint paths show the original
kinematic trajectories.

This is a constructed, time-shifted Swarm A/C encounter, not an observed historical
collision. The GPS-based precise orbits supply the binary reference label in this
constructed case. The collision labels describe mean-path geometry under the
stated radius assumptions, not 100% collision probabilities. The saved probability
estimates are 1.101% for the frozen-budget SGP4 baseline and 21.741% for the corrected
forecast; this GIF deliberately illustrates geometry. One selected encounter does
not establish general forecast accuracy or probability calibration.

To rebuild, install Pillow, numpy, and scipy, then run from the repository:

```sh
python docs/presentations/deliverable-2-collision/generate_collision.py
```

The renderer uses `cinematic_renderer.py` for the shaded meshes and stage, and
imports shared drawing utilities from the adjacent `deliverable-1-correction`
folder. Both folders should remain in the repository.
Generation requires no remote assets, browser, or GPU. `provenance.json` records
the source hashes, exact closest approaches, and visualization choices.
