# 3D trajectory correction — presentation loop

Open `index.html` and press **F** for fullscreen, or insert
`trajectory-correction.gif` directly into your presentation.
The silent 1280×720 GIF loops every 10 seconds.


The 3D view adds shaded satellite bodies, solar arrays, antennas, and a slowly
orbiting camera. Orange wireframe satellites preserve the original SGP4
predictions as the corrected models move toward the reference. Mint highlights
and large green error values mark the final improvement. Labels stay minimal.

| Satellite | Original error | Corrected error | Reduction |
| --- | ---: | ---: | ---: |
| Swarm A | 312.0166 m | 3.4245 m | 98.90% |
| Swarm C | 336.6418 m | 2.0711 m | 99.38% |

Both views use the actual three-dimensional GCRS prediction-minus-reference
vectors at the reference crossing (`elapsed_seconds=0`) in
`experiments/encounter_train_test/forecast_trajectories.csv`. The two scenes
share camera parameters, orientation, and scale. Perspective foreshortens
projected distances; readouts always use full 3D Euclidean errors.
The floor is a visual depth grid, 125 metres below the reference, with rings
100 metres apart. It is not an Earth surface or orbital plane.

The spacecraft are stylized, enlarged markers with solar arrays and antennas;
they are not scale models of Swarm hardware. The animation interpolates between
two saved predictions to illustrate a prediction update. This is not satellite
motion or an avoidance maneuver. Only measured endpoint errors appear.

This is a constructed, time-shifted Swarm A/C case, not a historical conjunction
or a general performance claim. GPS-based precise orbit estimates are the
reference. The model was fitted to earlier data; later reference positions
were used only for evaluation. All 720 saved test positions improve in this
particular interval, although the animation shows only the crossing.

Rebuild with Python, numpy, and Pillow:

```sh
python docs/presentations/deliverable-1-correction/generate_3d.py
```

The renderer uses local data and procedural geometry; it requires no downloaded
assets, network connection, browser, or GPU. It writes the GIF, final-state
poster, and metadata beside this README. Frame durations repeat 70/70/60 ms
(15 frames per second on average). The camera completes a periodic orbit,
returning to the same angle at the loop boundary.

The earlier flat version can still be rebuilt using `generate.py`; doing so
replaces the displayed GIF and poster with the 2D version.

Source: https://github.com/abhinavr11/satellite-collision-avoidance

Original data commit: `30c542b4454f0b22235c2ae95a183d2b1ccf7e73`.
The CSV hash and exact errors are retained in `provenance.json`.
