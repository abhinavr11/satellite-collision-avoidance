# Deliverable 3 — probability dilution

Open `index.html` and press **F** for fullscreen, or insert
`probability-dilution.gif` into your slide. The silent 1280×720 loop lasts
12 seconds at 20 frames per second.

The left panel shows an expanding Gaussian uncertainty cloud and a stationary
collision region. The right panel shows the corresponding collision probability,
with a moving point and vertical guide. The point and cloud pause together for
1.5 seconds at the calculated maximum, then continue into the amber dilution
region. There is no overall slide heading.

This is the **illustrative example already in Section 7 of
`docs/Collision_Avoidance_Simple_Guide.md`**, rather than an additional fitted
result on the Swarm encounter:

- Fixed predicted miss vector: `(50, 0)` metres.
- Fixed combined collision radius: `10 m`.
- Original covariance: `2500 I` square metres.
- Covariance multiplier: `k = 0.02 ... 10`.
- Standard deviation: `sigma = 50 sqrt(k)` metres.

The numerical maximum is approximately `k = 0.489863`, `sigma = 34.9951 m`,
and `Pc = 1.47162%`. Increasing covariance beyond this point spreads probability
away from the small collision disk. A lower calculated Pc under larger
uncertainty does not demonstrate that the actual encounter is safer.

The probability is calculated with the exact noncentral chi-square CDF for the
squared norm of an isotropic two-dimensional Gaussian. The generator independently
checks it against the repository's Gaussian collision-disk quadrature at five
scales, including the maximum. The peak is optimized numerically and included
exactly in the saved curve.

The camera and spatial scale remain fixed. The cloud's height and brightness use
a fixed fourth-root density mapping to keep its expanding shape visible; these
are visual encodings, not physical height or linear probability mass. The white
diamond marks the unchanged mean. Mint contours are at one and two standard
deviations. The broad cloud is cropped by the fixed viewport at large k. The red
collision disk and 50 m miss offset remain fixed throughout. The curve's horizontal
axis is logarithmic covariance scale, and its vertical axis is linear probability.

Rebuild with numpy, scipy, and Pillow:

```sh
python docs/presentations/deliverable-3-dilution/generate_dilution.py
```

The generator writes the GIF, peak-state PNG poster, CSV of the curve, and
`provenance.json` beside this README. No external assets or network access are
needed. The final second crossfades to the starting state for a smooth loop.
