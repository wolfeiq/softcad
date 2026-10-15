# Automatic geometry bounds

Softcad needs a finite region in which to sample a preview, surface mesh or
simulation mesh. A finite search near the origin cannot prove that a distant
copy is absent. For example, three separated patterned boxes can contain one
complete box near the origin while the other two lie outside the first search.

Supported authored fields therefore carry an outer envelope of their sublevel
sets. The envelope is propagated through supported Boolean operations,
translations, rotations, positive scales, reflections and finite patterns.
Material assignment and feature provenance retain it. All authored copies
contribute to a pattern's envelope. Explicit Python meshing bounds still take
precedence when supplied.

This metadata is separate from the hydrostatic model and from physical
qualification. It says where supported geometry can exist; it does not establish
mesh accuracy, a signed-distance metric, wall thickness, fabrication tolerances,
clearance, or physical stability.

## Supported and unknown geometry

The initial primitive coverage is box, sphere, cylinder, cone and torus.
The cone's existing field is not an exact signed distance, but its formula still
has a conservative outer envelope. Shell and Offset request the appropriate
field levels rather than assuming that their parameters are metric padding.
Positive nonuniform scale adjusts the field level as well as the coordinates.

An intersection can use a bounded operand even when its other operand is an
unbounded half-space. A subtraction can use its left operand's envelope.
A union needs envelopes for both operands. Unsupported callable fields,
sketch-derived extrusions/revolutions/lofts/sweeps, nonlinear warps and
unsupported or traced parameters retain unknown bounds. Patterns of those
unknown sources also retain unknown bounds; this increment does not establish
complete coverage for every authoring feature.
Replacing a field callable invalidates its envelope and dependent compositions.

When no supported envelope is available, automatic meshing retains the legacy
coarse search. That search is a heuristic: a clear sampled boundary does not
prove that all disconnected parts or thin features have been found. Python
callers can supply explicit bounds when they know the intended sampling region.

## Sampling remains finite

The surface mesher adds its numerical sampling margin to the authored envelope.
The structured simulation-mesh bounds use the envelope directly with outward
floating-point rounding; they do not shrink it back to occupied coarse samples.
This changes grid placement relative to the older sampled bounds and requires
numerical revalidation of affected analyses.

Mass-property estimates use a separate partial-cell sampler. Two grids can
agree while both miss a thin strut inside a complete envelope. The mass report
therefore keeps the estimates and observed grid gaps, but leaves total error
unknown. Neither an empty sampled boundary nor agreement between two grids
verifies those estimates.

A correct outer envelope does not guarantee that a finite grid resolves every
part. Widely separated copies share the sampling budget, so small components,
thin walls and gaps can still be missed. Inspect the actual exported geometry
and choose an appropriate resolution. Outward endpoint rounding is a numerical
margin, not a bound on accumulated evaluator error or physical uncertainty.

The structured tetrahedralizer also retains its existing largest-connected-body
filter. Correct bounds alone do not add multi-body structural simulation or
guarantee that every disconnected part appears in a simulation mesh.
Its observed component removal now travels with results, reports and USD files;
see [simulation scope](SIMULATION_SCOPE.md). Missing metadata remains unknown.

For Python inspection, `field.sublevel_bounds()` returns immutable lower/upper
coordinate tuples, or `None` when no supported envelope is available.
`field.sublevel_bounds(level)` requests an envelope of `field(points) <= level`;
negative levels may conservatively reuse a larger level-zero envelope.
