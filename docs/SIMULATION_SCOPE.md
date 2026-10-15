# Which bodies were simulated?

The structured tetrahedral mesher retains the largest face-connected component,
ranked by tetrahedron count. This existing filter prevents small disconnected
mesh fragments from participating in a single-body solve. It can also remove
intended separated bodies, including pattern copies. Softcad does not infer
which removed components are debris and which are intended parts.

The result now records the observed component count and candidate, retained and
discarded tetrahedron counts and geometric volumes. Volumes are in mm³ in the
rest configuration. They are mesh volumes, not exact authored volumes or mass.
The filter and its tie behavior are unchanged.

## Reading the result

Solve, animation, material-comparison and structural-analysis displays show
known component removal beside their results. A baseline retains its own scope
evidence. An analysis that uses several meshes lists each observation separately;
those meshes are not added together as if they were one design.

When components were removed, estimates remain available but whole-design
qualification is withheld. Numerical convergence still says whether the solver
reached its numerical stopping condition; it does not mean every authored body
was solved. Retained HTML and Markdown reports carry the same scope limits.

When removal is known, animation uses the retained tetrahedral shell. It does not
interpolate motion onto discarded bodies. The normal editor view still shows
the full authored design.

No recorded removal means only that this filter retained all observed candidate
tetrahedra. Finite sampling may already have missed thin features or disconnected
parts. Missing selection data, including older/manual meshes and backends without
this measurement, is shown as unknown. It is not evidence of complete coverage.

## USD handoff

Nominal and solved USD exports include reserved component-selection metadata.
Unknown selection remains explicitly unknown. The record describes the rest
mesh, even when exported vertex positions are deformed.

The existing exported-surface versus simulation-volume comparison remains.
Matching volumes do not clear component omission: both exported representations
can describe the same retained body while leaving another body out.

This disclosure does not add multi-body mechanics, contact between separate
bodies, explicit body selection, physical validation or a complete numerical
accuracy contract. See WORKLOG.md for the validation performed and pending gates.
