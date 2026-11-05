"""Conforming parametric P1 meshes for the straight, uniform arm reference."""
import math
import json

import numpy as np
from scipy.spatial import Delaunay

from .sim.tetmesh import TetMesh, orient_positively, select_largest_face_connected_component, tet_volumes


def arm_mesh(arm, material, refinement=1):
    """Extrude a constrained-by-verification triangulation of the three-bore disk.

    Every bore polygon edge must be present in the planar triangulation.
    Sorted global triangle indices give adjacent prisms the same face diagonal.
    Cap layers include the bore disks while central layers omit them.
    """
    if refinement not in (1, 2, 3):
        raise ValueError('Use arm reference refinement 1, 2 or 3.')
    d = arm.dimensions()
    length,r,b,cap = (d[k] for k in ('length','radius','chamber_radius','end_cap'))
    centers = arm.chamber_centers()
    degree = 8*refinement
    def ring(x,y,radius,n):
        angle = np.arange(n)*2*np.pi/n
        return np.column_stack([x+radius*np.cos(angle),y+radius*np.sin(angle)])
    points = list(ring(0,0,r,3*degree))
    hole_ids = []
    for x,y,_ in centers:
        start = len(points)
        points.extend(ring(x,y,b,degree))
        hole_ids.append(np.arange(start,start+degree))
    h = r/(2.5*refinement)
    for x in np.arange(-r,r,h):
        for y in np.arange(-r,r,h):
            if np.hypot(x,y)<r-.45*h and all(np.hypot(x-cx,y-cy)>b+.45*h for cx,cy,_ in centers):
                points.append([x,y])
    xy = np.asarray(points)
    triangles = np.sort(Delaunay(xy).simplices,axis=1)
    chamber = np.zeros(len(triangles),bool)
    for ids in hole_ids:
        inside = np.isin(triangles,ids).all(axis=1)
        if inside.sum()!=degree-2:
            raise ValueError('Bore polygon could not be preserved in the reference mesh. Increase wall spacing or refinement.')
        pairs = np.sort(triangles[inside][:,[0,1,1,2,2,0]].reshape(-1,2),axis=1)
        pairs,counts = np.unique(pairs,axis=0,return_counts=True)
        if set(map(tuple,pairs[counts==1])) != {tuple(sorted(edge)) for edge in zip(ids,np.roll(ids,-1))}:
            raise ValueError('Reference triangulation lost a chamber boundary edge.')
        chamber |= inside
    span = length-2*cap
    nz = max(4,math.ceil(span/h))
    if nz>160 or cap/h>40:
        raise ValueError('Arm aspect ratio exceeds reference mesh limits.')
    # Explicit base/fixture interfaces ensure clamp and distributed payload
    # regions retain the same physical dimensions as resolution changes.
    halfcap = max(1, math.ceil(cap/(2*h)))
    caps = np.linspace(0,cap,2*halfcap+1)
    zs = np.r_[caps, np.linspace(cap,length-cap,nz+1)[1:],length-cap+caps[1:]]
    vertices = np.vstack([np.column_stack([xy,np.full(len(xy),z)]) for z in zs])
    cells = []
    for k,(z1,z2) in enumerate(zip(zs,zs[1:])):
        middle = cap < (z1+z2)/2 < length-cap
        a,bottom, c = ((triangles[~chamber] if middle else triangles)+k*len(xy)).T
        aa,bb,cc = a+len(xy),bottom+len(xy),c+len(xy)
        cells.extend([np.column_stack(t) for t in [(a,bottom,c,cc),(a,bottom,bb,cc),(a,aa,bb,cc)]])
    tets = orient_positively(vertices,np.vstack(cells))
    volumes = tet_volumes(vertices,tets)
    if not np.isfinite(volumes).all() or np.min(volumes)<=0:
        raise ValueError('Degenerate element in the arm reference mesh.')
    _, selection = select_largest_face_connected_component(vertices,tets)
    if selection.component_count != 1:
        raise ValueError('Reference mesh is disconnected.')
    return TetMesh(vertices,tets,np.full(len(tets),material.E),np.full(len(tets),material.rho),
                   np.full(len(tets),material.nu),component_selection=selection)


def solve_structural(doc, refinement=1, max_iterations=40, stiffness_scale=1.):
    from dataclasses import replace
    from .arm_bench import active_setup
    from .materials.model import preset
    from .sim.tier2 import solve_static
    setup = active_setup(doc)
    if setup is None or setup.inputs[0].node_type!='MaterialAssign':
        raise ValueError('The parametric reference requires a uniform material arm.')
    material = preset(setup.inputs[0].params['preset'])
    if not .5 <= stiffness_scale <= 2.:
        raise ValueError('Reference stiffness scale must be between 0.5 and 2.')
    coeffs = {key: value * stiffness_scale if key in ('C10', 'C01', 'C20', 'C30')
              else value / stiffness_scale if key == 'D1' else value
              for key, value in material.coeffs.items()}
    material = replace(material, E=material.E * stiffness_scale, coeffs=coeffs)
    arm = setup.arm()
    mesh = arm_mesh(arm, material, refinement)
    model = material.model if material.model in ('neo_hookean','yeoh','mooney_rivlin') else 'neo_hookean'
    result = solve_static(mesh, doc.boundary_conditions(), model=model,coeffs=material.coeffs,max_iterations=max_iterations)
    if not np.isfinite(result.positions).all():
        raise ValueError('Reference solve diverged at candidate pressures.')
    return mesh,result


def solve_case(doc, refinement=1, stiffness_scale=1.):
    from .arm_bench import active_setup, tip_observable
    from .sim.tetmesh import outer_surface_faces
    mesh,result = solve_structural(doc,refinement,stiffness_scale=stiffness_scale)
    d = active_setup(doc).arm().dimensions()
    tip = tip_observable(mesh.vertices,outer_surface_faces(mesh.vertices,mesh.tets),result.positions,d['length'],d['radius'])
    return {'converged':bool(result.converged),'iterations':int(result.iterations),'tet_count':len(mesh.tets),
            'gradient_norm_N':float(result.gradient_norm),'tip':tip,'refinement':refinement,
            'component_selection':mesh.component_selection.to_dict(), 'stiffness_scale':stiffness_scale,
            'basis':'Conforming extruded polygonal arm, Tier 2 linear tetrahedra, static prescribed pressure on undeformed chamber normals.'}


STIFFNESS_CANDIDATES = (.5, .75, 1., 1.5, 2.)


def calibrate_reference(record, plan, observations, observation_id, cancelled):
    """Fit one effective stiffness to training specimens; evaluate the frozen choice on holdouts."""
    from .arm_bench import active_setup
    from .api.ws import _capturing_solver_notes
    from .tree.document import Document
    train = [r for r in observations['settled'] if r['split'] == 'calibration']
    held = [r for r in observations['settled'] if r['split'] == 'held_out']
    if len({tuple(row['inputs']) for row in train}) < 2 or not held:
        raise ValueError('Reference calibration needs two distinct training loads and a held-out specimen.')
    if len(train) + len(held) > 32:
        raise ValueError('Prepare a reference calibration dataset with at most 32 settled trials.')
    doc = Document.from_json(record.document.to_json())
    setup = active_setup(doc)
    cache = {}

    def evaluate(rows, scale):
        errors = []
        for row in rows:
            if cancelled():
                raise ValueError('Reference calibration cancelled.')
            key = (tuple(row['inputs']), scale)
            if key not in cache:
                p1, p2, p3, payload = row['inputs']
                for i, pressure in enumerate((p1, p2, p3), 1):
                    doc.set_param(setup.id, f'pressure_{i}', pressure)
                doc.set_param(setup.id, 'payload_g', payload)
                result, notes = _capturing_solver_notes(solve_case, doc, 1, scale)
                if not result['converged'] or result['tip']['status'] != 'computed':
                    raise ValueError(f"Unresolved reference at {row['trial']} and stiffness scale {scale}.")
                cache[key] = {**result, 'notes': notes}
            tip = cache[key]['tip']['predicted_mm']
            gap = float(np.linalg.norm(np.array(tip) - row['tip_mm']))
            errors.append({'specimen': row['specimen'], 'trial': row['trial'], 'tip_mm': tip,
                           'error_mm': gap, 'uncertainty_mm': row['uncertainty_mm']})
        return errors

    candidates = []
    for scale in plan['plan'].get('reference_stiffness_candidates', STIFFNESS_CANDIDATES):
        errors = evaluate(train, scale)
        score = np.mean([(r['error_mm'] / r['uncertainty_mm'])**2 for r in errors])
        candidates.append({'scale': scale, 'weighted_loss': float(score), 'trials': errors})
    best = min(candidates, key=lambda c: (c['weighted_loss'], abs(c['scale'] - 1)))
    scale = best['scale']
    return {'kind': 'calibration', 'observations_id': observation_id, 'plan_id': observations['plan_id'],
            'context': plan['context'], 'stiffness_scale': scale, 'candidates': candidates,
            'held_out_nominal': evaluate(held, 1.), 'held_out_fitted': evaluate(held, scale),
            'at_search_boundary': scale in (min(STIFFNESS_CANDIDATES), max(STIFFNESS_CANDIDATES)),
            'solves': [{'inputs': inputs, 'scale': s, 'result': v} for (inputs, s), v in cache.items()],
            'status': 'experimental_effective_stiffness'}


def numerical_study(record, inputs, cancelled):
    import itertools
    import time
    from .arm_bench import active_setup
    from .arm_model import fit_models
    from .arm_trials import arm_context, positive
    from .api.ws import _capturing_solver_notes
    from .tree.document import Document
    ctx = arm_context(record)
    maximum = positive(inputs.get('max_kpa'), 'numerical sweep maximum')
    payload = positive(inputs.get('payload_g'), 'numerical payload', True)
    if maximum>5 or payload>50:
        raise ValueError('The starter numerical study supports up to 5 kPa and 50 g.')
    doc = Document.from_json(record.document.to_json())
    setup = active_setup(doc)
    doc.set_param(setup.id,'payload_g',payload)
    fractions = [*itertools.product((0.,1.),repeat=3),(.2,.6,.4),(.75,.25,.5),(.4,.35,.7)]
    cases,rows = [],[]
    start = time.perf_counter()
    for i,fraction in enumerate(fractions):
        if cancelled():
            raise ValueError('Numerical study cancelled.')
        ps = np.array(fraction)*maximum
        for j,p in enumerate(ps,1):
            doc.set_param(setup.id,f'pressure_{j}',float(p))
        result,notes = _capturing_solver_notes(solve_case,doc,1)
        if not result['converged'] or result['tip']['status']!='computed':
            raise ValueError(f'Reference case {i+1} failed its equilibrium or tip check. Reduce pressure/payload or review geometry.')
        cases.append({'pressures_kpa':ps.tolist(),'payload_g':payload,'result':result,'solver_notes':notes})
        rows.append({'specimen':'numerical mesh r1','trial':str(i+1),'split':'calibration' if i<8 else 'held_out',
                     'inputs':[*ps,payload],'tip_mm':result['tip']['predicted_mm']})
    if cancelled():
        raise ValueError('Numerical study cancelled.')
    model = fit_models({'context':ctx,'plan':{'max_gauge_kpa':[maximum]*3,'max_payload_g':payload}},
                       {'settled':rows,'plan_id':None},None,numerical=True)
    model.update({'reference_cases':cases,'design_revision':record.revision_id,
                  'source':json.loads(record.document.to_json()),'total_study_seconds':time.perf_counter()-start,
                  'qualification':'Held-out cases use the same numerical reference discretization. Independent specimens and mesh sensitivity remain separate checks.'})
    return model
