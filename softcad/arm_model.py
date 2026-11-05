"""Experimental small-deflection arm surrogate and bounded inverse positioning."""
import platform
import time

import numpy as np
from scipy.optimize import minimize


def mechanics(context, x):
    """Linearized clamped beam with eccentric end forces, axial weight and extension.

    Millimetres, N and MPa. The tip moment acts over the bore length. The
    solid distal cap translates with its tangent. Only the initial vertical
    configuration is represented. Lateral gravity, buckling and contact need
    the independent large-deformation reference solver.
    """
    d = context['dimensions']
    r, b, off, length, cap = [d[k] for k in ('radius','chamber_radius','chamber_offset','length','end_cap')]
    span = length-2*cap
    a = np.pi*b*b
    area = np.pi*r*r-3*a
    inertia = np.pi*r**4/4 - 3*np.pi*b**4/4 - 1.5*a*off**2
    e = context['E_pa'] / 1e6
    pressure_force = x[:,:3] * .001 * a
    angles = np.arange(3)*2*np.pi/3
    moment = -pressure_force @ (off*np.column_stack([np.cos(angles), np.sin(angles)]))
    bend = moment * (span**2/2 + span*cap) / (e*inertia)
    body_volume = area*span + 2*cap*np.pi*r*r
    weight = context['gravity'] * (x[:,3]/1000 + .5*body_volume*1e-9*context['density_kg_m3'])
    axial = pressure_force.sum(axis=1)*span/(e*area) - weight*(span/area + 2*cap/(np.pi*r*r))/e
    return np.column_stack([bend, axial+length])


def features(u, weights, bias):
    return np.column_stack([np.ones(len(u)), u, np.tanh(u@weights+bias)])


def support_weights(calibration, query):
    """Barycentric weights prove interpolation within measured load combinations."""
    from scipy.optimize import linprog
    n = len(calibration)
    result = linprog(np.zeros(n), A_eq=np.vstack([np.ones(n),calibration.T]),
                     b_eq=np.r_[1.,query], bounds=(0,1), method='highs')
    return result.x if result.success else None


def fit_models(plan_entry, observations, observation_id, *, numerical=False, stiffness_scale=1.):
    start = time.perf_counter()
    rows = observations['settled']
    train = [v for v in rows if v['split']=='calibration']
    held = [v for v in rows if v['split']=='held_out']
    if len(train) < 6 or not held:
        raise ValueError('At least six settled calibration trials and an independent held-out specimen are required.')
    x = np.array([v['inputs'] for v in train])
    y = np.array([v['tip_mm'] for v in train])
    if len(np.unique(x[:,:3],axis=0)) < 6 or np.linalg.matrix_rank(x[:,:3]-x[:,:3].mean(axis=0)) < 3:
        raise ValueError('Calibration must excite all three independent chambers in at least six pressure combinations.')
    plan, ctx = plan_entry['plan'], plan_entry['context']
    mechanics_context = {**ctx, 'E_pa': ctx['E_pa'] * stiffness_scale}
    scale = np.array([*plan['max_gauge_kpa'], max(1.,plan['max_payload_g'])])
    u = x/scale
    rng = np.random.default_rng(3511)
    weights, bias = rng.normal(size=(4,12)), rng.normal(size=12)
    f = features(u,weights,bias)
    # Convex mixtures give collocation conditions inside the calibration
    # envelope. With the quadratic bending / affine axial shape ansatz, the
    # normalized linear equilibrium residual has units of equivalent tip mm.
    mix = rng.uniform(size=(96,1))
    xc = mix*x[rng.integers(len(x),size=96)] + (1-mix)*x[rng.integers(len(x),size=96)]
    fc = features(xc/scale,weights,bias)
    origin = np.array([0.,0.,ctx['dimensions']['length']])
    reg = np.eye(f.shape[1])*.001
    uncertainty = np.ones(len(train)) if numerical else np.array([v['uncertainty_mm'] for v in train])
    importance = (uncertainty.min()/uncertainty)[:,None]
    def solve(extra, target):
        a = np.vstack([f*importance,extra,reg])
        b = np.vstack([(y-origin)*importance,target,np.zeros((len(reg),3))])
        return np.linalg.lstsq(a,b,rcond=None)[0]
    w_data = solve(fc[:0],np.empty((0,3)))
    physics_weight = np.sqrt(.1*np.sum(importance**2)/len(fc))
    collocation_tip = mechanics(mechanics_context, xc)
    w_pinn = solve(fc*physics_weight,(collocation_tip-origin)*physics_weight)
    xh = np.array([v['inputs'] for v in held])
    yh = np.array([v['tip_mm'] for v in held])
    def metrics(values):
        e = np.linalg.norm(values-yh,axis=1)
        return {'rms_mm':float(np.sqrt(np.mean(e**2))), 'worst_mm':float(e.max()),
                'median_mm':float(np.median(e)), 'per_trial_mm':e.tolist()}
    fh = features(xh/scale,weights,bias)
    predicted = fh@w_pinn+origin
    pinn = metrics(predicted)
    support = [support_weights(u,v/scale) is not None for v in xh]
    eps = 1e-5
    probe = u.mean(axis=0)
    finite_difference = np.stack([((features((probe+di)[None],weights,bias)-features((probe-di)[None],weights,bias))
                           @ w_pinn)[0]/(2*eps) for di in np.eye(4)*eps])
    jac = w_pinn[1:5]+(weights*(1-np.tanh(probe@weights+bias)**2))@w_pinn[5:]
    latency_start = time.perf_counter()
    for _ in range(100):
        features(probe[None],weights,bias)@w_pinn
    latency = (time.perf_counter()-latency_start)*1e4
    return {'kind':'model','observations_id':observation_id,'plan_id':observations['plan_id'],
            'context':ctx,'scale':scale.tolist(),'origin':origin.tolist(),'weights':weights.tolist(),
            'bias':bias.tolist(),'output':w_pinn.tolist(),'data_only_output':w_data.tolist(),
            'calibration_inputs':np.unique(u,axis=0).tolist(), 'held_out_trial_ids':[[v['specimen'],v['trial']] for v in held],
            'held_out_inside_support':support, 'pinn':pinn, 'reduced_beam':metrics(mechanics(mechanics_context,xh)),
            'stiffness_scale':stiffness_scale, 'evaluation':[
                {'specimen': row['specimen'], 'trial': row['trial'], 'inputs': row['inputs'],
                 'observed_tip_mm': row['tip_mm'], 'predicted_tip_mm': tip.tolist(),
                 'signed_error_mm': (tip-actual).tolist(), 'uncertainty_mm': row.get('uncertainty_mm')}
                for row, tip, actual in zip(held, predicted, yh)],
            'data_only':metrics(fh@w_data+origin), 'base_position_residual_mm':0.,
            'equilibrium_residual_rms_equivalent_mm':float(np.sqrt(np.mean((fc@w_pinn+origin-collocation_tip)**2))),
            'derivative_check_max_abs':float(np.max(np.abs(jac-finite_difference))), 'mean_inference_ms':latency,
            'elapsed_s':time.perf_counter()-start,'hardware':platform.machine()+' '+platform.processor(),
            'evidence_source':'numerical_reference' if numerical else 'imported_specimen_measurements',
            'held_out_tolerances_met':None if numerical else bool(all(support) and pinn['rms_mm']<=plan['max_held_out_rms_tip_error_mm']
                                            and pinn['worst_mm']<=plan['max_held_out_worst_tip_error_mm']),
            'status':'experimental_offline','architecture':'12 fixed tanh hidden units, fitted output layer; clamped quadratic transverse and affine axial shape, linearized equilibrium residual. Single upright geometry.'}


def predict(model, inputs):
    u = np.asarray(inputs,dtype=float)/model['scale']
    if u.shape!=(4,) or not np.isfinite(u).all() or support_weights(np.array(model['calibration_inputs']),u) is None:
        raise ValueError('Requested pressures and payload lie outside measured interpolation support.')
    return _evaluate(model,u).tolist()


def _evaluate(model,u):
    return features(u[None],np.array(model['weights']),np.array(model['bias']))[0]@model['output']+model['origin']


def centerline(model, tip):
    """Kinematic reconstruction from the learned tip under the original shape ansatz."""
    length = model['context']['dimensions']['length']
    clamp = model['context']['dimensions']['end_cap'] / 2
    fraction = np.linspace(0., 1., 21)
    shape = np.column_stack([tip[0]*fraction**2, tip[1]*fraction**2,
                             clamp + (tip[2]-clamp)*fraction])
    # Preserve the actual fixed region between the base and clamp plane.
    return [[0.,0.,0.], *shape.tolist()]


def workspace_points(model, model_id, payload):
    """Sample an interpolated pressure grid at one payload. Preserve pressure-to-tip pairs."""
    import itertools
    cloud = np.array(model['calibration_inputs'])
    scale = np.array(model['scale'])
    if not np.isfinite(payload) or not cloud[:,3].min() <= payload/scale[3] <= cloud[:,3].max():
        raise ValueError('Choose a payload inside the fitted range.')
    axes = [np.linspace(low, high, 5) for low, high in zip(cloud.min(axis=0)[:3],cloud.max(axis=0)[:3])]
    # Include observed states so even a sparse or oblique range has useful samples.
    points = {tuple(v[:3]) for v in cloud if v[3] == payload/scale[3]}
    points.update(itertools.product(*axes))
    rows = []
    for point in sorted(points):
        u = np.r_[point, payload/scale[3]]
        if support_weights(cloud, u) is not None:
            rows.append({'pressure_kpa':(u[:3]*scale[:3]).tolist(), 'tip_mm':_evaluate(model,u).tolist()})
    if not rows:
        raise ValueError('No supported grid points at this payload. Try a measured payload.')
    return {'kind':'workspace', 'model_id':model_id, 'payload_g':payload, 'points':rows,
            'evidence_source':model['evidence_source'], 'status':'sampled_experimental_predictions'}


def position_plan(model, model_id, target, payload, duration, steps):
    target = np.asarray(target,dtype=float)
    if (target.shape!=(3,) or not np.isfinite(target).all() or not np.isfinite(payload)
            or payload<0 or not 1<=duration<=3600 or not 2<=steps<=101):
        raise ValueError('Enter a finite XYZ target, nonnegative payload, 1–3600 seconds and 2–101 samples.')
    cloud = np.array(model['calibration_inputs'])
    scale = np.array(model['scale'])
    zero = np.array([0.,0.,0.,payload])/scale
    start = support_weights(cloud,zero)
    if start is None:
        raise ValueError('The proposed schedule needs a measured zero-pressure starting condition at this payload.')
    def objective(mix):
        return float(np.sum((_evaluate(model,mix@cloud)-target)**2))
    constraints = [{'type':'eq','fun':lambda w: w.sum()-1}]
    if np.ptp(cloud[:,3]) > 1e-10:
        constraints.append({'type':'eq','fun':lambda w: w@cloud[:,3]-zero[3]})
    result = minimize(objective,start,method='SLSQP',bounds=[(0,1)]*len(start),
                      constraints=constraints,options={'maxiter':200,'ftol':1e-9})
    if not result.success:
        raise ValueError('Bounded inverse positioning failed to converge: '+result.message)
    end = (result.x@cloud)*scale
    end[3] = payload
    predicted = predict(model,end)
    samples = []
    for frac in np.linspace(0,1,steps):
        point = np.r_[end[:3]*frac,payload]
        samples.append({'time_s':float(duration*frac),'pressure_kpa':point[:3].tolist(),'predicted_tip_mm':predict(model,point)})
    return {'kind':'schedule','model_id':model_id,'target_mm':target.tolist(),'payload_g':payload,
            'predicted_tip_mm':predicted,'target_error_mm':float(np.linalg.norm(np.array(predicted)-target)),
            'samples':samples,'status':'offline_candidate','pressure_source':'Ideal tracking of prescribed quasi-static pressures. Verify with independent reference and hardware trials.'}
