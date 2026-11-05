"""Nominal casting tools for the straight, three-bore reference specimen."""
import hashlib
import io
import json
import math
import zipfile

import numpy as np
import trimesh
from manifold3d import Manifold

from .arm_bench import active_setup


def cylinder(radius, height, x=0., y=0., z=0.):
    return Manifold.cylinder(height, radius, circular_segments=96).translate((x, y, z))


def box(x, y, z, dx, dy, dz):
    return Manifold.cube((dx, dy, dz)).translate((x, y, z))


def tooling_packet(record, port_radius=None, fit_clearance=None):
    setup = active_setup(record.document)
    if setup is None:
        raise ValueError("Select the arm setup as the active output.")
    saved = setup.tooling_settings()
    port_radius = saved['port_radius_mm'] if port_radius is None else port_radius
    fit_clearance = saved['radial_clearance_mm'] if fit_clearance is None else fit_clearance
    arm = setup.arm()
    d = arm.dimensions()
    r, length, cap = d['radius'], d['length'], d['end_cap']
    bore, offset = d['chamber_radius'], d['chamber_offset']
    if not (.25 <= port_radius < bore and .05 <= fit_clearance <= 1):
        raise ValueError("Port radius must fit inside its chamber and radial tooling clearance must be 0.05–1 mm.")
    wall = min(r - offset - bore, math.sqrt(3)*offset - 2*bore, cap)
    pour = min(.55*(offset-bore), 4.)
    vent = min(1., .25*(offset-bore), .25*(r-offset))
    if wall < 1 or pour < 1 or vent < .25 or cap < 2 or length - 2*cap < 2:
        raise ValueError("This tooling recipe needs 1 mm nominal walls and pour radius, 0.25 mm vents, 2 mm caps and 2 mm chamber length.")
    centers = [(x, y) for x, y, _ in arm.chamber_centers()]
    # The body cup stands tip-down. Rotation by pi about +X reverses Y and Z.
    cast_centers = [(x, -y) for x, y in centers]
    floor, plate = 4., 4.
    rim = floor + length - cap
    outer = r + 8.
    cup = cylinder(outer, rim) - cylinder(r, length, z=floor)
    carrier = cylinder(outer, plate, z=rim)
    # An asymmetric pair keys the carrier to the cup.
    for x, y, pin in [(r+4., 0., 1.5), (0., r+4., 2.)]:
        cup += cylinder(pin, 3., x, y, rim)
        carrier -= cylinder(pin+fit_clearance, plate+2, x, y, rim-1)
    carrier -= cylinder(pour, plate+2, z=rim-1)
    for x, y in cast_centers:
        carrier += cylinder(bore, length-2*cap, x, y, floor+cap)
        carrier -= cylinder(vent, plate+2, -x, -y, rim-1)
    cap_cup = cylinder(outer, floor+cap) - cylinder(r, cap+1, z=floor)
    body = cylinder(r, length)
    for x, y in centers:
        cap_cup += cylinder(port_radius, cap+2, x, y, floor)
        body -= cylinder(bore, length-2*cap, x, y, cap)
        body -= cylinder(port_radius, cap+1., x, y, -0.5)
    # A split locating collar has exactly the nominal clamp height. It leaves
    # all three ports accessible from below. Fasteners and bench mount are external.
    h = cap / 2
    margin = 7.
    collar = box(-r-margin, -r-4, 0, 2*(r+margin), 2*(r+4), h) - cylinder(r, h+2, z=-1)
    for x in (-r-3.5, r+3.5):
        collar -= cylinder(1.6, h+2, x, 0, -1)
    jaws = [collar ^ box(-outer-2, y, -1, 2*(outer+2), r+5, h+2) for y in (-r-5, 0)]
    parts = {'body-cup': cup, 'three-core-carrier': carrier, 'ported-cap-cup': cap_cup,
             'clamp-left': jaws[0], 'clamp-right': jaws[1], 'nominal-ported-arm': body}
    source = record.document.to_json().encode()
    manifest = {'design_revision': record.revision_id, 'source_sha256': hashlib.sha256(source).hexdigest(),
                'dimensions_mm': d, 'port_radius_mm': port_radius, 'radial_key_clearance_mm': fit_clearance,
                'mesh_segments_per_circle': 96, 'nominal_min_body_wall_mm': wall,
                'construction': 'Unreinforced two-pour silicone, bonded base cap, three straight inlet bores.',
                'solver_assumptions': 'Sealed pressure surfaces; fixture compliance, port flow, bonding and tube stiffness omitted.',
                'chambers': [{'number': i, 'base_xy_mm': [x,y], 'tip_down_tool_xy_mm': [x,-y]}
                             for i,(x,y) in enumerate(centers, 1)], 'parts': {}}
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, solid in parts.items():
            raw = solid.to_mesh()
            mesh = trimesh.Trimesh(vertices=raw.vert_properties[:,:3], faces=raw.tri_verts, process=True)
            if not mesh.is_volume or mesh.body_count != 1:
                raise ValueError(f"{name} failed solid mesh verification. Review tooling dimensions.")
            stl = mesh.export(file_type='stl')
            archive.writestr(name+'.stl', stl)
            manifest['parts'][name] = {'volume_mm3': float(mesh.volume), 'sha256': hashlib.sha256(stl).hexdigest()}
        archive.writestr('project.json', source)
        archive.writestr('tooling.json', json.dumps(manifest, indent=2, allow_nan=False))
        volume = math.pi*(r*r*length - 3*bore*bore*(length-2*cap) - 3*port_radius**2*cap)
        archive.writestr('bom.csv', 'item,quantity,unit,description\n'
            f'Silicone,{volume/1000:.3f},mL,Nominal finished elastomer volume before waste and shrinkage\n'
            'Body cup,1,part,Tip-down body casting tool\nCore carrier,1,part,Indexed three-core insert\n'
            'Cap cup,1,part,Three inlet mandrels\nClamp jaw,2,parts,Locate proximal half cap\n'
            'Pneumatic line,3,assemblies,Select compatible tubing and sealed connections for the actual rig\n'
            'Bonding materials,1,set,Establish compatible process using the actual silicone batch\n')
        archive.writestr('ASSEMBLY.md', ASSEMBLY)
    return stream.getvalue()


ASSEMBLY = """# Reference arm casting and fixture

STLs use millimetres. Inspect tooling.json and compare port diameters with
the tubing and connector actually used. Nominal dimensions assume zero
shrinkage. Establish fit, cure, bonding and removal on coupons first.

1. Fabricate the body cup, core carrier and ported cap cup. Register the core
   carrier on the asymmetric pins. The carrier STL uses body-cup assembly
   coordinates. Reorient it for printing. Its rods terminate one cap thickness
   above the floor. Check the three tips and side-wall clearances before pouring.
2. Cast the body tip-down through the central opening. The three smaller
   openings vent air. Record batch, actual fill mass and cure procedure.
   Withdraw the carrier axially, then remove the cured open-base body.
3. Cast the base cap in its separate cup with the three built-in port mandrels.
   Remove it and align its ports with the body chambers before bonding.
   Keep adhesive out of the bores. Chamber 1 points toward +X. Use the
   coordinate table to transfer labels because the body was cast tip-down.
4. Fit three individually identified lines using the lab's qualified sealing
   method. Inspect seals, patency and isolation under the lab procedure.
   The nominal-ported-arm STL shows the intended bonded solid for comparison.
5. Locate the proximal cap between the two clamp jaws with ports accessible.
   The two split registration grooves accept external 3 mm locating pins.
   Supply a retaining fixture and verify actual clamp motion independently.
   Record all as-built changes, grip height, tip marker and payload.

The bench protocol defines the position frame and measurement records.
Printability, demolding, sealing, clamp stiffness and pressure ratings require
physical checks. No pressure commands are generated by this package.
"""
