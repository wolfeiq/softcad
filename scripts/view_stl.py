"""Dev viewer: open an exported mesh for a quick visual sanity check.

Usage: python scripts/view_stl.py path/to/mesh.stl
"""

import sys

import pyvista as pv


def main():
    if len(sys.argv) != 2:
        print(f"usage: python {sys.argv[0]} <mesh.stl>")
        raise SystemExit(1)
    mesh = pv.read(sys.argv[1])
    plotter = pv.Plotter()
    plotter.add_mesh(mesh, color="lightgray", show_edges=True)
    plotter.add_axes()
    plotter.show()


if __name__ == "__main__":
    main()
