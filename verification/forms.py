"""Independent DOLFINx weak forms. Units are m, s, W and K."""

import numpy as np
import gmsh
import ufl
from mpi4py import MPI
from dolfinx import fem, mesh, default_scalar_type
from dolfinx.fem import petsc
from dolfinx.io import gmsh as gmshio
import scipy.sparse as sp

C = 4180 * 0.30
rb, ro, ri = 0.075, 0.016, 0.0131
heat = 4.18e6 * np.pi * ri**2
R = np.log(ro / ri) / (0.8 * np.pi) + 1 / (
    np.pi
    * 0.6
    * 0.023
    * (0.6 / (np.pi * ri * 0.001)) ** 0.8
    * (4180 * 0.001 / 0.6) ** 0.35
)
ks, kg, cs, cg = 2.5, 1.5, 2.5e6, 2.4e6
comm = MPI.COMM_SELF
from locations import FE as cache

cache.mkdir(exist_ok=True, parents=True)
jit = {"cache_dir": str(cache / "jit"), "timeout": 180}


def matrix(expr):
    a = petsc.assemble_matrix(fem.form(expr, jit_options=jit))
    a.assemble()
    ptr, ind, val = a.getValuesCSR()
    y = sp.csr_matrix((val.copy(), ind.copy(), ptr.copy()), shape=a.getSize())
    y.eliminate_zeros()
    a.destroy()
    return y


def interval(x):
    m = mesh.create_interval(comm, len(x) - 1, [0.0, float(len(x) - 1)])
    xyz = m.geometry.x
    xyz[:, 0] = x[np.rint(xyz[:, 0]).astype(int)]
    return m


def triangle(scale, width):
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        model = gmsh.model
        geo = model.occ
        box = geo.addRectangle(-width, -width, 0, 2 * width, 2 * width)
        rings = [(0, rb), (-0.03, ro), (0.03, ro)]
        disks = [(2, geo.addDisk(x, 0, 0, r, r)) for x, r in rings]
        _, groups = geo.fragment([(2, box)], disks)
        geo.synchronize()
        pipes = set(groups[2] + groups[3])
        for i, tags in enumerate(
            [set(groups[0]) - set(groups[1]), set(groups[1]) - pipes, pipes], 1
        ):
            model.addPhysicalGroup(2, [t for d, t in tags], i)
        walls = [[] for _ in rings]
        lateral = []
        for d, t in model.getEntities(1):
            x1, y1, _, x2, y2, _ = model.getBoundingBox(d, t)
            for j, (x, r) in enumerate(rings):
                if np.allclose([x1, y1, x2, y2], [x - r, -r, x + r, r], atol=1e-6):
                    walls[j].append(t)
            if abs(x1 - x2) < 1e-5 and abs(abs(x1) - width) < 1e-5:
                lateral.append(t)
        assert len(lateral) == 2
        for j, group in enumerate(walls + [lateral], 11):
            assert len(group) > 0
            model.addPhysicalGroup(1, group, j)
        tag = model.mesh.field.add("MathEval")
        model.mesh.field.setString(
            tag, "F", f"{scale}*(.00185+.12*Max(0,Sqrt(x*x+y*y)-.043))"
        )
        model.mesh.field.setAsBackgroundMesh(tag)
        for name in [
            "MeshSizeFromPoints",
            "MeshSizeFromCurvature",
            "MeshSizeExtendFromBoundary",
        ]:
            gmsh.option.setNumber("Mesh." + name, 0)
        model.mesh.generate(2)
        return gmshio.model_to_mesh(model, comm, 0, gdim=2)
    finally:
        gmsh.finalize()


def transverse(scale, width, pe):
    grid = triangle(scale, width)
    m = grid.mesh
    V = fem.functionspace(m, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    dx = ufl.Measure("dx", domain=m, subdomain_data=grid.cell_tags)
    ds = ufl.Measure("ds", domain=m, subdomain_data=grid.facet_tags)
    dS = ufl.Measure("dS", domain=m, subdomain_data=grid.facet_tags)
    xy = V.tabulate_dof_coordinates()[:, :2]
    free = abs(xy[:, 1]) < width - 1e-6
    if not pe:
        free &= abs(xy[:, 0]) < width - 1e-6

    def restricted(expr):
        return matrix(expr)[free][:, free]

    G, J, H = [restricted(u * v * dx(tag)) for tag in (1, 2, 3)]
    Dg, Dj, Dh = [
        restricted(ufl.inner(ufl.grad(u), ufl.grad(v)) * dx(tag)) for tag in (1, 2, 3)
    ]
    walls = [restricted(ufl.avg(u) * ufl.avg(v) * dS(tag)) for tag in (11, 12, 13)]
    circ = np.array([W.sum() for W in walls])
    assert np.max(abs(circ / (2 * np.pi * np.array([rb, ro, ro])) - 1)) < 0.01
    T, P, Q = [W / W.sum() for W in walls]
    wind = 0 * G
    if pe:
        x, y = ufl.SpatialCoordinate(m)
        f = rb**2 / (x * x + y * y) ** 2
        a = fem.Constant(m, default_scalar_type(ks * pe / rb))
        b = a * ufl.as_vector([1 - f * (x * x - y * y), -2 * f * x * y])
        n = ufl.FacetNormal(m)
        quad = {"quadrature_degree": 4}
        wind = restricted(
            0.5
            * (v * ufl.dot(b, ufl.grad(u)) - u * ufl.dot(b, ufl.grad(v)))
            * dx(1, metadata=quad)
            + 0.5 * abs(ufl.dot(b, n)) * u * v * ds(14, metadata=quad)
        )
    active = ks * Dg + kg * Dj + (P + Q) / R + wind
    cover = ks * (Dg + Dj + Dh) + wind
    B = np.column_stack([np.asarray(w.sum(axis=1)).ravel() for w in [P, Q]]) / R
    wall = np.asarray(T.sum(axis=1)).ravel()
    print(
        "DOLFINx triangles",
        m.topology.index_map(2).size_global,
        "dofs",
        len(xy),
        "perimeters",
        circ,
        flush=True,
    )
    return dict(
        A=active,
        E=cover,
        M=cs * G + cg * J,
        U=cs * (G + J + H),
        Z=ks * G,
        Y=kg * J,
        B=B,
        wall=wall,
        nodes=len(xy),
        triangles=m.topology.index_map(2).size_global,
    )


def axial_solid(x):
    grid = interval(x)
    V = fem.functionspace(grid, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    perm = np.argsort(V.tabulate_dof_coordinates()[:, 0])
    M = matrix(u * v * ufl.dx)[perm][:, perm]
    K = matrix(u.dx(0) * v.dx(0) * ufl.dx)[perm][:, perm]
    np.testing.assert_allclose(M.sum(), x[-1] - x[0])
    return M, K


def circuit(x):
    # One-dimensional DG upwind. Both legs use the same increasing depth coordinate.
    grid = interval(x)
    V = fem.functionspace(grid, ("DG", 1))
    W = fem.functionspace(grid, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    mx = matrix(u * ufl.TestFunction(W) * ufl.dx)
    mx = mx[np.argsort(W.tabulate_dof_coordinates()[:, 0])]
    mass = matrix(u * v * ufl.dx)
    z = V.tabulate_dof_coordinates()[:, 0]
    assert np.count_nonzero(np.abs(z) < 1e-9) == 1, z
    top = np.eye(1, len(z), np.argmin(z)).ravel()
    bottom = np.eye(1, len(z), np.argmax(z)).ravel()
    n = ufl.FacetNormal(grid)[0]
    adv = []
    for sign in [1, -1]:
        out = ufl.conditional(ufl.gt(sign * n("+"), 0), u("+"), u("-"))
        d = (
            -sign * u * v.dx(0) * ufl.dx
            + sign * n("+") * out * ufl.jump(v) * ufl.dS
            + ufl.max_value(sign * n, 0) * u * v * ufl.ds
        )
        adv.append(matrix(d))

    def tie(r):
        return -sp.csr_matrix(np.outer(r, r))

    drift = sp.bmat([[adv[0], tie(top)], [tie(bottom), adv[1]]], format="csr")
    np.testing.assert_allclose(drift @ np.ones(drift.shape[0]), 0, atol=1e-11)
    np.testing.assert_allclose(drift.sum(axis=0), 0, atol=1e-11)
    return sp.block_diag([mass, mass], format="csr"), drift, mx, top, bottom


if __name__ == "__main__":
    data = transverse(1.06, 230, 0.002)
    x = np.array([0.0, 0.002, 2.0, 10.0, 100.0])
    print("lateral load integrals", data["B"].sum(axis=0))
    print("axial", axial_solid(x)[0].sum(), circuit(x)[2].sum())
