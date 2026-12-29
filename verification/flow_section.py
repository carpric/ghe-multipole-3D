"""DOLFINx transverse forms. Disturbed flow with a fixed far-boundary temperature."""

import gmsh
import numpy as np
import ufl
from dolfinx import fem
from dolfinx.io import gmsh as gmshio
from .forms import comm, matrix, ks, kg, cs, cg, ro, rb, R


def section(width, scale):
    pipe_r = ro
    centers = [-0.032, 0.032, -0.032j, 0.032j]
    rings = [(0j, rb)]
    circles = rings + [(x, pipe_r) for x in centers]
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        model = gmsh.model
        g = model.occ
        rect = g.addRectangle(-width, -width, 0, 2 * width, 2 * width)
        meshes = circles.copy()
        disks = [(2, g.addDisk(x.real, x.imag, 0, r, r)) for x, r in meshes]
        _, regions = g.fragment([(2, rect)], disks)
        g.synchronize()
        water = set().union(*regions[len(rings) + 1 :])
        parts = [
            set(regions[0]) - set(regions[1]),
            set(regions[len(rings)]) - water,
            water,
        ]
        assert sum(map(len, parts)) == len(model.getEntities(2))
        for i, part in enumerate(parts, 1):
            model.addPhysicalGroup(2, [j for _, j in part], i)
        for i, (x, r) in enumerate([circles[0]] + circles[len(rings) :], 11):
            tags = []
            for d, t in model.getEntities(1):
                x0, y0, _, x1, y1, _ = model.getBoundingBox(d, t)
                if np.allclose(
                    [x0, y0, x1, y1],
                    [x.real - r, x.imag - r, x.real + r, x.imag + r],
                    atol=1e-6,
                ):
                    tags.append(t)
            assert len(tags) == 1
            model.addPhysicalGroup(1, tags, i)
        tag = model.mesh.field.add("MathEval")
        model.mesh.field.setString(
            tag, "F", f"{scale}*(.00185+.12*Max(0,Sqrt(x*x+y*y)-.043))"
        )
        model.mesh.field.setAsBackgroundMesh(tag)
        for opt in [
            "MeshSizeFromPoints",
            "MeshSizeFromCurvature",
            "MeshSizeExtendFromBoundary",
        ]:
            gmsh.option.setNumber("Mesh." + opt, 0)
        model.mesh.generate(2)
        mesh = gmshio.model_to_mesh(model, comm, 0, gdim=2)
    finally:
        gmsh.finalize()
    m = mesh.mesh
    V = fem.functionspace(m, ("Lagrange", 1))
    xy = V.tabulate_dof_coordinates()[:, :2]
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    dx = ufl.Measure("dx", domain=m, subdomain_data=mesh.cell_tags)
    ds = ufl.Measure("dS", domain=m, subdomain_data=mesh.facet_tags)
    free = np.abs(xy).max(axis=1) < width - 1e-6

    def op(a):
        return matrix(a)[free][:, free]

    M = [op(u * v * dx(i + 1)) for i in range(len(parts))]
    K = [op(ufl.inner(ufl.grad(u), ufl.grad(v)) * dx(i + 1)) for i in range(len(parts))]
    tags = range(11, 12 + len(centers))
    faces = [op(ufl.avg(u) * ufl.avg(v) * ds(t)) for t in tags]
    np.testing.assert_allclose(
        [a.sum() for a in faces],
        2 * np.pi * np.r_[rings[0][1], np.full(len(centers), pipe_r)],
        rtol=0.005,
    )
    perimeter = [a / a.sum() for a in faces]
    resist = R
    B = (
        np.stack([np.asarray(P.sum(axis=1)).ravel() for P in perimeter[1:]], axis=1)
        / resist
    )
    P = sum(perimeter[1:]) / resist
    T = m.topology.index_map(2).size_global
    print("triangles", T, "dofs", free.sum(), "pipe R", resist, flush=True)

    x, y = ufl.SpatialCoordinate(m)
    f = rb**2 / (x * x + y * y) ** 2
    b = (ks * 0.02 / rb) * ufl.as_vector([1 - f * (x * x - y * y), -2 * f * x * y])
    wind = op(
        0.5
        * (v * ufl.dot(b, ufl.grad(u)) - u * ufl.dot(b, ufl.grad(v)))
        * dx(1, metadata={"quadrature_degree": 4})
    )
    return dict(
        A=ks * K[0] + kg * K[1] + P + wind,
        E=ks * sum(K) + wind,
        M=cs * M[0] + cg * M[1],
        U=cs * sum(M),
        Z=ks * M[0],
        Y=kg * M[1],
        B=B,
        wall=np.asarray(perimeter[0].sum(axis=1)).ravel(),
        triangles=T,
        nodes=free.sum(),
    )


def prepare():
    from . import double
    from .experiment import subspace
    from locations import FE

    double.cache = FE / "advective"
    double.cache.mkdir(exist_ok=True)
    double.settings["c"] = (0.52, 120, 240, 98, 28, 4)
    file = double.cache / "parallel_0.52.npz"
    if not file.exists():
        data = subspace(section(120, 0.52), 98, 28)
        np.savez(file, **data)
