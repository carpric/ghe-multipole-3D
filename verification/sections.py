"""DOLFINx cross-sections for the aluminum sleeve experiment and two parallel U-tubes."""

import gmsh
import numpy as np
import ufl
from dolfinx import fem, geometry
from dolfinx.io import gmsh as gmshio
from .forms import comm, matrix, ks, kg, cs, cg, ro, rb, R


def section(width, scale, box, sleeve_mesh=True):
    pipe_r = 0.0167 if box else ro
    centers = [-0.0265, 0.0265] if box else [-0.032, 0.032, -0.032j, 0.032j]
    rings = [(0j, 0.065), (0j, 0.063)] if box else [(0j, rb)]
    circles = rings + [(x, pipe_r) for x in centers]
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        model = gmsh.model
        g = model.occ
        rect = g.addRectangle(-width, -width, 0, 2 * width, 2 * width)
        meshes = circles.copy()
        if sleeve_mesh and box:
            # Use the same sizing field and interface order as the sandbox reference.
            meshes[0], meshes[1] = meshes[1], meshes[0]
        disks = [(2, g.addDisk(x.real, x.imag, 0, r, r)) for x, r in meshes]
        _, regions = g.fragment([(2, rect)], disks)
        if sleeve_mesh and box:
            regions[1], regions[2] = regions[2], regions[1]
        g.synchronize()
        water = set().union(*regions[len(rings) + 1 :])
        parts = [
            set(regions[0]) - set(regions[1]),
            set(regions[len(rings)]) - water,
            water,
        ]
        if box:
            parts.append(set(regions[1]) - set(regions[2]))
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
        if sleeve_mesh and box:
            model.mesh.field.setString(
                tag, "F", f"{scale}*(.00175+.12*Max(0,Sqrt(x*x+y*y)-.066))"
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
    free = np.ones(len(xy), bool) if box else np.abs(xy).max(axis=1) < width - 1e-6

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
    resist = np.log(0.0167 / 0.013665) / (2 * np.pi * 0.36346) if box else R
    B = (
        np.stack([np.asarray(P.sum(axis=1)).ravel() for P in perimeter[1:]], axis=1)
        / resist
    )
    P = sum(perimeter[1:]) / resist
    T = m.topology.index_map(2).size_global
    print("triangles", T, "dofs", free.sum(), "pipe R", resist, flush=True)
    if not box:
        return dict(
            A=ks * K[0] + kg * K[1] + P,
            E=ks * sum(K),
            M=cs * M[0] + cg * M[1],
            U=cs * sum(M),
            Z=ks * M[0],
            Y=kg * M[1],
            B=B,
            wall=np.asarray(perimeter[0].sum(axis=1)).ravel(),
            triangles=T,
            nodes=free.sum(),
        )
    np.testing.assert_allclose(M[3].sum(), np.pi * (0.065**2 - 0.063**2), rtol=0.005)
    mass = 3.0667e6 * M[0] + 4.6e6 * M[1] + (2770 * 875) * M[3]
    vertical = 3.22 * M[0] + 0.863 * M[1] + 177 * M[3]
    stiff = 3.22 * K[0] + 0.863 * K[1] + 177 * K[3] + P
    mask = mass.diagonal() > 0
    # P1 interpolation at the five thermistor radii on the side of the inlet pipe.
    radii = [0.065, 0.305, 0.505, 0.715, 0.915]
    points = np.zeros((len(radii), 3))
    points[:, 0] = -np.array(radii)
    tree = geometry.bb_tree(m, 2, padding=1e-9)
    candidates = geometry.compute_collisions_points(tree, points)
    hit = geometry.compute_colliding_cells(m, candidates, points)
    probes = np.zeros((len(points), len(mask)))
    for j, point in enumerate(points):
        ids = V.dofmap.cell_dofs(hit.links(j)[0])
        probes[j, ids] = np.linalg.solve(
            np.vstack([xy[ids].T, np.ones(3)]), np.r_[point[:2], 1.0]
        )
    assert np.min(probes) > -1e-6
    pick = lambda a: a[mask][:, mask].tocsc()
    return pick(mass), pick(stiff), pick(vertical), B[mask], probes[:, mask], T
