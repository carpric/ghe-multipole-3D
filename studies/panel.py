"""Generate the prescribed inlet-load histories independently of reference data."""

from concurrent.futures import ProcessPoolExecutor
from locations import RAW, CACHE, prepare
from multipole3d.setups import LENGTHS, SPEEDS
from multipole3d.solver import Model

REFINED = [
    (100, 0),
    (100, 0.02),
    (150, 0),
    (150, 0.002),
    (200, 0.01),
    (200, 0.2),
    (300, 0),
    (300, 0.005),
    (300, 1),
    (50, 0),
    (50, 1),
    (75, 0.05),
]


def tasks():
    for p in (0, 0.02):
        yield 100, p, False, "circ", dict(k=4, path=4)
        yield 100, p, False, "circdb", dict(key="parallel", k=3, path=3)
        for ins in (False, True):
            yield 100, p, ins, "dbl", dict(key="parallel")
    yield 100, 0, False, "closed", dict(contact=False)
    for ins in (False, True):
        yield 300, 0, ins, "fast", dict(flow=0.9)
    for L in LENGTHS:
        for p in SPEEDS:
            for ins in (False, True):
                yield L, p, ins, "", {}
                yield L, p, ins, "ax", dict(eta=0)
                if (L, p) in REFINED:
                    yield L, p, ins, "r", dict(
                        key="higher",
                        enhance=(66 + max(L - 100, 0) // 25, 22, 68, 0.04, 15),
                        k=2,
                        path=2,
                    )


def run_task(task):
    L, p, ins, tag, options = task
    out = RAW / f"{L}_{p:g}_{int(ins)}_{tag}1.csv"
    if not out.is_file():
        model = Model(p, L, ins, cache=CACHE, **options)
        values = model.run()
        tmp = out.with_suffix(".tmp")
        values.to_csv(tmp, index=False, float_format="%.14g")
        tmp.replace(out)
    return out.name


def simulate(jobs=1):
    prepare()
    RAW.mkdir(parents=True, exist_ok=True)
    work = list(tasks())
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, file in enumerate(pool.map(run_task, work), 1):
            print(f"{i}/{len(work)} {file}", flush=True)
