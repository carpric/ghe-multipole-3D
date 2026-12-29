"""Recompute the heat-potential studies or evaluate their saved histories."""

import argparse
from contextlib import redirect_stdout
import os
from pathlib import Path

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "1"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "study", choices=["replay", "solve", "beier"], nargs="?", default="replay"
    )
    cli.add_argument(
        "--jobs", type=int, default=1, help="Worker processes for the buried cases"
    )
    cli.add_argument(
        "--workbook",
        type=Path,
        help="Original data_bhe.xls for the laboratory experiment",
    )
    cli.add_argument(
        "--out", type=Path, help="Output directory (default results/STUDY)"
    )
    cli.add_argument(
        "--fresh-fe",
        action="store_true",
        help="Rebuild finite-element histories with FEniCSx",
    )
    cli.add_argument(
        "--tex", action="store_true", help="Typeset figure labels with LaTeX"
    )
    cli.add_argument("--no-plots", action="store_true")
    args = cli.parse_args()
    if args.jobs < 1:
        cli.error("--jobs must be positive")
    if args.workbook:
        os.environ["GHE_WORKBOOK"] = str(args.workbook.resolve())
    if args.tex:
        os.environ["GHE_TEX"] = "1"
    output = args.out or Path(__file__).resolve().parent / "results" / (
        args.study + ("-fe" if args.fresh_fe else "")
    )
    os.environ["GHE_RESULTS"] = str(output.resolve())
    from locations import prepare, BOOK, OUT, REFERENCE

    if OUT == REFERENCE or REFERENCE in OUT.parents:
        cli.error("Select a directory outside reference/")
    lab = BOOK.is_file()
    if not lab and (args.workbook or args.study == "beier"):
        cli.error(
            "The Beier experiment needs the original data_bhe.xls. Pass --workbook PATH."
        )
    prepare()
    from studies import checks
    from verification import rebuild

    if args.study != "beier":
        from studies.analysis import analyze

        fresh = args.study == "solve"
        if fresh:
            from studies import panel, depth

            panel.simulate(args.jobs)
            depth.profiles()
        if args.fresh_fe:
            rebuild.all_cases()
        print(
            "Processing circulation, end heat transfer and seasonal responses",
            flush=True,
        )
        with (OUT / "analysis.log").open("w") as log, redirect_stdout(log):
            analyze(fresh, args.fresh_fe)
        checks.main()
        if not args.no_plots:
            from studies import figures

            figures.continuous()
            figures.profile()
            figures.season()
            figures.maps()
            from studies import circulation_plots

            circulation_plots.arrival()
            circulation_plots.longterm()
    if lab:
        from sandbox.compare import compare

        fresh = args.study != "replay"
        if fresh:
            from sandbox.beier import simulate

            simulate()
        if args.fresh_fe:
            rebuild.run("beier", "3,1", "3,2", "0.915,2")
        compare(fresh, args.fresh_fe)
        checks.experiment()
        if not args.no_plots:
            from studies import figures

            figures.experiment()
    else:
        print("Laboratory comparison skipped. Supply --workbook to include it.")
    print("Results saved in", OUT)


if __name__ == "__main__":
    main()
