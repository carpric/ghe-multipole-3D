"""Postprocess circulation and seasonal histories."""

from locations import prepare
from . import (
    records,
    histories,
    arrival,
    seasons,
    line_source,
    assessment_seasonal,
    extra_checks,
    radial_check,
    fe_resolution,
    end_effects,
)


def analyze(fresh=False, new_fe=False):
    prepare()
    records.prepare_inputs(fresh, new_fe)
    if fresh:
        histories.frames(1)
        histories.frames(2)
        histories.circ()
    arrival.compare()
    seasons.compare(1)
    seasons.compare(2)
    line_source.screen()
    assessment_seasonal.full()
    assessment_seasonal.sens()
    assessment_seasonal.grout_crossing()
    extra_checks.refine()
    extra_checks.direct()
    radial_check.shifted()
    fe_resolution.compare()
    end_effects.compare(fresh)
