"""Read minute inputs and observations from the Beier sandbox experiment."""

import numpy as np
from locations import BOOK

names = ["supply", "return", "sleeve", "305", "505", "715", "915"]


def record():
    import xlrd

    book = xlrd.open_workbook(str(BOOK))
    s = book.sheet_by_name("TRT degC")
    minute = np.array(s.col_values(0)[1:], int)
    assert len(minute) == 2831 and np.diff(minute).min() > 0
    times = np.arange(1, 3107)
    return (
        book,
        minute,
        np.array([np.interp(times, minute, s.col_values(j)[1:]) for j in [4, 5]]),
    )


def measured():
    book, mins, inputs = record()
    S = book.sheet_by_name("TRT degC")
    A = book.sheet_by_name("sand thermistors deg C")
    t = np.arange(1, 3107)
    np.testing.assert_array_equal(A.col_values(0)[5:], t)
    obs = np.full((len(t), 7), np.nan)
    obs[mins - 1, :2] = np.array([S.col_values(i)[1:] for i in [1, 2]]).T
    obs[:, 2:] = np.array([A.col_values(i)[5:] for i in range(29, 34)]).T
    return obs
