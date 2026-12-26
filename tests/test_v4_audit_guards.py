"""Gate C regressions for shared kernels and the two language boundaries."""
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

import iceman
from iceman.unified import _levels
from _v4_parity import paired_r


def test_native_audit_guards(tmp_path):
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path / "audit"
    subprocess.run([os.environ.get("CC", "cc"), "-std=c99", "tests/test_v4_final_san.c",
                    "native/iceman_v4.c", "-lm", "-o", str(binary)], cwd=root, check=True)
    subprocess.run([binary], check=True)


@pytest.mark.parametrize("bad", [None, np.nan, pd.NA, np.inf, -np.inf, 1.25, 2**53, True])
@pytest.mark.parametrize("field", ["patient", "plate"])
def test_invalid_visit_label(field, bad):
    ids = dict(patient=[1, 1, 2, 2, 3, 3], plate=[1, 2]*3)
    ids[field][0] = bad
    with pytest.raises(ValueError, match=field):
        iceman.fit_unified(np.ones((5, 6)), np.ones((6, 1)), **ids)
    # Converting to a Unicode array first would make missing values look valid.
    with pytest.raises(ValueError, match=field):
        _levels(["A", bad, "B"], 3, field)


def test_level_order_and_precision():
    for ids in ([10, 2, 2., 10], pd.Series([10, 2, 2, 10], dtype="Int64"),
                pd.Categorical(["β", "a", "a", "β"], categories=["β", "unused", "a"])):
        codes, n = _levels(ids, 4, "patient")
        assert n == 2 and codes.tolist() == [1, 0, 0, 1]
    assert _levels(["01", "1", "NA"], 3, "plate")[1] == 3


@pytest.mark.skipif("ICEMAN_RSCRIPT" not in os.environ, reason="requires installed R package")
def test_factor_labels_and_native_r_limits(tmp_path):
    rng = np.random.default_rng(73)
    patient = np.repeat(np.arange(20), 4)
    plate = rng.permutation(np.arange(80) % 5)
    y = rng.normal(size=(8, 80))
    x = np.column_stack([np.ones(80), patient % 2])
    labels = [f"id{i:02d}" for i in patient]
    fit = iceman.fit_unified(y, x, pd.Categorical(labels), plate, k_max=0)
    paired_r(tmp_path, fit, """{
        id <- sprintf("id%02d", patient)
        f <- factor(id, levels=c(rev(unique(id)), "unused"))
        a <- iceman_fit_unified(Y, X, f, as.integer(plate), k_max=0)
        stopifnot(identical(a, iceman_fit_unified(Y, X, id, factor(plate), k_max=0)))
        fails <- function(i, j) {
            msg <- tryCatch(iceman_fit_unified(Y, X, i, j, k_max=0), error=conditionMessage)
            is.character(msg) && grepl("patient (or|and) plate", msg)
        }
        for (bad in list(NA_character_, NA_integer_, NaN, Inf, -Inf, 1.25, 2^53)) {
            stopifnot(fails(replace(patient, 1, bad), plate),
                      fails(id, replace(plate, 1, bad)))
        }
        stopifnot(fails(factor(replace(id, 1, NA), exclude=NULL), plate),
                  fails(id, factor(replace(plate, 1, NA), exclude=NULL)))
        a
    }""", Y=y, X=x, patient=patient, plate=plate)


@pytest.mark.skipif("ICEMAN_RSCRIPT" not in os.environ, reason="requires installed R package")
def test_r_covariance_large_run_counts():
    # Malformed short vectors must fail on dimensions before any large allocation.
    subprocess.run([os.environ["ICEMAN_RSCRIPT"], "--vanilla", "-e", """
        library(iceman)
        for (g in c(1L, 2000000000L)) {
            msg <- tryCatch(.Call("iceman_compute_2group_resid_tech_var",
                0, NULL, NULL, NULL, g, .Machine$integer.max, PACKAGE="iceman"),
                error=conditionMessage)
            stopifnot(identical(msg, "Invalid covariance dimensions"))
        }
    """], check=True)
