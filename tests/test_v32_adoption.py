"""Wave 16 trajectory and text-adapter regressions."""
import os
import subprocess

import numpy as np
import pytest

import iceman


requires_r = pytest.mark.skipif("ICEMAN_RSCRIPT" not in os.environ,
                                reason="requires installed R package")


def _run_r(tmp_path, code):
    subprocess.run([os.environ["ICEMAN_RSCRIPT"], "--vanilla", "-e", "library(iceman)\n" + code],
                   cwd=tmp_path, check=True)


def test_full_design_precursor_calibration():
    rng = np.random.default_rng(1616)
    x = iceman.ns_basis(np.sort(rng.uniform(-3, 3, 45)))
    ids = np.repeat(np.arange(80), 3)
    y = rng.normal(16, 1, (80, 1))[ids] + rng.normal(0, .4, (240, 45))
    y[:60] += x[:, 1]
    y[rng.random(y.shape) < .09] = np.nan
    ref = iceman.omnibus(y, x, protein_ids=ids)
    assert ref.valid.all() and np.any(ref.q_bh < .05)
    assert ref.diagnostics["calibration_contrast"] is None
    design = np.column_stack((np.ones(len(x)), x))
    rows = np.eye(4)[1:]
    for anchor in (rows[0], [0, 1, -2, 3], np.zeros(4)):
        fit = iceman.omnibus(y, design, rows, ids, calibration_contrast=anchor)
        assert fit.to_frame().equals(ref.to_frame())
        for key in ("s0_sq", "d0", "df_rep"):
            np.testing.assert_array_equal(fit.diagnostics[key], ref.diagnostics[key])
    # Changing the tested subspace must leave the full-design prior intact.
    subset = iceman.omnibus(y, design, rows[:2], ids)
    for key in ("s0_sq", "d0", "df_rep"):
        np.testing.assert_array_equal(subset.diagnostics[key], ref.diagnostics[key])


def test_spline_guards():
    for kwargs in (dict(df=32), dict(knots=[1, 1]), dict(boundary_knots=[2, 1])):
        with pytest.raises(ValueError):
            iceman.ns_basis([0, 1, 2], **kwargs)


@requires_r
def test_natural_spline_space(tmp_path):
    x = np.sort(np.random.default_rng(1616).uniform(-3, 3, 45))
    x.tofile(tmp_path/"x")
    _run_r(tmp_path, """
        x <- readBin("x","double",45)
        for (i in 1:8) {
            b <- if (i<8) iceman_ns_basis(x,i) else
                iceman_ns_basis(x,knots=c(-1,.3,1),boundary_knots=c(-2,2))
            a <- if (i<8) splines::ns(x,i) else
                splines::ns(x,knots=c(-1,.3,1),Boundary.knots=c(-2,2))
            # The cardinal and B-spline bases have different coordinates.
            stopifnot(max(abs(qr.resid(qr(b),a)),abs(qr.resid(qr(a),b))) <= 1e-13)
            writeBin(as.double(t(b)),paste0("b",i))
        }
    """)
    for i in range(1, 9):
        b = (iceman.ns_basis(x, i) if i < 8 else
             iceman.ns_basis(x, knots=[-1, .3, 1], boundary_knots=[-2, 2]))
        np.testing.assert_allclose(b.ravel(), np.fromfile(tmp_path/f"b{i}"), atol=1e-13, rtol=0)


@requires_r
def test_text_loader_parity(tmp_path):
    cases = {
        "diann": (iceman.load_diann,
                  "Run\tProtein.Group\tPrecursor.Id\tPrecursor.Quantity\tQ.Value\n"
                  "b\tP\tp\t4\t.001\nb\tP\tp\t8\t.002\na\tQ\tq\t16\t.003\na\tR\tr\t32\t.03\n"),
        "fragpipe": (iceman.load_fragpipe,
                     "Protein\tx Intensity\ty Intensity\tx Spectral Count\ty Spectral Count\n"
                     "P\t16\t8\t3\t2\nQ\t4\t0\t1\t0\nrev_R\t8\t2\t3\t1\n"),
        "maxquant": (iceman.load_maxquant,
                     "Proteins\tIntensity x\tIntensity y\tPEP\tScore\tReverse\n"
                     "P\t4\t8\t.002\t90\t\nQ\t0\t16\t.001\t100\t\nR\t3\t6\t.001\t80\t+\n"),
        "spectronaut": (iceman.load_spectronaut,
                        "R.FileName\tPG.ProteinGroups\tEG.PrecursorId\tEG.TotalQuantity\tF.FrgIon\n"
                        "a\tP\tp\t4\tb\na\tP\tp\t16\ty\nb\tQ\tq\t8\tb\n"),
        "pd_tmt": (iceman.load_proteome_discoverer,
                   "Proteins\tPlex\tIsolation Interference [%]\tAbundance 126\tAbundance 127\n"
                   "P\tA\t12\t4\t8\nQ\tB\t5\t4\t4\n"),
    }
    for name, (_, data) in cases.items():
        (tmp_path/f"{name}.tsv").write_text(data)
    _run_r(tmp_path, """
        for (file in list.files(pattern="[.]tsv$")) {
            key <- sub("[.]tsv$", "", file)
            z <- get(paste0("iceman_read_",key))(file)
            writeLines(c(z$protein_ids,z$samples),paste0(key,".ids"))
            z$spectral_count <- z$cell_spec_features$spectral_count
            for (k in c("Y","ion_qc","ion_cscore","spectral_count","plex_codes","isolation_interference"))
                if (!is.null(z[[k]])) writeBin(as.double(t(z[[k]])),paste0(key,".",k))
        }
    """)
    for name, (loader, _) in cases.items():
        path = str(tmp_path/f"{name}.tsv")
        if name == "spectronaut":
            with pytest.warns(UserWarning, match="aggregating with median"):
                loaded = loader(path)
        else:
            loaded = loader(path)
        y, ids, samples, qc, score, features, meta = loaded
        assert (tmp_path/f"{name}.ids").read_text().splitlines() == [*ids, *samples]
        fields = dict(Y=y, ion_qc=qc, ion_cscore=score, spectral_count=features.get("spectral_count"),
                      plex_codes=meta.get("plex_codes"), isolation_interference=meta.get("isolation_interference"))
        for key, values in fields.items():
            if values is not None:
                np.testing.assert_allclose(np.fromfile(tmp_path/f"{name}.{key}"), np.ravel(values),
                                           atol=1e-13, rtol=0, err_msg=f"{name}: {key}")


def test_loader_ids_and_sample_collisions(tmp_path):
    path = tmp_path / "data.tsv"
    path.write_text("Run\tProtein.Group\tPrecursor.Id\tPrecursor.Quantity\n"
                    "a\t001\t01\t8\na\t001\t1\t16\na\t1\t1\t32\n")
    y, ids, *_ = iceman.load_diann(str(path))
    assert ids.tolist() == ["001", "001", "1"]
    np.testing.assert_array_equal(y[:, 0], [3, 4, 5])
    for cols in ("b1/run.raw\tb2/run.raw", "x\tx"):
        path.write_text(f"Protein.Group\tPrecursor.Id\t{cols}\nP\tp\t4\t8\n")
        with pytest.raises(ValueError, match="distinct"):
            iceman.load_diann(str(path))


def test_fragpipe_abundance_schema(tmp_path):
    path = tmp_path / "abundance_protein.tsv"
    path.write_text("Protein ID\tPlex\trT\tMass\tProbability\tUnique Spectral Count\tcase\tcontrol\n"
                    "001\t1\t10\t42\t1\t3\t8\t4\n")
    assert iceman.load_fragpipe(str(path))[2] == ["case", "control"]
    with pytest.raises(ValueError, match="distinct"):
        iceman.load_fragpipe(str(path), sample_cols=["case", "case"])
    path.write_text("Protein ID\tannotation\tcase\nP\ttext\t8\n")
    with pytest.raises(ValueError, match="sample_cols"):
        iceman.load_fragpipe(str(path))
    assert iceman.load_fragpipe(str(path), sample_cols=["case"])[0][0, 0] == 3


def test_pd_plex_without_interference(tmp_path):
    path = tmp_path / "pd.tsv"
    header = "Proteins\tPlex\tAbundance 126\tAbundance 127\n"
    rows = "001\tA\t4\t8\n1\tB\t16\t32\n"
    path.write_text(header + rows)
    load = iceman.load_proteome_discoverer
    y, ids, samples, *_, meta = load(str(path))
    np.testing.assert_array_equal(y, [[2, 3, np.nan, np.nan], [np.nan, np.nan, 4, 5]])
    np.testing.assert_array_equal(meta["plex_codes"], [0, 0, 1, 1])
    assert ids.tolist() == ["001", "1"] and samples[-1] == "B:Abundance 127"
    for missing in ("NA", "  ", ""):
        path.write_text(header + rows + f"P\t{missing}\t4\t4\n")
        with pytest.raises(ValueError, match="Plex"):
            load(str(path))
    path.write_text(header + rows.replace("\tB\t", "\tA:B\t"))
    for names in (["x", None], ["x", " "], ["B:x", "x"]):
        with pytest.raises(ValueError, match="distinct"):
            load(str(path), sample_names=names)


@pytest.mark.parametrize("unit, expected", [("%", [.005, .008]), ("", [.5, .8])])
def test_interference_units(tmp_path, unit, expected):
    path = tmp_path / "pd.tsv"
    path.write_text("Proteins\tIsolation.Interference\tAbundance 126\n"
                    f"P\t0.5{unit}\t8\nP\t0.8{unit}\t4\nP\tInf\t4\nP\t-Inf\t4\n")
    meta = iceman.load_proteome_discoverer(str(path))[-1]
    np.testing.assert_array_equal(meta["isolation_interference"], [*expected, 0, 0])


@requires_r
def test_evosep_log_and_pc_winsor_exact(tmp_path):
    from iceman import _engine_v8 as engine

    # P40069 followed by covariate values where vector and scalar libm diverged.
    vt = np.array([0., .002912035166648296, .0911593604627239, .0035609824670595393])
    energy = np.array([0., 59.89729611082751, .28397605913019014, .5167606478104081])
    anchors = np.random.default_rng(18).normal(size=64)
    np.r_[vt, energy, anchors].tofile(tmp_path / "inputs")
    _run_r(tmp_path, """
        x <- readBin("inputs","double",72)
        a <- x[9:72]
        q <- quantile(a,c(.02,.98),type=7,names=FALSE)
        writeBin(c(log(pmax(x[1:4],1e-5)),log1p(x[5:8]),pmin(q[2],pmax(q[1],a))),"ref")
    """)
    got = np.r_[engine._log_covariate(vt), engine._log_covariate(energy, auxiliary=True),
                engine._pc_winsor(anchors)]
    np.testing.assert_array_equal(got, np.fromfile(tmp_path / "ref"))


@pytest.mark.parametrize("rc", [-2, 0])
def test_positive_pc_replay_rejects_failed_factors(monkeypatch, rc):
    from iceman import _engine_v8 as engine

    rng = np.random.default_rng(1603)
    ids = np.repeat(np.arange(64), 5)
    group = np.arange(300) % 2
    y = rng.normal(16, .4, (64, 300))[ids] + rng.normal(0, .2, (len(ids), 300))
    y += rng.normal(0, .15, (len(ids), 1)) * group
    y[rng.random(y.shape) < .15] = np.nan
    original = engine.LIB.huber_schur_v6_c_packed
    save = engine._Factors.save

    def fail_replay(width, *args):
        if width != -1:
            return original(width, *args)
        if not rc:
            args[-3][0] = -3
        return rc

    def guard_save(self, block, data):
        assert self.layout == -3, "saved failed replay factors"
        return save(self, block, data)

    monkeypatch.setattr(engine.LIB, "huber_schur_v6_c_packed", fail_replay)
    monkeypatch.setattr(engine._Factors, "save", guard_save)
    with pytest.raises(RuntimeError, match="status -2" if rc else "Schur replay.*status -3"):
        iceman.de(y, ids, group)
