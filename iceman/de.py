"""Differential abundance API wrapping the pure ISO C99 ICEMAN engine."""
from __future__ import annotations

from ._engine_v8 import run_ice_v8_c


def de(Y, protein_ids, grp=None, *, csva="off", control_mask=None,
       anchor_factors=False, **kwargs):
    """Run ICEMAN differential abundance on a raw log2 precursor/peptide matrix.

    Parameters
    ----------
    Y : np.ndarray of shape (M, N)
        Raw log2 precursor or peptide intensities with NaN for missing values.
    protein_ids : array-like of length M
        Protein or protein-group identifiers for each precursor row.
    grp : array-like of length N, optional
        Binary group vector (0/1) for standard two-group comparisons.
    csva : {"off", "auto", "ruv", "strict_orthogonal", "anchor_align", "anchor_factors", "pa_eb"}
        Opt into censored factor inference on the fitted protein profiles.
        control_mask selects alignment on known nulls. Set anchor_factors
        to learn factors from controls too. Pass the mask in sorted retained
        protein order, and sample_ids, dpc
        and cell variances in original run order. Also accepts k_max,
        min_df_perp, sigma2 and premoderated. If factors are retained the
        result uses the csva schema. Anchored modes always return that schema. Otherwise the original DE fit is kept.
    isolation_interference : array-like, optional
        Fraction of co-isolated signal per precursor or per cell. Supply one
        plex code per column in plex_codes for multiple reporter plexes.
        For log2 PSM rows use a mapping with feature_ids and iota, optionally
        sn and kappa, or prepare linear intensities with rollup_tmt_psms.
        Prepared profiles accept floor and scale or m_eff by precursor,
        precursor and plex, or cell. The default scale is one.
    ortho_multi : {"auto", "on", "off"}
        Learn auxiliary weights when an off-target condition space exists.
        These fits report unweighted_storey=True and count raw p-values
        above 0.5 for the null budget while retaining directional ranking.
        Two-group designs bypass the fit. Use "off" to isolate IsoPure.
    load_shock_guard : {"off", "auto", "on"}
        Diagnostics only, stable-core confirmation, or known variable load.
        The guard requires M >= 30 precursors and proteins with K_g >= 3
        precursors each, and we recommend per-precursor (rt, im, charge) for "auto".
    return_receipt_state : bool
        Retain a snapshot of direct hard-intensity fits in the diagnostics
        for export_r_receipt. Defaults to False.
    **kwargs
        Passed straight to :func:`run_ice_v8_c` (for example ``design_matrix``,
        ``contrast``, ``ion_qc``, ``ion_cscore``, ``cell_spec_features``,
        ``normalize_mode``, ``cov_mode``). The default v2 engine uses NP-lfdr-BH.
        Set ``v2_core=False`` for v1.1 inference.
    """
    from .csva import _anchor_options
    csva, controls = _anchor_options(csva, kwargs.pop("controls", None),
                                     control_mask, anchor_factors)
    if controls is not None:
        kwargs["controls"] = controls
    if csva != "off":
        from .csva import _MODES, _integer
        if csva not in _MODES:
            raise ValueError("Invalid csva mode")
        options = {key: kwargs.pop(key) for key in (
            "controls", "dpc", "sigma2", "k_max", "min_df_perp", "sample_ids",
            "premoderated", "peptides") if key in kwargs}
        _integer(options.get("min_df_perp", 20), 2**31-1, "min_df_perp")
        kwargs["_csva_options"] = dict(options, mode=csva)
    return run_ice_v8_c(Y, protein_ids, grp=grp, **kwargs)


__all__ = ["de", "run_ice_v8_c"]
