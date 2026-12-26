"""Site-level PTM stoichiometry API wrapping the pure ISO C99 ICEMAN engine."""
from __future__ import annotations

from ._engine_v8 import run_ice_ptm_v8_c as _raw_run_ice_ptm_v8_c


def run_ice_ptm_v8_c(Y_site, site_ids, grp=None, *, allow_unadjusted: bool = False, joint=None, global_matrix=None, **kwargs):
    """Run ICEMAN site-level PTM stoichiometry differential abundance.

    Adjusts each modification site by its matched global-protein abundance offset
    inside the censored GLM so total-protein regulation does not masquerade as
    stoichiometry change.

    A matched global assay selects joint inference by default. Set joint=False
    for decoupled adjustment. With joint=True, direct offset rows follow sorted
    unique site IDs. use_hc2_guard defaults to True.

    Raises
    ------
    ValueError
        If neither ``protein_offset`` nor ``Y_global`` is supplied unless
        ``allow_unadjusted=True`` is explicitly set.
    """
    if global_matrix is not None:
        if kwargs.get("Y_global") is not None:
            raise ValueError("Supply one global matrix")
        kwargs["Y_global"] = global_matrix
    if joint is None:
        joint = kwargs.get("v2_core", True) and (
            kwargs.get("Y_global") is not None or kwargs.get("host_unique_proteins") is not None
        )
    if joint:
        kwargs.pop("v2_core", None)
        from ._joint import joint_ptm
        return joint_ptm(Y_site, site_ids, grp, **kwargs)
    has_offset = kwargs.get("protein_offset") is not None
    has_global = kwargs.get("Y_global") is not None
    if not allow_unadjusted and not (has_offset or has_global):
        raise ValueError(
            "iceman.ptm() / run_ice_ptm_v8_c() requires matched host-protein adjustment "
            "via either `protein_offset` or `Y_global` (pass `allow_unadjusted=True` to "
            "run unadjusted site-level DE intentionally)."
        )
    return _raw_run_ice_ptm_v8_c(
        Y_site,
        site_ids,
        grp=grp,
        allow_unadjusted=allow_unadjusted,
        **kwargs,
    )


ptm = run_ice_ptm_v8_c

__all__ = ["ptm", "run_ice_ptm_v8_c"]
