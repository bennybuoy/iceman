"""ICEMAN: Zero-SciPy pure ISO C99 + OpenMP proteomics statistical engine."""
from __future__ import annotations

__version__ = "0.1.0"

from .r_receipts import export_r_receipt, verify_r_receipt
from ._r_receipts_companion import (  # noqa: F401
    render_lmm_r_receipt,
    render_glmm_r_receipt,
    render_glmm_precursor_r_receipt,
    render_omnibus_r_receipt,
    render_ptm_r_receipt,
    render_tmt_r_receipt,
    render_bridge_tmt_r_receipt,
    render_companion_r_receipt,
    verify_companion_r_receipt,
)
from .de import de, run_ice_v8_c  # noqa: F401
from .tmt import rollup_tmt_psms
from .bridge_tmt import bridge_tmt
from .csva import csva
from .lmm import lmm
from .unified import fit_unified, UnifiedResult
from .survival import survival, SurvivalResult
from .glmm import GlmmResult, glmm, glmm_precursor
from .omnibus import OmnibusResult, omnibus, iceman_ns_basis, ns_basis
from .ptm import ptm, run_ice_ptm_v8_c  # noqa: F401
from .formula import parse_formula_design  # noqa: F401
from .loaders import (  # noqa: F401
    load_diann,
    load_spectronaut,
    load_alphadia,
    load_fragpipe,
    load_maxquant,
    load_proteome_discoverer,
)
from .receipts import (  # noqa: F401
    generate_ice_protein_receipt_v8,
    verify_ice_protein_replay_v8,
)
from .xic import (  # noqa: F401
    quantify_hard_anchors,
    load_sage_for_xic,
    run_xic_recovery,
)

# Clean public aliases
generate_ice_protein_receipt = generate_ice_protein_receipt_v8
verify_ice_protein_replay = verify_ice_protein_replay_v8
parse_formula_contrast = parse_formula_design

__all__ = [
    "export_r_receipt", "verify_r_receipt",
    "render_lmm_r_receipt",
    "render_glmm_r_receipt",
    "render_glmm_precursor_r_receipt",
    "render_omnibus_r_receipt",
    "render_ptm_r_receipt",
    "render_tmt_r_receipt",
    "render_bridge_tmt_r_receipt",
    "render_companion_r_receipt",
    "verify_companion_r_receipt",
    "__version__",
    "de",
    "rollup_tmt_psms",
    "bridge_tmt",
    "csva",
    "lmm",
    "fit_unified", "UnifiedResult",
    "survival", "SurvivalResult",
    "glmm",
    "glmm_precursor",
    "GlmmResult",
    "omnibus", "iceman_ns_basis", "ns_basis",
    "OmnibusResult",
    "ptm",
    "run_ice_v8_c",
    "run_ice_ptm_v8_c",
    "parse_formula_design",
    "parse_formula_contrast",
    "load_diann",
    "load_spectronaut",
    "load_alphadia",
    "load_fragpipe",
    "load_maxquant",
    "load_proteome_discoverer",
    "generate_ice_protein_receipt",
    "verify_ice_protein_replay",
    "generate_ice_protein_receipt_v8",
    "verify_ice_protein_replay_v8",
    "quantify_hard_anchors",
    "load_sage_for_xic",
    "run_xic_recovery",
]
