#!/usr/bin/env python3
"""
Zero-SciPy R-Style Formula & Contrast Engine for ICEMAN.

Parses R-style design formulas such as:
    "~ condition"
    "~ condition + lab"
    "~ condition + batch + donor"
    "~ condition + dose + condition:dose"
    "~ condition * batch"
    "~ 0 + condition"

And contrast expressions such as:
    "condition[B] - condition[A]"
    "0.5 * (condition[B] + condition[C]) - condition[A]"
    "condition[B]"

Returns exact full-rank `(X_design, c_contrast, design_columns, info)` with
clear ValueError messages on missing columns, collinearity, or non-estimable contrasts.
Strict zero-SciPy: pure Python + NumPy + pandas only.
"""
from __future__ import annotations

import ast
import itertools
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def _parse_formula_terms(formula: str) -> Tuple[bool, List[Tuple[str, ...]]]:
    s = formula.strip()
    if "~" in s:
        s = s.split("~", 1)[1].strip()
    if not s:
        raise ValueError(f"Empty RHS in formula {formula!r}")

    has_intercept = True
    # Detect explicit intercept removal: "0 + ...", "- 1", "1 - 1"
    raw_tokens = re.split(r"(\+|-)", s)
    signed: List[Tuple[int, str]] = []
    sign = 1
    for tok in raw_tokens:
        t = tok.strip()
        if not t:
            continue
        if t == "+":
            sign = 1
        elif t == "-":
            sign = -1
        else:
            signed.append((sign, t))
            sign = 1

    terms: List[Tuple[str, ...]] = []
    for sg, term in signed:
        if term == "0":
            if sg == 1:
                has_intercept = False
            continue
        if term == "1":
            has_intercept = (sg == 1)
            continue
        if sg == -1:
            raise ValueError(f"Unsupported term subtraction '- {term}' in formula {formula!r}; only '- 1' is supported.")
        if "*" in term:
            factors = [f.strip() for f in term.split("*") if f.strip()]
            # Expand all 2^k - 1 non-empty subsets across orders 1..k (matches R model.matrix)
            for order in range(1, len(factors) + 1):
                for combo in itertools.combinations(factors, order):
                    expanded: List[str] = []
                    for piece in combo:
                        for sub in piece.split(":"):
                            st = sub.strip()
                            if st and st not in expanded:
                                expanded.append(st)
                    if expanded:
                        terms.append(tuple(expanded))
        elif ":" in term:
            factors = tuple(f.strip() for f in term.split(":") if f.strip())
            terms.append(factors)
        else:
            terms.append((term,))

    # Deduplicate preserving order
    uniq: List[Tuple[str, ...]] = []
    for t in terms:
        if t not in uniq:
            uniq.append(t)
    return has_intercept, uniq


def _is_categorical(series: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(series)
    )


def _encode_variable(
    df: pd.DataFrame,
    var: str,
    drop_first: bool,
    levels_map: Dict[str, List[str]],
) -> Tuple[List[np.ndarray], List[str], Dict[str, np.ndarray]]:
    """
    Encode a single variable (categorical or numeric).
    Returns:
      - cols: list of 1D float64 design columns
      - names: matching column names
      - level_vecs: map level -> full indicator vector (used for contrast evaluation)
    """
    if var not in df.columns:
        raise ValueError(f"Formula variable {var!r} not found in sample metadata columns: {list(df.columns)}")
    ser = df[var]
    if ser.isna().any():
        raise ValueError(f"Formula variable {var!r} contains missing (NaN) values.")
    if _is_categorical(ser):
        vals = ser.astype(str).tolist()
        levels = sorted(set(vals))
        levels_map[var] = levels
        level_vecs = {
            lv: np.array([1.0 if v == lv else 0.0 for v in vals], dtype=np.float64)
            for lv in levels
        }
        start_idx = 1 if (drop_first and len(levels) > 1) else 0
        cols = [level_vecs[lv] for lv in levels[start_idx:]]
        names = [f"{var}[{lv}]" for lv in levels[start_idx:]]
        return cols, names, level_vecs
    else:
        arr = pd.to_numeric(ser, errors="raise").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Numeric formula variable {var!r} contains non-finite values.")
        return [arr], [var], {var: arr}


def _eval_contrast_expr(
    expr: str,
    X: np.ndarray,
    design_columns: List[str],
    sample_df: pd.DataFrame,
    has_intercept: bool,
    levels_map: Dict[str, List[str]],
    dropped_ref_vars: set[str],
    intercept_span_cols: Optional[List[int]] = None,
) -> np.ndarray:
    """
    Evaluate an R-style linear contrast string into exact contrast vector c (P,).
    Supports:
      - "condition[B] - condition[A]"
      - "0.5 * (condition[B] + condition[C]) - condition[A]"
      - "condition[A] + condition[B]"
      - "condition[B] + 0.5 * condition[B]:batch[B2]"
      - "condition[B]" (single coefficient)
    """
    s = expr.strip()
    if not s:
        raise ValueError("Contrast expression is empty.")

    P = len(design_columns)

    # Direct exact match to a design matrix column name (returns single coefficient)
    if s in design_columns:
        c = np.zeros(P, dtype=np.float64)
        c[design_columns.index(s)] = 1.0
        return c

    # Intercept basis vector for level-mean expressions on treatment-coded factors
    ref_vars_ordered = sorted(dropped_ref_vars)
    ref_slot = {v: P + k for k, v in enumerate(ref_vars_ordered)}
    P_ext = P + len(ref_vars_ordered)
    intercept_vec = np.zeros(P, dtype=np.float64)
    if has_intercept and "(Intercept)" in design_columns:
        intercept_vec[design_columns.index("(Intercept)")] = 1.0
    elif intercept_span_cols:
        w = 1.0 / float(len(intercept_span_cols))
        for idx in intercept_span_cols:
            intercept_vec[idx] = w

    tok_map: Dict[str, np.ndarray] = {}

    def _add_tok(vec: np.ndarray) -> str:
        key = f"__T{len(tok_map)}__"
        if vec.shape[0] == P:
            ext = np.zeros(P_ext, dtype=np.float64)
            ext[:P] = vec
            tok_map[key] = ext
        else:
            tok_map[key] = vec
        return key

    # 1. Interaction tokens like `group[B]:batch[B2]` or `group[B]:age`
    atom_re = r"(?:[A-Za-z_][A-Za-z0-9_\.]*\[[^\[\]]+\]|[A-Za-z_][A-Za-z0-9_\.]*)"
    inter_pattern = re.compile(rf"({atom_re}(?::{atom_re})+)")
    part_cat_re = re.compile(r"^([A-Za-z_][A-Za-z0-9_\.]*)\[([^\[\]]+)\]$")

    col_part_lookup: Dict[Tuple[str, ...], int] = {}
    for idx, cname in enumerate(design_columns):
        if ":" in cname:
            col_part_lookup[tuple(sorted(cname.split(":")))] = idx

    def _build_inter_vec(raw_tok: str) -> np.ndarray:
        if raw_tok in design_columns:
            v = np.zeros(P, dtype=np.float64)
            v[design_columns.index(raw_tok)] = 1.0
            return v
        parts = [p.strip() for p in raw_tok.split(":")]
        canon = ":".join(parts)
        if canon in design_columns:
            v = np.zeros(P, dtype=np.float64)
            v[design_columns.index(canon)] = 1.0
            return v
        perm_key = tuple(sorted(parts))
        if perm_key in col_part_lookup:
            v = np.zeros(P, dtype=np.float64)
            v[col_part_lookup[perm_key]] = 1.0
            return v
        # Check whether this is a valid aliased reference-level interaction (equals 0 vector)
        has_ref_part = False
        for part in parts:
            m = part_cat_re.match(part)
            if m:
                var, lv = m.group(1), m.group(2).strip()
                if var not in sample_df.columns or var not in levels_map or lv not in levels_map[var]:
                    raise ValueError(
                        f"Unknown interaction contrast term {raw_tok!r}; design_columns={design_columns}"
                    )
                if var in dropped_ref_vars and lv == levels_map[var][0]:
                    has_ref_part = True
            else:
                if part not in sample_df.columns:
                    raise ValueError(
                        f"Unknown interaction contrast term {raw_tok!r}; design_columns={design_columns}"
                    )
        if has_ref_part:
            return np.zeros(P, dtype=np.float64)
        raise ValueError(
            f"Interaction contrast term {raw_tok!r} not present in design_columns={design_columns}"
        )

    rewritten = inter_pattern.sub(lambda m: _add_tok(_build_inter_vec(m.group(1))), s)

    # 2. Explicit `(Intercept)` token if written inside an expression
    if "(Intercept)" in rewritten:
        if "(Intercept)" not in design_columns:
            raise ValueError("Contrast references '(Intercept)' on a no-intercept design.")
        v_int = np.zeros(P, dtype=np.float64)
        v_int[design_columns.index("(Intercept)")] = 1.0
        rewritten = rewritten.replace("(Intercept)", _add_tok(v_int))

    # 3. Single `var[level]` tokens
    pattern = re.compile(r"([A-Za-z_][A-Za-z0-9_\.]*)\[([^\[\]]+)\]")

    # Track dropped reference-level weights in dedicated algebraic slots during
    # AST evaluation so zero-weight or cancelling terms like `0 * group[A]` or
    # `group[A] - group[A]` cancel exactly before resolving cell-mean intercepts.
    def _build_coeff_vec(var: str, level: str) -> np.ndarray:
        col_name = f"{var}[{level}]"
        if var not in sample_df.columns:
            raise ValueError(f"Contrast variable {var!r} not in sample metadata columns: {list(sample_df.columns)}")
        if col_name in design_columns:
            v = np.zeros(P_ext, dtype=np.float64)
            v[design_columns.index(col_name)] = 1.0
            return v
        # Reference level (dropped when treatment-coded): stored in its algebraic ref slot
        if var in dropped_ref_vars and var in levels_map and level in levels_map[var]:
            v = np.zeros(P_ext, dtype=np.float64)
            v[ref_slot[var]] = 1.0
            return v
        # Check if numeric variable
        if level == "" and var in design_columns:
            v = np.zeros(P, dtype=np.float64)
            v[design_columns.index(var)] = 1.0
            return v
        raise ValueError(
            f"Contrast level {var}[{level}] not found. Available levels for {var!r}: "
            f"{levels_map.get(var, 'not categorical')}; design_columns={design_columns}"
        )

    def _repl(m: re.Match) -> str:
        var, lv = m.group(1), m.group(2).strip()
        return _add_tok(_build_coeff_vec(var, lv))

    rewritten = pattern.sub(_repl, rewritten)

    # 4. Also allow bare numeric design column names
    for i, cname in enumerate(design_columns):
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_\.]*", cname) and re.search(rf"\b{re.escape(cname)}\b", rewritten):
            v = np.zeros(P, dtype=np.float64)
            v[i] = 1.0
            key = _add_tok(v)
            rewritten = re.sub(rf"\b{re.escape(cname)}\b", key, rewritten)

    try:
        tree = ast.parse(rewritten, mode="eval")
    except SyntaxError as exc:
        raise ValueError(
            f"Invalid contrast expression {expr!r}. Use linear combinations of design columns or "
            f"factor levels such as 'group[B] - group[A]', '0.5 * (group[B] + group[C]) - group[A]', "
            f"or 'group[B] + 0.5 * group[B]:batch[B2]'."
        ) from exc

    def _walk(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            fv = float(node.value)
            if not np.isfinite(fv):
                raise ValueError(f"Non-finite constant {fv!r} in contrast {expr!r}")
            return fv
        if isinstance(node, ast.Name):
            if node.id in tok_map:
                return tok_map[node.id]
            raise ValueError(f"Unknown symbol {node.id!r} in contrast {expr!r}")
        if isinstance(node, ast.UnaryOp):
            val = _walk(node.operand)
            if isinstance(node.op, ast.UAdd):
                return val
            if isinstance(node.op, ast.USub):
                return -val
        if isinstance(node, ast.BinOp):
            left = _walk(node.left)
            right = _walk(node.right)
            if isinstance(node.op, ast.Add):
                if isinstance(left, np.ndarray) != isinstance(right, np.ndarray):
                    raise ValueError(f"Cannot add scalar and contrast vector in {expr!r}")
                return left + right
            if isinstance(node.op, ast.Sub):
                if isinstance(left, np.ndarray) != isinstance(right, np.ndarray):
                    raise ValueError(f"Cannot subtract scalar and contrast vector in {expr!r}")
                return left - right
            if isinstance(node.op, ast.Mult):
                if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
                    raise ValueError(f"Nonlinear vector*vector contrast is not allowed in {expr!r}")
                return left * right
            if isinstance(node.op, ast.Div):
                if isinstance(right, np.ndarray):
                    raise ValueError(f"Cannot divide by vector in contrast {expr!r}")
                if float(right) == 0.0:
                    raise ValueError(f"Division by zero in contrast {expr!r}")
                return left / right
        raise ValueError(f"Unsupported syntax in contrast {expr!r}")

    vec_ext = _walk(tree)
    if not isinstance(vec_ext, np.ndarray):
        raise ValueError(f"Contrast {expr!r} did not evaluate to a coefficient vector.")
    if not np.all(np.isfinite(vec_ext)):
        raise ValueError(f"Contrast {expr!r} evaluated to non-finite coefficients.")
    vec = vec_ext[:P].copy()
    for k, var in enumerate(ref_vars_ordered):
        w_ref = float(vec_ext[P + k])
        if abs(w_ref) > 1e-12:
            non_ref_sum = sum(
                float(vec[idx]) for idx, cname in enumerate(design_columns)
                if cname.startswith(f"{var}[") and ":" not in cname
            )
            vec = vec + (w_ref + non_ref_sum) * intercept_vec
    if float(np.linalg.norm(vec)) <= 1e-12:
        raise ValueError(f"Contrast {expr!r} evaluates to the zero vector (non-estimable or identical levels).")
    return vec.astype(np.float64)


def parse_formula_design(
    formula: str,
    sample_df: pd.DataFrame,
    contrast: str | Sequence[float] | np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
    """
    Build exact full-rank design matrix `X` and contrast vector `c` from an R-style formula.

    Returns:
        (X_design, c_contrast, design_columns, info)
    Raises:
        ValueError on missing variables, collinear/rank-deficient X, or zero/non-estimable contrast.
    """
    if not isinstance(sample_df, pd.DataFrame) or len(sample_df) == 0:
        raise ValueError("sample_df must be a non-empty pandas DataFrame.")
    df = sample_df.reset_index(drop=True)
    n = len(df)
    has_intercept, terms = _parse_formula_terms(formula)

    cols: List[np.ndarray] = []
    names: List[str] = []
    levels_map: Dict[str, List[str]] = {}
    if has_intercept:
        cols.append(np.ones(n, dtype=np.float64))
        names.append("(Intercept)")

    # Encode main effects and interactions following R model.matrix / Wilkinson-Rogers coding:
    # - Without an intercept, the FIRST categorical main effect keeps all levels (cell-means coding)
    #   and absorbs the constant subspace; numeric main effects do not absorb the intercept.
    # - For an interaction term T, categorical factor f uses treatment coding (drop_first=True)
    #   whenever the complementary sub-term T \ {f} is already present in the model.
    term_sets = [frozenset(t) for t in terms]
    intercept_absorbed = has_intercept
    dropped_ref_vars: set[str] = set()
    intercept_span_cols: Optional[List[int]] = None

    for term in terms:
        if len(term) == 1:
            var = term[0]
            if var not in df.columns:
                raise ValueError(f"Formula variable {var!r} not found in sample metadata columns: {list(df.columns)}")
            is_cat = _is_categorical(df[var])
            drop_first = intercept_absorbed if is_cat else False
            vcols, vnames, _ = _encode_variable(df, var, drop_first=drop_first, levels_map=levels_map)
            start_col = len(cols)
            cols.extend(vcols)
            names.extend(vnames)
            if is_cat:
                if drop_first and len(levels_map.get(var, ())) > 1:
                    dropped_ref_vars.add(var)
                elif not intercept_absorbed:
                    intercept_absorbed = True
                    intercept_span_cols = list(range(start_col, len(cols)))
        else:
            tset = frozenset(term)
            cur_cols = [np.ones(n, dtype=np.float64)]
            cur_names = [""]
            for var in term:
                comp = tset - {var}
                drop_f = comp in term_sets
                vcols, vnames, _ = _encode_variable(df, var, drop_first=drop_f, levels_map=levels_map)
                new_cols, new_names = [], []
                for c_a, n_a in zip(cur_cols, cur_names):
                    for c_b, n_b in zip(vcols, vnames):
                        new_cols.append(c_a * c_b)
                        new_names.append(f"{n_a}:{n_b}" if n_a else n_b)
                cur_cols, cur_names = new_cols, new_names
            cols.extend(cur_cols)
            names.extend(cur_names)

    if not cols:
        raise ValueError(f"Formula {formula!r} produced zero design columns.")

    X = np.column_stack(cols).astype(np.float64)
    P = X.shape[1]
    rank = int(np.linalg.matrix_rank(X))
    if rank < P:
        # Identify collinear column(s) clearly using QR column check
        redundant = []
        kept: List[np.ndarray] = []
        for j, cname in enumerate(names):
            trial = np.column_stack(kept + [X[:, j]]) if kept else X[:, j : j + 1]
            if int(np.linalg.matrix_rank(trial)) <= len(kept):
                redundant.append(cname)
            else:
                kept.append(X[:, j])
        raise ValueError(
            f"Design matrix from formula {formula!r} is rank-deficient: rank={rank} < P={P}. "
            f"Collinear/redundant columns: {redundant}. Full columns: {names}."
        )

    if contrast is None:
        # Default: test first non-intercept column
        c = np.zeros(P, dtype=np.float64)
        idx = 1 if (has_intercept and P > 1) else 0
        c[idx] = 1.0
        c_desc = names[idx]
    elif isinstance(contrast, str):
        c = _eval_contrast_expr(
            contrast, X, names, df, has_intercept, levels_map, dropped_ref_vars, intercept_span_cols
        )
        c_desc = contrast
    else:
        c = np.asarray(contrast, dtype=np.float64)
        if c.shape != (P,):
            raise ValueError(f"Contrast vector shape {c.shape} does not match design columns P={P} ({names}).")
        if not np.all(np.isfinite(c)):
            raise ValueError("Contrast vector contains NaN or Inf values (non-estimable).")
        if float(np.linalg.norm(c)) <= 1e-12:
            raise ValueError("Contrast vector is zero (non-estimable).")
        c_desc = "vector"

    cond = float(np.linalg.cond(X))
    info = {
        "formula": formula,
        "has_intercept": has_intercept,
        "n_samples": n,
        "n_params": P,
        "rank": rank,
        "condition_number": round(cond, 4),
        "design_columns": names,
        "levels_map": levels_map,
        "contrast_expr": c_desc,
    }
    return X, c, names, info
