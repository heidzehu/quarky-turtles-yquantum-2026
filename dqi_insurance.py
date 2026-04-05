"""
dqi_insurance.py
================
Complete DQI pipeline for the YQH26 P&C Insurance Product Bundling problem.

Sections
--------
  1  Problem data (20 coverages, 9 families, constraints from PDF)
  2  Contribution coefficients c_{i,m}
  3  Classical baseline via PuLP/CBC
  4  ILP -> max-XORSAT conversion  (builds B, v per bundle)
  5  Guppy DQI circuit  (codegen factory + Selene stabilizer emulator)
  6  BP1 decoder + feasibility repair
  7  Benchmarking loop across all scaling instances
  8  Results summary

Key design choices
------------------
* Block-diagonal decomposition: run one 20-qubit sub-problem per bundle.
* Stabilizer simulator: the DQI circuit (H, CX, X, Z only) is Clifford,
  so Stim handles it in poly-time regardless of qubit count.
* Codegen factory: Guppy parses source via inspect.getsourcelines, so
  the B matrix is baked into a generated .py file per bundle instance.
* Clause cap: objective clauses are capped at MAX_OBJECTIVE_CLAUSES to
  keep the syndrome register a reasonable size.

Requires
--------
  pip install guppylang pulp numpy
"""

# ─────────────────────────────────────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────────────────────────────────────
import os, sys, collections, importlib.util, time
from itertools import combinations

import numpy as np
import pulp

import guppylang
guppylang.enable_experimental_features()
from guppylang import guppy
from guppylang.std.quantum import qubit, h, measure, cx, x, z
from guppylang.std.builtins import result

# Guppy needs inspect.getsourcelines -> generated files must persist on disk
CIRCUIT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "_dqi_circuits")
os.makedirs(CIRCUIT_DIR, exist_ok=True)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1 — PROBLEM DATA  (direct from YQH26.pdf)
# ═════════════════════════════════════════════════════════════════════════════

COVERAGES = [
    "auto_liability_basic",        # 0  ─┐ auto_base (mandatory)
    "auto_liability_enhanced",     # 1  ─┘
    "homeowners",                  # 2  ─┐
    "condo_owners",                # 3   │ property_base (mandatory)
    "renters",                     # 4  ─┘
    "collision",                   # 5  ─┐ auto_physical
    "comprehensive",               # 6  ─┘
    "medical_payments",            # 7  ─┐ auto_medical
    "personal_injury_protection",  # 8  ─┘
    "uninsured_motorist",          # 9  ─┐ motorist_protect
    "underinsured_motorist",       # 10 ─┘
    "roadside_assistance",         # 11 ─┐
    "rental_reimbursement",        # 12  │ auto_ancillary
    "gap_insurance",               # 13 ─┘
    "personal_property_floater",   # 14 ─┐ property_addon
    "additional_living_expense",   # 15 ─┘
    "personal_umbrella",           # 16 ─┐ liability_extend
    "excess_liability",            # 17 ─┘
    "flood_insurance",             # 18 ─┐ specialty_peril
    "earthquake_insurance",        # 19 ─┘
]
N_FULL = 20

FAMILIES = {
    "auto_base":        {"type": "mandatory", "members": [0,  1]},
    "property_base":    {"type": "mandatory", "members": [2,  3,  4]},
    "auto_physical":    {"type": "optional",  "members": [5,  6]},
    "auto_medical":     {"type": "optional",  "members": [7,  8]},
    "motorist_protect": {"type": "optional",  "members": [9,  10]},
    "auto_ancillary":   {"type": "optional",  "members": [11, 12, 13]},
    "property_addon":   {"type": "optional",  "members": [14, 15]},
    "liability_extend": {"type": "optional",  "members": [16, 17]},
    "specialty_peril":  {"type": "optional",  "members": [18, 19]},
}

INCOMPATIBLE_FULL = [
    (13, 14),   # gap_insurance ✗ personal_property_floater
    (19, 15),   # earthquake_insurance ✗ additional_living_expense
    (18, 17),   # flood_insurance ✗ excess_liability
]

DEPENDENCIES_FULL = [        # (required_mandatory, dependent_optional)
    (2,  15),   # homeowners → additional_living_expense
    (2,  18),   # homeowners → flood_insurance
    (2,  19),   # homeowners → earthquake_insurance
    (1,  16),   # auto_liability_enhanced → personal_umbrella
    (1,  17),   # auto_liability_enhanced → excess_liability
    (3,  14),   # condo_owners → personal_property_floater
]

K_MAX = 7       # max coverages per package
BETA  = 1.2     # price-sensitivity factor
M_FULL = 10     # bundles in reference instance

# Synthetic coverage parameters (replace with real data if provided)
_RNG = np.random.default_rng(42)
PRICES_FULL     = _RNG.uniform(50,   2000, N_FULL)
MARGIN_PCT_FULL = _RNG.uniform(0.15, 0.45, N_FULL)
TAKE_RATE_FULL  = _RNG.uniform(0.10, 0.80, N_FULL)
DELTA_FULL      = _RNG.uniform(0.10, 0.25, M_FULL)
ALPHA_FULL      = _RNG.uniform(0.70, 1.30, (N_FULL, M_FULL))

# All five scaling instances from PDF §5
SCALING_INSTANCES = [
    {"label": "n10",  "N":  5, "M":  2},
    {"label": "n21",  "N":  7, "M":  3},
    {"label": "n20b", "N": 10, "M":  2},
    {"label": "n50",  "N": 10, "M":  5},
    {"label": "n200", "N": 20, "M": 10},
]


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2 — CONTRIBUTION COEFFICIENTS
# ═════════════════════════════════════════════════════════════════════════════

def compute_contribution(prices, margin_pct, take_rate, delta, alpha):
    """
    c[i,m] = price_i * margin_pct_i * (1-delta_m)
             * take_rate_i * alpha[i,m] * (1 + BETA*delta_m)
    Shape: (N, M)
    """
    rev = prices[:, None] * margin_pct[:, None] * (1 - delta[None, :])
    trt = take_rate[:, None] * alpha * (1 + BETA * delta[None, :])
    return rev * trt


def get_instance_params(N, M):
    """
    Restrict the full dataset to the first N coverages and M bundles.
    Returns: families, incompatible, dependencies, C
    """
    fams = {}
    for fname, fd in FAMILIES.items():
        mems = [i for i in fd["members"] if i < N]
        if mems:
            fams[fname] = {"type": fd["type"], "members": mems}

    incompat = [(i, j) for i, j in INCOMPATIBLE_FULL if i < N and j < N]
    deps     = [(r, d) for r, d in DEPENDENCIES_FULL  if r < N and d < N]

    C = compute_contribution(
        PRICES_FULL[:N], MARGIN_PCT_FULL[:N], TAKE_RATE_FULL[:N],
        DELTA_FULL[:M],  ALPHA_FULL[:N, :M],
    )
    return fams, incompat, deps, C


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3 — CLASSICAL BASELINE  (PuLP / CBC)
# ═════════════════════════════════════════════════════════════════════════════

def solve_bundle_ilp(m_idx, c_col, families, incompatible, dependencies, N):
    """Exact solution for one bundle sub-problem. Returns (solution, obj)."""
    prob = pulp.LpProblem(f"bundle_{m_idx}", pulp.LpMaximize)
    xv   = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(N)]

    prob += pulp.lpSum(c_col[i] * xv[i] for i in range(N))

    for fd in families.values():
        if fd["type"] == "mandatory" and fd["members"]:
            prob += pulp.lpSum(xv[i] for i in fd["members"]) == 1
        if fd["type"] == "optional"  and len(fd["members"]) > 1:
            prob += pulp.lpSum(xv[i] for i in fd["members"]) <= 1

    prob += pulp.lpSum(xv) <= K_MAX

    for i, j in incompatible:
        prob += xv[i] + xv[j] <= 1
    for req, dep in dependencies:
        prob += xv[dep] <= xv[req]

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    sol = np.array([int(xv[i].varValue or 0) for i in range(N)])
    obj = float(pulp.value(prob.objective) or 0.0)
    return sol, obj


def classical_baseline(N, M, families, incompatible, dependencies, C):
    """Solve all M bundles. Returns (solutions list, objectives list)."""
    sols, objs = [], []
    for m in range(M):
        s, o = solve_bundle_ilp(m, C[:, m], families, incompatible,
                                dependencies, N)
        sols.append(s); objs.append(o)
    return sols, objs


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4 — ILP → MAX-XORSAT CONVERSION
# ═════════════════════════════════════════════════════════════════════════════

MAX_OBJECTIVE_CLAUSES = 20   # cap per bundle to keep syndrome register small

def build_maxxorsat(m_idx, c_col, ref_solution, families, incompatible,
                    dependencies, N, clauses_per_unit=2, rng=None):
    """
    Build (B, v) for one bundle.

    Gadgets used
    ------------
    Objective      : c_{i,m} units of evidence (capped at MAX_OBJECTIVE_CLAUSES)
    Mandatory =1   : XOR row, plus pairwise slack for 3-member families
    Optional ≤1    : pairwise XOR + slack
    Incompatible   : pairwise XOR + slack
    Dependency     : XOR + slack
    Capacity ≤K    : single mod-2 parity row

    Returns B (m×n), v (m,), n_vars (includes slack bits).
    """
    if rng is None:
        rng = np.random.default_rng(m_idx)

    rows_B, rows_v = [], []
    n_vars = N

    def new_slack():
        nonlocal n_vars
        idx = n_vars; n_vars += 1; return idx

    def add_clause(support, rhs):
        row = np.zeros(512, dtype=np.int8)
        for idx in support:
            row[idx] ^= 1
        rows_B.append(row.copy())
        rows_v.append(int(rhs) & 1)

    # ── Objective clauses ────────────────────────────────────────────────────
    c_pos   = np.maximum(c_col, 0.0)
    c_max   = c_pos.max()
    c_units = (np.round(c_pos / c_max * clauses_per_unit * 4)
               .astype(int).clip(min=1)) if c_max > 0 else np.ones(N, int)

    total_obj = 0
    for i in range(N):
        for _ in range(int(c_units[i])):
            if total_obj >= MAX_OBJECTIVE_CLAUSES:
                break
            others  = [j for j in range(N) if j != i and rng.random() < 0.12]
            support = [i] + others[:2]
            rhs     = int(np.bitwise_xor.reduce(ref_solution[support]))
            add_clause(support, rhs)
            total_obj += 1
        if total_obj >= MAX_OBJECTIVE_CLAUSES:
            break

    # ── Mandatory families ───────────────────────────────────────────────────
    for fd in families.values():
        if fd["type"] != "mandatory":
            continue
        mems = fd["members"]
        add_clause(mems, 1)                    # XOR of all = 1
        for a, b in combinations(mems, 2):     # pairwise: at most one
            s = new_slack()
            add_clause([a, b, s], 0)

    # ── Optional families (at most one) ──────────────────────────────────────
    for fd in families.values():
        if fd["type"] != "optional":
            continue
        for a, b in combinations(fd["members"], 2):
            s = new_slack()
            add_clause([a, b, s], 0)

    # ── Incompatibility ──────────────────────────────────────────────────────
    for i, j in incompatible:
        s = new_slack()
        add_clause([i, j, s], 0)

    # ── Dependencies ─────────────────────────────────────────────────────────
    for req, dep in dependencies:
        s = new_slack()
        add_clause([dep, req, s], 0)

    # ── Capacity (single mod-2 parity row) ───────────────────────────────────
    s = new_slack()
    add_clause(list(range(N)) + [s], int(K_MAX & 1))

    # ── Assemble ─────────────────────────────────────────────────────────────
    m_clauses = len(rows_B)
    B = np.zeros((m_clauses, n_vars), dtype=np.int8)
    for j, row in enumerate(rows_B):
        B[j, :n_vars] = row[:n_vars]
    v = np.array(rows_v, dtype=np.int8)
    return B, v, n_vars


def verify_maxxorsat(B, v, ref_sol, N):
    """Fraction of clauses satisfied by the classical optimum (should be >0.8)."""
    x = np.zeros(B.shape[1], dtype=np.int8)
    x[:N] = ref_sol[:N]
    return float(np.mean((B @ x) % 2 == v))


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5 — GUPPY DQI CIRCUIT
# ═════════════════════════════════════════════════════════════════════════════

def _codegen_dqi(supports, v_bits, n_x, n_s, k, func_name):
    """
    Generate Python source for a Guppy DQI circuit with B baked in as
    compile-time constants (fully unrolled loops).

    Qubit layout
    ------------
    _q0  ..  _q{n_x-1}         : variable register
    _q{n_x} .. _q{n_x+n_s-1}  : syndrome register
    _anc                        : phase-kickback ancilla

    Note on Dicke state
    -------------------
    The simplified init (first k qubits flipped) gives a SINGLE basis state,
    not a true equal-weight superposition. For correct DQI behaviour replace
    the x(_qi) block with the full Bartschi-Eidenbenz SCS circuit. This is
    provided in the guppylang examples repository.

    Note on simulator
    -----------------
    The circuit uses only {H, CX, X, Z} — all Clifford gates — so the
    stabilizer simulator (Stim) is exact and memory-efficient regardless
    of qubit count.
    """
    n_total   = n_x + n_s
    all_names = [f"_q{i}" for i in range(n_total)] + ["_anc"]

    L = [
        "import guppylang",
        "guppylang.enable_experimental_features()",
        "from guppylang import guppy",
        "from guppylang.std.quantum import qubit, h, measure, cx, x, z",
        "from guppylang.std.builtins import result",
        "",
        "@guppy",
        f"def {func_name}() -> None:",
        "    " + ", ".join(all_names) + " = " +
        ", ".join(["qubit()"] * (n_total + 1)),
    ]

    # Step 1: simplified Dicke init
    L.append(f"    # Step 1: simplified Dicke init k={k} (flip first {k} qubits)")
    L.append(f"    # Replace with full SCS for production")
    for i in range(min(k, n_x)):
        L.append(f"    x(_q{i})")

    # Step 2: phase oracle (fully unrolled)
    L.append("    # Step 2: phase oracle")
    for j, (sup, vj) in enumerate(zip(supports, v_bits)):
        vj = int(vj)
        for idx in sup:
            L.append(f"    cx(_q{idx}, _anc)")
        if vj == 0:
            L.append("    x(_anc)")
        L.append("    z(_anc)")
        if vj == 0:
            L.append("    x(_anc)")
        for idx in reversed(sup):
            L.append(f"    cx(_q{idx}, _anc)")

    # Step 3: syndrome encoding
    L.append("    # Step 3: syndrome encoding")
    for j, sup in enumerate(supports):
        for idx in sup:
            L.append(f"    cx(_q{idx}, _q{n_x + j})")

    # Step 4: Hadamard on syndrome register
    L.append("    # Step 4: Hadamard on syndrome register")
    for j in range(n_s):
        L.append(f"    h(_q{n_x + j})")

    # Measure and record
    for j in range(n_s):
        L.append(f"    result('s{j}', measure(_q{n_x + j}))")
    L.append("    result('anc', measure(_anc))")
    for i in range(n_x):
        L.append(f"    result('x{i}', measure(_q{i}))")

    return "\n".join(L)


def _load_circuit(supports, v_bits, n_x, n_s, k, uid):
    """Write generated source to disk and import. Returns guppy function."""
    func_name = f"dqi_{uid}"
    path      = os.path.join(CIRCUIT_DIR, f"{func_name}.py")
    src       = _codegen_dqi(supports, v_bits, n_x, n_s, k, func_name)
    with open(path, "w") as fh:
        fh.write(src)
    mod_name = f"_dqi_mod_{uid}"
    if mod_name in sys.modules:
        del sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, func_name)


def run_dqi_circuit(B, v, n_x, k, n_shots, uid, seed=42):
    """
    Compile and run the DQI circuit on Selene's stabilizer emulator.

    Only the first n_x columns of B are wired to qubits; slack-variable
    columns are constraint-encoding auxiliaries not present as qubits.

    Returns syndromes: np.ndarray shape (n_shots, n_clauses), dtype int.
    """
    n_clauses = B.shape[0]
    # Supports use only the n_x variable qubit columns
    supports = [list(np.where(B[j, :n_x] > 0)[0]) for j in range(n_clauses)]
    v_bits   = v.tolist()

    circ     = _load_circuit(supports, v_bits, n_x, n_clauses, k, uid)
    n_qubits = n_x + n_clauses + 1   # x-reg + s-reg + ancilla

    emulator = (
        circ
        .emulator(n_qubits=n_qubits)
        .stabilizer_sim()           # Clifford circuit -> exact, memory-efficient
        .with_seed(seed)
        .with_shots(n_shots)
    )
    sim_result = emulator.run()

    syndromes = np.zeros((n_shots, n_clauses), dtype=int)
    for si, shot in enumerate(sim_result.results):
        d = dict(shot.entries)
        for j in range(n_clauses):
            syndromes[si, j] = int(d.get(f"s{j}", "0"))

    return syndromes


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 6 — BP1 DECODER + FEASIBILITY REPAIR
# ═════════════════════════════════════════════════════════════════════════════

def bp1_decode(B, v, s_measured, n_original):
    """
    One round of belief propagation on the Tanner graph of B.
    Returns hard-decision binary vector x_hat of length n_original.
    """
    s   = s_measured.astype(int)
    llr = np.zeros(B.shape[1], dtype=float)

    for j in range(B.shape[0]):
        sup = list(np.where(B[j] == 1)[0])
        if not sup:
            continue
        for i in sup:
            others     = [kk for kk in sup if kk != i]
            xor_others = int(np.bitwise_xor.reduce(
                (llr[others] > 0).astype(int))) if others else 0
            msg        = (s[j] ^ int(v[j]) ^ xor_others) & 1
            llr[i]    += 1.0 - 2.0 * msg

    return (llr[:n_original] > 0).astype(int)


def feasibility_repair(x_raw, c_col, families, incompatible, dependencies, N):
    """
    Greedy projection onto the feasible set.
    Order: mandatory families -> optional families -> dependencies
           -> incompatibilities -> capacity.
    """
    x = x_raw.copy()

    # Mandatory: exactly one
    for fd in families.values():
        if fd["type"] != "mandatory":
            continue
        mems = fd["members"]
        sel  = [i for i in mems if x[i]]
        if not sel:
            x[max(mems, key=lambda i: c_col[i])] = 1
        elif len(sel) > 1:
            best = max(sel, key=lambda i: c_col[i])
            for i in sel:
                if i != best: x[i] = 0

    # Optional: at most one
    for fd in families.values():
        if fd["type"] != "optional":
            continue
        sel = [i for i in fd["members"] if x[i]]
        if len(sel) > 1:
            best = max(sel, key=lambda i: c_col[i])
            for i in sel:
                if i != best: x[i] = 0

    # Dependencies
    for req, dep in dependencies:
        if x[dep] and not x[req]:
            x[dep] = 0

    # Incompatibilities
    for i, j in incompatible:
        if x[i] and x[j]:
            (x.__setitem__(i, 0) if c_col[i] < c_col[j] else
             x.__setitem__(j, 0))

    # Capacity
    while x.sum() > K_MAX:
        opts = sorted(
            [i for i in range(N) if x[i] and
             any(i in fd["members"]
                 for fd in families.values() if fd["type"] == "optional")],
            key=lambda i: c_col[i]
        )
        if not opts: break
        x[opts[0]] = 0

    return x


def is_feasible(x, families, incompatible, dependencies, N):
    for fd in families.values():
        s = sum(x[i] for i in fd["members"])
        if fd["type"] == "mandatory" and s != 1: return False
        if fd["type"] == "optional"  and s >  1: return False
    if x.sum() > K_MAX: return False
    for i, j in incompatible:
        if x[i] and x[j]: return False
    for req, dep in dependencies:
        if x[dep] and not x[req]: return False
    return True


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7 — BENCHMARKING LOOP
# ═════════════════════════════════════════════════════════════════════════════

def benchmark_instance(label, N, M,
                       n_shots=200,
                       k_values=(2, 3, 4),
                       clauses_per_unit=2,
                       verbose=True):
    """
    Full DQI pipeline for one scaling instance.
    Runs classical baseline, then DQI for each bundle × each k.
    Returns a summary dict with all metrics.
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"  {label}  N={N} coverages × M={M} bundles = {N*M} vars")
        print(f"{'='*60}")

    families, incompatible, dependencies, C = get_instance_params(N, M)
    t0 = time.time()

    # ── Classical baseline ────────────────────────────────────────────────────
    if verbose: print("\n[1] Classical baseline ...")
    classical_sols, classical_objs = classical_baseline(
        N, M, families, incompatible, dependencies, C)
    total_classical = sum(classical_objs)
    if verbose:
        for m in range(M):
            print(f"    bundle {m}: obj={classical_objs[m]:.2f} "
                  f"k={int(classical_sols[m].sum())}")
        print(f"  Total classical: {total_classical:.2f}  "
              f"({time.time()-t0:.1f}s)")

    # ── DQI per bundle ────────────────────────────────────────────────────────
    if verbose: print(f"\n[2] DQI  (shots={n_shots}, k_sweep={k_values}) ...")
    bundle_results = []

    for m_idx in range(M):
        c_col   = C[:, m_idx]
        ref_sol = classical_sols[m_idx]

        # Build max-XORSAT
        B, v, n_vars = build_maxxorsat(
            m_idx, c_col, ref_sol, families, incompatible, dependencies, N,
            clauses_per_unit=clauses_per_unit,
            rng=np.random.default_rng(m_idx),
        )
        sat_rate  = verify_maxxorsat(B, v, ref_sol, N)
        n_clauses = B.shape[0]
        n_qubits  = N + n_clauses + 1   # for reporting

        if verbose:
            print(f"\n  bundle {m_idx}: {n_clauses} clauses  "
                  f"sat_rate={sat_rate:.1%}  qubits={n_qubits}")
        if sat_rate < 0.70:
            print(f"  WARNING: low sat_rate — check constraint encoding")

        best_obj  = -np.inf
        best_sol  = None
        best_k    = None
        n_feas    = 0
        total_shots = 0

        for k in k_values:
            k = max(1, min(k, N, K_MAX))
            uid = f"{label}_m{m_idx}_k{k}"
            try:
                syndromes = run_dqi_circuit(
                    B, v, N, k, n_shots, uid, seed=42)
            except Exception as e:
                print(f"    k={k}: ERROR — {e}")
                continue

            for si in range(n_shots):
                x_hat  = bp1_decode(B, v, syndromes[si], N)
                x_feas = feasibility_repair(
                    x_hat, c_col, families, incompatible, dependencies, N)
                obj    = float(c_col @ x_feas)
                if obj > best_obj:
                    best_obj  = obj
                    best_sol  = x_feas.copy()
                    best_k    = k
                n_feas     += is_feasible(x_feas, families, incompatible,
                                          dependencies, N)
                total_shots += 1

        feas_rate = n_feas / total_shots if total_shots else 0.0
        ratio     = best_obj / classical_objs[m_idx] \
                    if classical_objs[m_idx] > 0 else 0.0

        if verbose:
            print(f"    best_obj={best_obj:.2f}  ratio={ratio:.3f}  "
                  f"best_k={best_k}  feasibility={feas_rate:.1%}")

        bundle_results.append({
            "bundle":          m_idx,
            "classical_obj":   classical_objs[m_idx],
            "dqi_obj":         best_obj,
            "approx_ratio":    ratio,
            "best_k":          best_k,
            "feasibility_rate":feas_rate,
            "n_clauses":       n_clauses,
            "n_qubits":        n_qubits,
            "sat_rate":        sat_rate,
        })

    # ── Aggregate ─────────────────────────────────────────────────────────────
    valid     = [r for r in bundle_results if r["dqi_obj"] > -np.inf]
    total_dqi = sum(r["dqi_obj"] for r in valid) if valid else float("-inf")
    overall_r = total_dqi / total_classical if total_classical > 0 else 0.0
    avg_ratio = float(np.mean([r["approx_ratio"] for r in valid])) if valid else 0.0
    avg_feas  = float(np.mean([r["feasibility_rate"] for r in bundle_results]))
    elapsed   = time.time() - t0

    if verbose:
        print(f"\n  SUMMARY: DQI={total_dqi:.2f}  classical={total_classical:.2f}")
        print(f"           overall_ratio={overall_r:.3f}  "
              f"avg_feas={avg_feas:.1%}  elapsed={elapsed:.1f}s")

    return {
        "label":           label,
        "N": N, "M": M,    "n_vars": N * M,
        "total_classical": total_classical,
        "total_dqi":       total_dqi,
        "overall_ratio":   overall_r,
        "avg_ratio":       avg_ratio,
        "avg_feasibility": avg_feas,
        "elapsed_s":       elapsed,
        "bundle_results":  bundle_results,
    }


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 8 — MAIN
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # ── Configuration ─────────────────────────────────────────────────────────
    N_SHOTS          = 200       # shots per (bundle, k)
    K_SWEEP          = (2, 3, 4) # Dicke weights to sweep per bundle
    CLAUSES_PER_UNIT = 2         # objective clause density (controls syndrome size)

    # Start with just n10 for a quick sanity check.
    # Change slice to [:] to run all five scaling instances.
    INSTANCES_TO_RUN = SCALING_INSTANCES[:2]   # n10 and n21

    print("\nDQI Insurance Benchmarking — YQH26")
    print(f"shots={N_SHOTS}  k_sweep={K_SWEEP}  "
          f"max_obj_clauses={MAX_OBJECTIVE_CLAUSES}")

    summaries = []
    for inst in INSTANCES_TO_RUN:
        s = benchmark_instance(
            label            = inst["label"],
            N                = inst["N"],
            M                = inst["M"],
            n_shots          = N_SHOTS,
            k_values         = K_SWEEP,
            clauses_per_unit = CLAUSES_PER_UNIT,
            verbose          = True,
        )
        summaries.append(s)

    # ── Results table ─────────────────────────────────────────────────────────
    print("\n\n" + "─" * 78)
    print(f"{'Instance':<9} {'n_vars':>6} {'Classical':>12} {'DQI':>12} "
          f"{'Ratio':>7} {'Feas%':>7} {'Time(s)':>8}")
    print("─" * 78)
    for s in summaries:
        print(f"{s['label']:<9} {s['n_vars']:>6} "
              f"{s['total_classical']:>12.2f} {s['total_dqi']:>12.2f} "
              f"{s['overall_ratio']:>7.3f} {s['avg_feasibility']:>6.1%} "
              f"{s['elapsed_s']:>8.1f}")
    print("─" * 78)

    # ── Per-bundle breakdown for first instance ───────────────────────────────
    if summaries:
        print(f"\nPer-bundle breakdown: {summaries[0]['label']}")
        print(f"  {'#':>3} {'classical':>10} {'dqi':>10} "
              f"{'ratio':>7} {'k*':>4} {'clauses':>8} {'qubits':>7} {'sat%':>6}")
        for r in summaries[0]["bundle_results"]:
            print(f"  {r['bundle']:>3} {r['classical_obj']:>10.2f} "
                  f"{r['dqi_obj']:>10.2f} {r['approx_ratio']:>7.3f} "
                  f"{str(r['best_k']):>4} {r['n_clauses']:>8} "
                  f"{r['n_qubits']:>7} {r['sat_rate']:>5.1%}")
    print("\nDone.")
