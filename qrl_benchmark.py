#!/usr/bin/env python3
"""CFQT curriculum-sequencing benchmark: simulator, baselines, H-PPO, H-PPO+GNN, evaluation.
See README.md. Environment variables: QRL_PROFILE (smoke|quick|standard|full), QRL_OUT, QRL_TIME_LIMIT_H."""
# ---- USER SETTINGS (edit here) ----
import os
os.environ.setdefault("QRL_PROFILE", "full")        # smoke | quick | standard | full
os.environ.setdefault("QRL_TIME_LIMIT_H", "10")         # hours after which no new training work is started

# ===== imports, run profile, paths =====
import os, sys, json, time, math, random, shutil, logging, zipfile, platform, warnings, pickle, contextlib, glob, traceback
from pathlib import Path
from dataclasses import dataclass, asdict, replace
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
warnings.filterwarnings("ignore")
try:
    import torch, torch.nn as nn
    from torch.distributions import Categorical
    TORCH = True
except ImportError:
    TORCH = False; print("WARNING: torch not found -> RL stages are skipped")

PROFILE = os.environ.get("QRL_PROFILE", "standard")     # "smoke" | "quick" | "standard" | "full"
TIME_LIMIT_H = float(os.environ.get("QRL_TIME_LIMIT_H", "10"))   # stop starting new training work after this many hours 
T_START = time.time()
def time_left_h(): return TIME_LIMIT_H - (time.time() - T_START) / 3600

PROFILES = {
 "smoke":    dict(seeds=[0],            updates=4,   n_envs=16,  n_steps=24,  n_eval=8,   val_n=6,  eval_every=2,  dqn_iters=150,   dqn_envs=16, knn_envs=16, knn_steps=40,  ft_updates=3,  ft_every=1, ft_eval_n=8,   fams=["F1-ZPD", "F6-StrictGate"]),
 "quick":    dict(seeds=[0],            updates=60,  n_envs=128, n_steps=128, n_eval=60,  val_n=20, eval_every=10, dqn_iters=6000,  dqn_envs=64, knn_envs=128, knn_steps=150, ft_updates=20, ft_every=5, ft_eval_n=60,  fams=None),
 "standard": dict(seeds=[0, 1, 2],      updates=300, n_envs=128, n_steps=128, n_eval=200, val_n=40, eval_every=10, dqn_iters=60000, dqn_envs=64, knn_envs=256, knn_steps=200, ft_updates=40, ft_every=5, ft_eval_n=150, fams=None),
 "full":     dict(seeds=[0, 1, 2, 3, 4], updates=700, n_envs=128, n_steps=128, n_eval=300, val_n=60, eval_every=10, dqn_iters=100000, dqn_envs=64, knn_envs=256, knn_steps=250, ft_updates=60, ft_every=5, ft_eval_n=300, fams=None),
}
PC = dict(PROFILES[PROFILE])

OUT = Path(os.environ.get("QRL_OUT", "./qrl_out"))
for sub in ["logs", "figures", "tables", "data", "runs", "evalcache"]: (OUT / sub).mkdir(parents=True, exist_ok=True)
# resume: runs/ and evalcache/ inside OUT are reused when present
DEVICE = (torch.device("cuda" if torch.cuda.is_available() else "cpu") if TORCH else None)
if TORCH: torch.set_num_threads(2)
print(f"profile={PROFILE} | out={OUT} | device={DEVICE} | torch={torch.__version__ if TORCH else None}")
if TORCH and DEVICE.type == "cpu": print("WARNING: no GPU found; training will be slow.")

# ===== logging, utilities, plotting style =====
def get_logger():
    lg = logging.getLogger("qrl"); lg.setLevel(logging.INFO); lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(OUT / "logs" / "run.log"); fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt)
    lg.addHandler(fh); lg.addHandler(sh); return lg
LOG = get_logger(); STAGE_TIMES = {}; STAGE_STATUS = {}

def run_stage(name, fn, critical=False):
    """Runs a pipeline stage; a failure is logged with traceback and the pipeline continues (unless critical)."""
    LOG.info(f"=== STAGE START: {name}"); t0 = time.time()
    try: fn(); STAGE_STATUS[name] = "ok"
    except Exception as e:
        STAGE_STATUS[name] = f"FAILED: {type(e).__name__}: {e}"
        LOG.info("!!! STAGE FAILED: " + name + "\n" + traceback.format_exc())
        (OUT / "logs" / f"error_{name}.txt").write_text(traceback.format_exc())
        if critical: raise
    STAGE_TIMES[name] = round(time.time() - t0, 1); LOG.info(f"=== STAGE END: {name} ({STAGE_TIMES[name]} s) [{STAGE_STATUS[name]}]")
    json.dump(dict(times=STAGE_TIMES, status=STAGE_STATUS), open(OUT / "logs" / "stage_times.json", "w"), indent=1)

def set_seed(s):
    random.seed(s); np.random.seed(s)
    if TORCH: torch.manual_seed(s); torch.cuda.manual_seed_all(s)

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"
GREY = "#8d8c87"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "legend.frameon": False, "figure.dpi": 110, "lines.linewidth": 2.0})
SEQ = LinearSegmentedColormap.from_list("seq", [SURF, "#9ec5f0", BLUE, "#0f3d75"])
def savefig(fig, name):
    fig.tight_layout(); fig.savefig(OUT / "figures" / f"{name}.png", dpi=200); fig.savefig(OUT / "figures" / f"{name}.pdf"); plt.show(); plt.close(fig)
def fmt_v(v):
    if isinstance(v, (float, np.floating)): return "" if np.isnan(v) else f"{v:.3f}"
    return str(v)
def df_to_md(df):
    cols = list(df.columns); L = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows(): L.append("| " + " | ".join(fmt_v(v) for v in r) + " |")
    return "\n".join(L)
def save_table(df, name, index=False):
    d = df.reset_index() if index else df
    d.to_csv(OUT / "tables" / f"{name}.csv", index=False); (OUT / "tables" / f"{name}.md").write_text(df_to_md(d))
    try: d.to_latex(OUT / "tables" / f"{name}.tex", index=False, float_format="%.3f")
    except Exception: pass
    return d
def boot_ci(x, rng, nb=500):
    x = np.asarray(x, float)
    if len(x) < 2: return (np.nan, np.nan)
    m = x[rng.integers(0, len(x), (nb, len(x)))].mean(1); return tuple(np.percentile(m, [2.5, 97.5]))

# ===== CELL: CFQT v3.0 domain (single source of truth: simulator AND rating sheet) =====
CONCEPTS = [
 ("1.1","Basic quantum concepts"),("1.2","Mathematical formalism and information theory"),
 ("2.1","Atomic physics"),("2.2","Quantum optics and electrodynamics"),("2.3","Solid-state physics"),("2.4","Quantum many-body and open quantum systems"),
 ("3.1","Laboratory techniques, noise and shielding"),("3.2","Solid-state technologies, nanotechnologies"),("3.3","Optical technologies"),("3.4","Control technologies"),("3.5","Computers and software"),
 ("4.1","Superconducting electronic circuits"),("4.2","Spin-based systems"),("4.3","Neutral atoms and ions"),("4.4","Photonic systems"),("4.5","Emerging qubit concepts"),("4.6","Quantum state control"),("4.7","Hybrid quantum-classical systems"),("4.8","Technology realisation"),
 ("5.1","Quantum computing: basics"),("5.2","Quantum simulators"),("5.3","Quantum programming tools, software stack, error correction"),("5.4","Quantum computing subroutines"),("5.5","Quantum algorithms"),("5.6","Applications of quantum computing and simulation"),
 ("6.1","Quantum sensing: basics"),("6.2","Electromagnetic field sensors"),("6.3","Temperature, particle and pressure sensors"),("6.4","Inertial and gravity sensors"),("6.5","Quantum imaging"),("6.6","Atomic clocks"),("6.7","Applications of quantum sensors"),
 ("7.1","Quantum communication: basics"),("7.2","Quantum random number generators"),("7.3","Quantum key distribution"),("7.4","Applications of quantum cryptography"),("7.5","Infrastructure for quantum information networks"),("7.6","Systems networks, quantum internet applications"),
 ("8.1","Industry landscape and market analysis"),("8.2","Business strategy, entrepreneurship and management"),("8.3","Impact and responsibility"),("8.4","Education and communication"),
]
K = len(CONCEPTS); CID = [c[0] for c in CONCEPTS]; CNAME = [c[1] for c in CONCEPTS]
DOMAINS = {1:"Concepts & foundations",2:"Physical foundations",3:"Enabling technologies",4:"Quantum hardware",5:"Quantum computing & simulation",6:"Quantum sensors & imaging",7:"Quantum communication & networks",8:"Valorisation"}
DOM = np.array([int(c[0].split(".")[0]) for c in CID])
AREAS = ["I Concepts", "II HW&SW engineering", "III Applications & strategy"]
LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"]
TAU = np.array([.30, .42, .55, .68, .80, .90])

# draft emphasis of each subdomain in the three proficiency areas (0 none, 1 moderate, 2 central) -> rated by experts
EMPH = np.array([
 (2,0,0),(2,1,0),(2,1,0),(2,1,0),(2,1,0),(2,0,0),
 (1,2,0),(1,2,0),(1,2,0),(0,2,0),(0,2,1),
 (1,2,0),(1,2,0),(1,2,0),(1,2,0),(2,1,0),(1,2,0),(0,2,1),(0,2,1),
 (2,1,0),(1,2,1),(0,2,1),(1,2,0),(2,1,1),(0,1,2),
 (2,1,0),(1,2,1),(1,2,1),(1,2,1),(1,2,1),(1,2,1),(0,1,2),
 (2,1,0),(1,2,1),(1,2,1),(0,1,2),(0,2,1),(0,1,2),
 (0,0,2),(0,0,2),(0,0,2),(0,0,2)], float)
# draft level at which a subdomain is first expected (0=A1 ... 4=C1) -> rated by experts
ENTRY = np.array([0,1, 2,2,2,3, 2,2,2,2,1, 2,2,2,2,3,2,3,3, 0,2,1,2,2,1, 0,2,2,2,2,2,1, 0,1,1,2,2,3, 0,1,0,1])
# draft prerequisite edges (src, dst, strength 2=essential 1=helpful), indices into CONCEPTS -> rated by experts
_E = [(0,1,1),(0,2,2),(1,2,1),(0,3,2),(1,3,2),(0,4,2),(1,4,1),(0,5,2),(1,5,2),
 (2,13,2),(3,8,2),(3,14,2),(4,7,2),(4,11,2),(3,11,1),(4,12,2),(5,15,1),(0,16,2),(1,16,1),(9,16,1),
 (6,11,1),(6,12,1),(6,13,1),(16,11,1),(10,21,1),(0,19,2),(1,19,1),(19,20,2),(19,21,2),(19,22,2),(21,22,1),(22,23,2),(1,23,1),
 (23,24,2),(20,24,1),(22,24,1),(11,18,1),(12,18,1),(13,18,1),(14,18,1),(16,18,1),(6,18,1),(16,17,1),(21,17,2),(9,17,1),
 (0,25,2),(25,26,2),(25,27,2),(25,28,2),(25,29,2),(25,30,2),(2,30,2),(3,26,1),(26,31,1),(27,31,1),(28,31,1),(29,31,1),(30,31,2),
 (0,32,2),(32,33,2),(32,34,2),(1,34,1),(34,35,2),(33,35,1),(23,35,1),(34,36,2),(36,37,2),(35,37,1),
 (24,38,1),(31,38,1),(35,38,1),(38,39,2),(38,40,1),(0,41,1),(40,41,1)]
EDGES_DRAFT = [(a,b,s) for a,b,s in _E]
# profiles: CFQT v3.0 levels per area (None = not required) and a draft specialisation cluster for C-levels
PROFILE_LEVELS = {"P1":(0,0,0),"P2":(None,None,0),"P3":(1,1,1),"P4":(0,2,0),"P5":(1,1,3),"P6":(2,3,1),"P7":(3,5,2),"P8":(3,3,5),"P9":(5,2,1)}
PROFILE_NAMES = {"P1":"QT awareness","P2":"QT-aware non-specialist (III only)","P3":"QT general practitioner","P4":"QT practitioner (technician/user)","P5":"QT business-oriented","P6":"QT engineer","P7":"QT HW/SW specialist","P8":"QT business analyst","P9":"QT researcher/specialist (concepts)"}
SPEC = {"P7":[11,16,18,9,17,21], "P8":[24,31,35,37,38,39,40,41], "P9":[0,1,2,3,4,5,15]}   # specialisation clusters (revised after expert profile checks)
TRAIN_P = ["P1","P2","P3","P5","P7","P8"]; HELD_P = ["P4","P6","P9"]      # held-out profiles = strict zero-shot test

def build_graph(edges):
    P = np.zeros((K,K))
    for a,b,s in edges: P[b,a] = s/2.0                     # P[k,j] = strength of prerequisite j of k
    nP = P.sum(1)
    R = (P>0).astype(float); anc = R.copy()                # transitive closure (ancestors)
    for _ in range(K): anc = np.clip(anc + anc@R, 0, 1)
    assert np.diag(anc).sum()==0, "prerequisite graph has a cycle"
    DESC = anc.T.copy(); DESC = DESC + np.eye(K); DESC = np.clip(DESC,0,1)   # DESC[k,j]=1 if j==k or j depends on k
    DEPTH = np.zeros(K)
    for _ in range(K): DEPTH = np.where(nP>0, 1+ (R*DEPTH[None]).max(1), 0)
    return P, nP, anc, DESC, DEPTH

def targets(levels, spec=(), emph=None, entry=None):
    """Required mastery per subdomain for a CFQT profile (levels = (I, II, III), each None or 0..5).
    Rules (revised after expert profile checks):
      1. a subdomain is required through an area only if that area is its PRIMARY area (highest emphasis) and the level reaches the subdomain's entry level;
      2. FOCUS = the area(s) with the profile's highest level; focus subdomains get full depth TAU[level]; for C-levels only the profile's specialisation cluster is deep;
      3. everything else that is required gets breadth depth, capped at TAU[B1]."""
    emph = EMPH if emph is None else emph; entry = ENTRY if entry is None else entry
    lv = [l for l in levels if l is not None]; top = max(lv) if lv else 0
    T = np.zeros(K)
    for k in range(K):
        prim = emph[k].max(); best = 0.0
        for a, l in enumerate(levels):
            if l is None or emph[k, a] <= 0 or emph[k, a] < prim - .5 or entry[k] > l: continue
            focus = (l == top) and (l < 4 or k in spec)
            best = max(best, TAU[l] if focus else min(TAU[l], TAU[2]))
        T[k] = best
    return np.where(T >= .12, T, 0.0).astype(np.float32)

# validity decoys shown to raters in the rating sheet (reversed essential edges; a careful rater should rate them 0)
DECOYS = [(b, a) for a, b in [(0,19),(19,22),(22,23),(25,26),(32,34),(34,35),(0,3),(2,13)]]

# ===== CELL: expert ratings -> consensus graph / emphasis / entry levels (falls back to the DRAFT when no rating files are found) =====
def qwk(a, b, lo, hi):
    """quadratic-weighted Cohen's kappa for ordinal ratings in [lo, hi]"""
    a, b = np.asarray(a, int) - lo, np.asarray(b, int) - lo; n = hi - lo + 1
    O = np.zeros((n, n)); 
    for x, y in zip(a, b): O[x, y] += 1
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1); W = (np.arange(n)[:, None] - np.arange(n)[None]) ** 2 / max((n - 1) ** 2, 1)
    return 1 - (W * O).sum() / max((W * E).sum(), 1e-12)

def find_rating_files():
    pats = ["./**/*CFQT_rating*.xlsx"]
    fs = sorted({f for p in pats for f in glob.glob(p, recursive=True) if "TEMPLATE" not in f.upper()})
    return fs

def read_rater(f):
    x = pd.ExcelFile(f)
    ed = x.parse("2_Prerequisites", dtype={"from_id": str, "to_id": str}); ed = ed.dropna(subset=["rating"])
    sd = x.parse("3_Subdomain_profile", dtype={"id": str})
    ms = x.parse("4_Missing_prereqs", dtype={"from_id": str, "to_id": str}) if "4_Missing_prereqs" in x.sheet_names else pd.DataFrame()
    pc = x.parse("5_Profile_check") if "5_Profile_check" in x.sheet_names else pd.DataFrame()
    return dict(file=f, edges=ed, sub=sd, missing=ms, prof=pc)

def build_consensus():
    """Returns dict(edges, emph, entry, source, agreement DataFrame, notes)."""
    files = find_rating_files(); out = dict(edges=list(EDGES_DRAFT), emph=EMPH.copy(), entry=ENTRY.copy(), source="DRAFT (no expert ratings found)", agree=None, files=files)
    if len(files) < 2: LOG.info(f"rating files found: {len(files)} -> using DRAFT graph/emphasis/entry levels (a full run needs both raters' files)"); return out
    try:
        R = [read_rater(f) for f in files[:2]]
        idm = {c: i for i, c in enumerate(CID)}
        def edge_sheet(r): return {(idm[str(a)], idm[str(b)]): float(v) for a, b, v in zip(r["edges"].from_id, r["edges"].to_id, r["edges"].rating)}
        def edge_vec(r):
            d = {(idm[str(a)], idm[str(b)]): float(v) for a, b, v in zip(r["edges"].from_id, r["edges"].to_id, r["edges"].rating)}
            for _, m in r["missing"].iterrows():
                try:
                    if pd.notna(m.get("from_id")) and pd.notna(m.get("to_id")) and pd.notna(m.get("rating")): d[(idm[str(m["from_id"])], idm[str(m["to_id"])])] = float(m["rating"])
                except Exception: pass
            return d
        d1, d2 = edge_vec(R[0]), edge_vec(R[1]); keys = sorted(set(d1) | set(d2))
        e1 = [d1.get(k, 0) for k in keys]; e2 = [d2.get(k, 0) for k in keys]
        common = sorted(set(edge_sheet(R[0])) & set(edge_sheet(R[1]))); c1 = [edge_sheet(R[0])[k] for k in common]; c2 = [edge_sheet(R[1])[k] for k in common]
        ed = [(a, b, float(np.mean([x, y]))) for (a, b), x, y in zip(keys, e1, e2) if np.mean([x, y]) >= 1.0]
        ed.sort(key=lambda t: -t[2]); kept = []
        for e in ed:                                           # drop edges that would create a cycle (lowest-rated first to go)
            try: build_graph(kept + [e]); kept.append(e)
            except AssertionError: LOG.info(f"  dropped cyclic edge {CID[e[0]]}->{CID[e[1]]}")
        ed = kept
        dec = [(d1.get(k, 0) + d2.get(k, 0)) / 2 for k in DECOYS]
        # emphasis and entry
        def sub_arr(r, cols):
            s = r["sub"].set_index("id"); return np.array([[float(s.loc[c, col]) for col in cols] for c in CID])
        ac = ["area_I", "area_II", "area_III"]
        em1, em2 = sub_arr(R[0], ac), sub_arr(R[1], ac);
        def entry_arr(r):
            s = r["sub"].set_index("id"); return np.array([LEVELS.index(str(s.loc[c, "entry_level"]).strip()) for c in CID])
        en1, en2 = entry_arr(R[0]), entry_arr(R[1])
        agree = pd.DataFrame([
            dict(item="prerequisite edges, 83 pairs rated by both (0/1/2)", n=len(common), weighted_kappa=qwk(c1, c2, 0, 2), exact_agreement=float(np.mean(np.array(c1) == np.array(c2)))),
            dict(item="prerequisite edges incl. pairs added by either rater (union)", n=len(keys), weighted_kappa=qwk(e1, e2, 0, 2), exact_agreement=float(np.mean(np.array(e1) == np.array(e2)))),
            dict(item="area emphasis (0/1/2)", n=em1.size, weighted_kappa=qwk(em1.ravel(), em2.ravel(), 0, 2), exact_agreement=float(np.mean(em1 == em2))),
            dict(item="entry level (A1..C1)", n=len(en1), weighted_kappa=qwk(en1, en2, 0, 4), exact_agreement=float(np.mean(en1 == en2))),
            dict(item="validity decoys (reversed edges): mean rating, should be ~0", n=len(dec), weighted_kappa=float("nan"), exact_agreement=float(np.mean(dec)))])
        # draft-vs-consensus summary
        em = (em1 + em2) / 2; em = np.where(em.sum(1, keepdims=True) == 0, EMPH, em)
        out.update(edges=ed, emph=em, entry=np.round((en1 + en2) / 2).astype(int), agree=agree, source=f"EXPERT CONSENSUS ({Path(files[0]).name}, {Path(files[1]).name})")
        out["edge_table"] = pd.DataFrame([dict(src=CID[a], dst=CID[b], rater1=d1.get((a, b), 0), rater2=d2.get((a, b), 0), mean=(d1.get((a, b), 0) + d2.get((a, b), 0)) / 2) for a, b in keys])
        if all(len(r["prof"]) for r in R):
            try: out["profile_check"] = pd.DataFrame(dict(profile=R[0]["prof"]["profile"], rater1=R[0]["prof"]["plausibility_1to5"], rater2=R[1]["prof"]["plausibility_1to5"]))
            except Exception: pass
        LOG.info("expert consensus built: " + "; ".join(f"{r.item}: kappa={r.weighted_kappa:.2f}" for r in agree.itertuples()))
    except Exception as e:
        LOG.info(f"!!! could not read rating files ({e}); using DRAFT"); out["source"] = f"DRAFT (rating files unreadable: {e})"
    return out

# ===== CELL: expert consensus -> graph, subdomain profile, learner-profile targets =====
CONS = build_consensus()
EDGES = CONS["edges"]; EMPH = CONS["emph"]; ENTRY = CONS["entry"]
P, nP, ANCm, DESC, DEPTH = build_graph(EDGES)
LOG.info(f"graph source: {CONS['source']} | edges={len(EDGES)} | max depth={int(DEPTH.max())}")

# ===== CELL: learner simulator (vectorised numpy), learner-model families, baselines, evaluation =====
ACT_NAMES = ["Read/Video", "Visualise", "Guided exercise", "Solo exercise", "Quiz"]
A = len(ACT_NAMES)
COST = np.array([1, 2, 2, 2, 1])
DIFF = np.array([0, 0, .30, .50, .45])
INFORMATIVE = [2, 3, 4]
SUCC = np.array([0, 0, .55, .95, .75]); FAIL = np.array([0, 0, .05, .25, .20]); ETA = np.array([0, 0, .25, .35, .35])
SHIELD = np.array([0, 0, .50, .75, 1.0])           # strength of the testing effect per activity (quiz = retrieval practice)
NOM = np.array([.18, .25, 0, 0, 0])
AGENT_GATE = 0.6                  # prerequisite mastery level assumed by the TUTOR's own model (true dynamics may differ per family)
NGP = 16                          # size of the prerequisite-graph pool (ids 0-11: training graphs [0 = expert consensus], 12-15: unseen test graphs)
TRAIN_G = list(range(12)); TEST_G = [12, 13, 14, 15]
OBS_DIM = 4 * K + K * A + 1 + NGP
OFF_T = 4 * K + K * A             # index of the time-left feature
BUD_A, BUD_B, BUD_MIN = 18.0, 4.5, 22

def budget_for(T): return float(max(BUD_MIN, round(BUD_A + BUD_B * float(np.sum(T)))))

@dataclass
class SimCfg:
    name: str = "F1-ZPD"
    lr_median: float = .40; lr_sigma: float = .55; lr_scale: float = 1.0
    forget_lo: float = .0008; forget_hi: float = .005; forget_scale: float = 1.0
    zpd_sigma: float = .28; zpd_floor: float = .10; mu_shift: float = 0.0
    gate_thr: float = .70; gate_floor: float = .02; gate_pow: float = 2.0; req_off: float = .25; req_scale: float = .55
    pref_sigma: float = .20; pref_mult: float = 1.0
    slip: float = .10; guess: float = .20
    shield_gain: float = .80; shield_decay: float = .96   # testing effect: retrieval/practice on a subdomain shields it from forgetting for a while
    guided_noise: float = .40                              # guided exercises give noisier evidence of mastery than solo exercises / quizzes
    est_prior: float = .05
    base: tuple = (.55, .80, 1.0, 1.0, .05)         # activity learning efficacy
    mu: tuple = (.15, .35, .50, .75, .50)           # mastery at which each activity is most effective
    ceil: tuple = (.50, .65, 1.0, 1.0, 1.0)         # mastery ceiling of each activity: passive study (read/visualise) plateaus; application-level mastery needs practice
NOM_CFG = SimCfg()
FAMILIES = {   # Robust Evaluation Matrix: plausible alternative learner models (Doroudi 2019); policies are trained on F1 only unless stated
    "F1-ZPD":      NOM_CFG,
    "F2-Practice": replace(NOM_CFG, name="F2-Practice", base=(.25, .35, 1.1, 1.2, .10), zpd_floor=.60),
    "F3-Forget":   replace(NOM_CFG, name="F3-Forget", forget_scale=4.0),
    "F4-Modality": replace(NOM_CFG, name="F4-Modality", pref_sigma=.60),
    "F5-SlowNoisy":replace(NOM_CFG, name="F5-SlowNoisy", lr_scale=.65, slip=.20, guess=.25),
    "F6-StrictGate":replace(NOM_CFG, name="F6-StrictGate", gate_thr=.85, gate_floor=.0),
    "F7-ShiftZPD": replace(NOM_CFG, name="F7-ShiftZPD", mu_shift=.15, zpd_sigma=.20),
}

def perturb_graph(P0, mode, frac, seed):
    """True-dynamics graph that differs from the tutor's graph (expert-graph misspecification): drop / add / rewire a fraction of edges."""
    r = np.random.default_rng(seed); Pn = P0.copy(); ed = np.argwhere(P0 > 0)
    if mode in ("drop", "rewire"):
        sel = r.choice(len(ed), int(round(frac * len(ed))), replace=False)
        for i in sel: Pn[ed[i][0], ed[i][1]] = 0
    if mode in ("add", "rewire"):
        n_add = int(round(frac * len(ed))); tries = 0
        while n_add > 0 and tries < 5000:
            tries += 1; a, b = r.integers(0, K, 2)
            if a != b and DEPTH[b] < DEPTH[a] and Pn[a, b] == 0: Pn[a, b] = r.choice([.5, 1.0]); n_add -= 1
    return Pn
def graph_stats(Pm):
    nP_ = Pm.sum(1); R_ = (Pm > 0).astype(float); dep = np.zeros(K)
    for _ in range(K): dep = np.where(nP_ > 0, 1 + (R_ * dep[None]).max(1), 0)
    return nP_, dep
_SPECS = [("drop", .15), ("add", .15), ("rewire", .20), ("rewire", .30), ("drop", .30), ("add", .30), ("rewire", .25), ("rewire", .35), ("drop", .20), ("add", .20), ("rewire", .40)]
_UNSEEN = [("rewire", .50), ("rewire", .55), ("drop", .40), ("add", .40)]
PP_list = [P.copy()] + [perturb_graph(P, m, f, 100 + i) for i, (m, f) in enumerate(_SPECS)] + [perturb_graph(P, m, f, 500 + i) for i, (m, f) in enumerate(_UNSEEN)]
PP = np.stack(PP_list).astype(np.float64); assert len(PP) == NGP
PN = PP.sum(2); PD = np.stack([graph_stats(p_)[1] for p_ in PP])       # per-graph: strengths [G,K,K], total prerequisite strength [G,K], depth [G,K]
GRAPH_SET = [0]                    # graph ids sampled by training environments (set by the training stage)

def sample_learners(rng, n, cfg):
    bg = rng.uniform(0, .35, n)
    m0 = np.clip(bg[:, None] * (.75 ** DEPTH)[None] + rng.beta(1.2, 9, (n, K)), 0, .9)
    pref = np.exp(rng.normal(0, cfg.pref_sigma, (n, A))); pref[:, 4] = 1
    return dict(m0=m0, lr=np.exp(rng.normal(np.log(cfg.lr_median), cfg.lr_sigma, n)),
                forget=rng.uniform(cfg.forget_lo, cfg.forget_hi, n), pref=pref)


def effective_targets(T, gid=None):
    """Instrumental targets used by planning heuristics: prerequisites of needed subdomains must reach ~55% of the dependent's target (graph of each episode)."""
    T = np.atleast_2d(T); Te = T.copy(); gid = np.zeros(len(T), int) if gid is None else np.asarray(gid)
    for g in np.unique(gid):
        rows = np.where(gid == g)[0]; Pg, dg, Tg = PP[g], PD[g], Te[rows]
        for k in np.argsort(-dg, kind="stable"):                  # children before parents
            ch = Pg[:, k] > 0
            chmax = Tg[:, ch].max(1) if ch.any() else np.zeros(len(rows))
            want = .55 * chmax
            Tg[:, k] = np.where(want >= .12, np.maximum(Tg[:, k], want), Tg[:, k])
        Te[rows] = Tg
    return Te

class TutorEnv:
    """N parallel (learner, profile) episodes. Action = (subdomain k, activity a). Reward = gain in profile attainment (true mastery)."""
    def __init__(self, n, cfg, role_fn=None, T=None, bank=None, seed=0, autoreset=True, gid=None):
        self.fixed_gid = None if gid is None else (np.full(n, int(gid)) if np.isscalar(gid) else np.asarray(gid))
        self.graphs = list(GRAPH_SET); self.gid = np.zeros(n, int); self.dep = np.zeros((n, K))
        self.n, self.cfg, self.rng, self.autoreset = n, cfg, np.random.default_rng(seed), autoreset
        self.role_fn, self.fixed_T, self.bank = role_fn, T, bank
        self.ar = np.arange(n); self.role_id = np.full(n, -1)
        self.m = np.zeros((n, K)); self.est = np.zeros((n, K)); self.counts = np.zeros((n, K, A))
        self.lr = np.zeros(n); self.forget = np.zeros(n); self.pref = np.ones((n, A))
        self.T = np.zeros((n, K), np.float32); self.need = np.zeros((n, K)); self.nneed = np.ones(n)
        self.shield = np.zeros((n, K)); self.closure = np.zeros((n, K), bool); self.Teff = np.zeros((n, K), np.float32)
        self.bud = np.full(n, 70.0); self.tleft = np.zeros(n); self.steps = np.zeros(n); self.done = np.zeros(n, bool)
        self._init(self.ar)

    def _init(self, idx):
        cfg = self.cfg; n = len(idx)
        L = {k: v[idx] for k, v in self.bank.items()} if self.bank is not None else sample_learners(self.rng, n, cfg)
        self.m[idx] = L["m0"]; self.lr[idx] = L["lr"] * cfg.lr_scale; self.forget[idx] = L["forget"] * cfg.forget_scale
        self.pref[idx] = np.exp(np.log(L["pref"]) * cfg.pref_mult)
        T = self.fixed_T[idx] if self.fixed_T is not None else self.role_fn(self.rng, n)
        self.T[idx] = T; self.need[idx] = (T > 0); self.nneed[idx] = np.maximum((T > 0).sum(1), 1)
        self.gid[idx] = self.fixed_gid[idx] if self.fixed_gid is not None else self.rng.choice(self.graphs, n); self.dep[idx] = PD[self.gid[idx]]
        self.Teff[idx] = effective_targets(T, self.gid[idx]); self.closure[idx] = self.Teff[idx] > 0
        self.est[idx] = cfg.est_prior; self.counts[idx] = 0; self.shield[idx] = 0
        self.bud[idx] = np.array([budget_for(t) for t in T]); self.tleft[idx] = self.bud[idx]; self.steps[idx] = 0; self.done[idx] = False

    def phi(self):
        return (np.minimum(self.m / np.maximum(self.T, 1e-6), 1.0) * self.need).sum(1) / self.nneed

    def obs(self):
        gap = np.maximum(self.T - self.est, 0) * self.need
        x = np.minimum(self.est / AGENT_GATE, 1.0)
        nPe = PN[self.gid]; ready = np.where(nPe > 0, np.einsum("nkj,nj->nk", PP[self.gid], x) / np.maximum(nPe, 1e-9), 1.0)
        cnt = np.minimum(self.counts / 4.0, 1.0).reshape(self.n, -1)
        return np.concatenate([self.est, self.T, gap, ready, cnt, (self.tleft / self.bud)[:, None], np.eye(NGP)[self.gid]], 1).astype(np.float32)

    def step(self, k, a):
        cfg, ar, n = self.cfg, self.ar, self.n
        live = ~self.done; liv = live.astype(float); phi0 = self.phi()
        cost = COST[a]; mk = self.m[ar, k]
        req = cfg.gate_thr * np.minimum(1.0, (mk + cfg.req_off) / cfg.req_scale)          # prerequisite level required grows with the depth already reached in k
        pm = np.minimum(self.m / req[:, None], 1.0)
        Pk = PP[self.gid, k]; nPk = PN[self.gid, k]
        ready = np.where(nPk > 0, (Pk * pm).sum(1) / np.maximum(nPk, 1e-9), 1.0)
        g = cfg.gate_floor + (1 - cfg.gate_floor) * ready ** cfg.gate_pow
        mu = np.array(cfg.mu); base = np.array(cfg.base)
        zpd = cfg.zpd_floor + (1 - cfg.zpd_floor) * np.exp(-((mk - (mu[a] + cfg.mu_shift)) / cfg.zpd_sigma) ** 2)
        ceil = np.array(cfg.ceil)
        gain = self.lr * base[a] * self.pref[ar, a] * g * zpd * np.maximum(ceil[a] - mk, 0) * liv
        self.m[ar, k] = np.minimum(mk + gain, 1.0)
        self.shield[ar, k] = np.maximum(self.shield[ar, k], SHIELD[a] * liv)
        rate = (self.forget * cost * liv)[:, None] * (1 - cfg.shield_gain * self.shield)
        self.m *= (1 - rate); self.shield *= cfg.shield_decay
        p = cfg.guess + (1 - cfg.slip - cfg.guess) / (1 + np.exp(-(self.m[ar, k] - DIFF[a]) / .12))
        p = np.where(a == 2, (1 - cfg.guided_noise) * p + cfg.guided_noise * .5, p)
        y = self.rng.random(n) < p
        e = self.est[ar, k]; inf = np.isin(a, INFORMATIVE) & live
        e = np.where(inf, e + ETA[a] * (np.where(y, SUCC[a], FAIL[a]) - e), e)
        e = np.where((a < 2) & live, e + NOM[a] * (1 - e), e)
        self.est[ar, k] = e; self.counts[ar, k, a] += liv
        self.tleft -= cost * liv; self.steps += liv
        r = self.phi() - phi0
        newdone = live & (self.tleft <= 0)
        info = {"final_phi": self.phi()}
        if self.autoreset:
            d = newdone.copy(); idx = np.where(newdone)[0]
            if len(idx): self._init(idx)
            return self.obs(), r, d, info
        self.done |= newdone
        return self.obs(), r, newdone, info

# ---------------- profile samplers (training distributions) ----------------
def random_levels(rng, p_none=.12):
    return tuple(None if rng.random() < p_none else int(rng.integers(0, 6)) for _ in range(3))
def random_spec(rng):
    d = int(rng.integers(1, 9)); return tuple(np.where(DOM == d)[0].tolist())
class ProfileSampler:
    """mode 'P' : the training profiles only (+ target jitter);  mode 'R': random level triples (held-out triples excluded)."""
    def __init__(self, mode="P", names=None, jitter=True, exclude=()):
        self.mode, self.jitter, self.names = mode, jitter, names or TRAIN_P
        self.base = {p: targets(PROFILE_LEVELS[p], SPEC.get(p, ())) for p in PROFILE_LEVELS}
        self.excl = {PROFILE_LEVELS[p] for p in exclude}
    def __call__(self, rng, n):
        out = np.zeros((n, K), np.float32)
        for i in range(n):
            if self.mode == "P": T = self.base[self.names[rng.integers(len(self.names))]].copy()
            else:
                while True:
                    lv = random_levels(rng)
                    if lv not in self.excl: break
                T = targets(lv, random_spec(rng) if any(l is not None and l >= 4 for l in lv) else ())
            if self.jitter:
                T = T * (rng.random(K) > .10) + 0.0; T = np.where(T > 0, np.clip(T + rng.normal(0, .04, K), .12, .98), 0).astype(np.float32)
            if (T > 0).sum() == 0: T = self.base["P1"].copy()
            out[i] = T
        return out

# ---------------- baseline tutors ----------------
_rng_rand = np.random.default_rng(0)
ACT_SEQ = np.array([0, 1, 2, 3])
TOPO = np.argsort(DEPTH, kind="stable")                            # canonical topological order
def pol_random(env, obs): return _rng_rand.integers(0, K, env.n), _rng_rand.integers(0, A, env.n)
def pol_fixed(env, obs):             # one-size-fits-all linear syllabus: all subdomains in CFQT order, read->visualise->guided->solo
    s = env.steps.astype(int); return (s // 4) % K, ACT_SEQ[s % 4]
def pol_planner(env, obs):           # static prerequisite-aware planner: profile's needed closure in topological order, fixed 4-activity block per subdomain
    out_k = np.zeros(env.n, int)
    s = env.steps.astype(int); blk = s // 4
    for i in range(env.n):
        need_c = np.where(env.Teff[i] > 0)[0]; need_c = need_c[np.argsort(env.dep[i][need_c], kind="stable")]
        out_k[i] = need_c[blk[i] % len(need_c)] if len(need_c) else 0
    return out_k, ACT_SEQ[s % 4]
def _greedy(env, use_truth, margin=0.0, qmin=1, maxrep=8, solo_thr=.62):
    est = env.m if use_truth else env.est; ar = env.ar
    tgt = np.minimum(env.Teff, .75) if not use_truth else env.Teff     # belief scale saturates (~.55-.8) -> cap the believed target
    gap = np.maximum(tgt + margin * (tgt > 0) - est, 0)
    if not use_truth:
        gap = np.where(env.counts.sum(2) >= maxrep, 0, gap)             # stop dwelling on a subdomain after maxrep activities                                              # belief is only trusted after >= qmin informative responses on that subdomain
        untested = (env.counts[:, :, 2:].sum(2) < qmin) & (env.Teff > 0)
        gap = np.where(untested, np.maximum(gap, .05), gap)
    score = np.where(gap > .03, 10.0 - env.dep + gap, -1.0)      # unfinished subdomain with the shallowest prerequisite depth first, larger gap breaks ties
    k = np.where(score.max(1) > -1, score.argmax(1), gap.argmax(1))
    e = est[ar, k]
    a = np.where(e < .2, 0, np.where(e < .4, 1, np.where(e < solo_thr, 2, 3)))
    cnt = env.counts[ar, k]
    a = np.where((cnt[:, 2:].sum(1) == 0) & (cnt.sum(1) >= 2) & (not use_truth), 4, a)
    return k, a
GREEDY_MARGIN = [0.0, .15, .3]
def make_greedy(margin, qmin=1, maxrep=8, solo_thr=.62): return lambda env, obs: _greedy(env, False, margin, qmin, maxrep, solo_thr)
def pol_read_guided(env, obs):          # simple strong heuristic: same subdomain selection as Greedy, but only read (if barely known) then guided exercises
    k, a = _greedy(env, False, 0.0, 1, 4); e = env.est[env.ar, k]; return k, np.where(e < .15, 0, 2)
def pol_greedy(env, obs): return _greedy(env, False, 0.0, 1, 6)
def pol_oracle(env, obs): return _greedy(env, True)
BASELINES = {"Random": pol_random, "Fixed-linear": pol_fixed, "Prereq-planner": pol_planner, "Greedy": pol_greedy, "True-state heuristic (ref.)": pol_oracle}

# ---------------- evaluation harness (identical learner bank for every method => paired comparison) ----------------
NGRID = 50
def run_eval(policy_fn, profiles, n, cfg, bank_seed=1234, trace=False, gid=0):
    names = list(profiles); R = len(names); N = R * n
    Tm = np.repeat(np.stack([profiles[x] for x in names]), n, 0).astype(np.float32)
    bank = sample_learners(np.random.default_rng(bank_seed), N, cfg)
    env = TutorEnv(N, cfg, T=Tm, bank=bank, seed=bank_seed + 1, autoreset=False, gid=gid)
    env.role_id = np.repeat(np.arange(R), n); ar = env.ar; bud = env.bud.copy()
    hist, cum = [env.phi()], [np.zeros(N)]
    focus = np.zeros(N); act_cnt = np.zeros((N, A))
    tr = {k: [] for k in ["k", "a", "live", "tb", "mk"]} if trace else None
    obs = env.obs()
    for _ in range(int(bud.max()) + 2):
        if env.done.all(): break
        k, a = policy_fn(env, obs); k = np.asarray(k).astype(int); a = np.asarray(a).astype(int)
        live = ~env.done
        focus += env.closure[ar, k] * live; act_cnt[ar, a] += live
        if trace:
            tr["k"].append(k.astype(np.int8)); tr["a"].append(a.astype(np.int8)); tr["live"].append(live)
            tr["tb"].append((bud - env.tleft).astype(np.int16)); tr["mk"].append(env.m[ar, k].astype(np.float32))
        obs, _, _, _ = env.step(k, a)
        hist.append(env.phi()); cum.append(bud - env.tleft)
    H, C = np.array(hist), np.array(cum)
    grid = np.linspace(0, 1, NGRID + 1)
    curve = np.zeros((N, NGRID + 1))
    for j, g in enumerate(grid): curve[:, j] = H[(C <= g * bud[None]).sum(0) - 1, ar]
    final = H[-1]; reach = curve >= .8
    steps = np.maximum(act_cnt.sum(1), 1)
    df = pd.DataFrame(dict(profile=np.repeat(names, n), learner=np.tile(np.arange(n), R), final=final, auc=curve.mean(1),
                           ttc=np.where(reach.any(1), grid[reach.argmax(1)], 1.0), success=(final >= .8).astype(float),
                           met=((env.m >= .9 * Tm) & (Tm > 0)).sum(1) / env.nneed, focus=focus / steps,
                           budget=bud, steps=act_cnt.sum(1)))
    for j, nm in enumerate(ACT_NAMES): df[f"act{j}"] = act_cnt[:, j] / steps
    out = dict(df=df, curve=curve.astype(np.float32))
    if trace: out["trace"] = {k: np.array(v) for k, v in tr.items()}
    return out
METRICS = ["final", "auc", "ttc", "success", "met", "focus"]

# ===== CELL: RL policies + PPO (PyTorch) =====
if TORCH:
    class GraphEnc(nn.Module):
        """Two rounds of message passing over the (expert) prerequisite graph: each subdomain aggregates from its prerequisites and from its dependents."""
        def __init__(self, din, ch=48, rounds=2):
            super().__init__()
            Pm = torch.as_tensor(PP, dtype=torch.float32)                                   # [G,K,K] graph pool (the tutor is told which graph the episode uses)
            self.register_buffer("Apre", Pm / Pm.sum(2, keepdim=True).clamp(min=1e-6))
            Pt = Pm.transpose(1, 2).contiguous(); self.register_buffer("Adep", Pt / Pt.sum(2, keepdim=True).clamp(min=1e-6))
            self.inp = nn.Linear(din, ch); self.rounds = rounds
            self.ws = nn.ModuleList([nn.Linear(ch, ch) for _ in range(rounds)]); self.wp = nn.ModuleList([nn.Linear(ch, ch, bias=False) for _ in range(rounds)]); self.wd = nn.ModuleList([nn.Linear(ch, ch, bias=False) for _ in range(rounds)])
        def forward(self, z, gi):                               # z [N,K,din], gi [N] graph ids
            h = torch.tanh(self.inp(z))
            for r in range(self.rounds): h = torch.tanh(self.ws[r](h) + self.wp[r](torch.bmm(self.Apre[gi], h)) + self.wd[r](torch.bmm(self.Adep[gi], h)))
            return h                                            # [N,K,ch]

    class TutorPolicy(nn.Module):
        """kind = 'hier'       : topic ~ pi(k|s), activity ~ pi(a|s,k)   (autoregressive two-level policy; shared per-concept scorer)
                   'flat_joint': one softmax over K*A joint actions, same per-concept features (isolates the factorisation)
                   'flat_mlp'  : plain MLP -> K*A logits (standard PPO baseline)"""
        def __init__(self, kind, obs_mask=None, hid=256, ch=64, emb=8, mh=96, gch=48):
            super().__init__()
            self.kind = kind; self.gnn = kind == "hier_gnn"; kind = "hier" if self.gnn else kind; self.kind = kind
            self.register_buffer("obs_mask", torch.as_tensor(obs_mask if obs_mask is not None else np.ones(OBS_DIM, np.float32), dtype=torch.float32))
            self.trunk = nn.Sequential(nn.Linear(OBS_DIM, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh())
            self.vhead = nn.Linear(hid, 1)
            if kind == "flat_mlp":
                self.head = nn.Linear(hid, K * A)
            else:
                self.emb = nn.Embedding(K, emb); self.gproj = nn.Linear(hid, ch)
                din = ch + 4 + A + emb + (gch if self.gnn else 0)
                if self.gnn: self.genc = GraphEnc(4 + A + emb, gch)
                mk = lambda out: nn.Sequential(nn.Linear(din, mh), nn.Tanh(), nn.Linear(mh, out))
                if kind == "hier": self.topic, self.actor = mk(1), mk(A)
                else: self.joint = mk(A)
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, np.sqrt(2))
                    if m.bias is not None: nn.init.zeros_(m.bias)
            for m in [self.vhead] + ([self.head] if kind == "flat_mlp" else []): nn.init.orthogonal_(m.weight, 0.01 if m is not self.vhead else 1.0)
            last = {"hier": [self.topic[-1], self.actor[-1]] if kind == "hier" else [], "flat_joint": [self.joint[-1]] if kind == "flat_joint" else []}
            for m in last.get(kind, []): nn.init.orthogonal_(m.weight, 0.01)

        def _parts(self, x):
            gi = x[:, -NGP:].argmax(1); x = x * self.obs_mask; N = x.shape[0]
            h = self.trunk(x); v = self.vhead(h).squeeze(-1)
            if self.kind == "flat_mlp": return self.head(h), None, v
            est, T, gap, rd = [x[:, i * K:(i + 1) * K] for i in range(4)]
            cnt = x[:, 4 * K:4 * K + K * A].reshape(N, K, A)
            local = torch.cat([est[..., None], T[..., None], gap[..., None], rd[..., None], cnt], -1)       # [N,K,4+A]
            g = torch.tanh(self.gproj(h))[:, None, :].expand(N, K, -1)
            ev = self.emb.weight[None].expand(N, K, -1)
            parts = [g, local, ev] + ([self.genc(torch.cat([local, ev], -1), gi)] if self.gnn else [])
            feat = torch.cat(parts, -1)                                                                      # [N,K,ch+4+A+emb(+gch)]
            if self.kind == "flat_joint": return self.joint(feat).reshape(N, K * A), None, v
            return self.topic(feat).squeeze(-1), feat, v

        @torch.no_grad()
        def act(self, x, greedy=False):
            lg, feat, v = self._parts(x); N = x.shape[0]
            if self.kind == "hier":
                dt = Categorical(logits=lg); k = lg.argmax(-1) if greedy else dt.sample()
                al = self.actor(feat[torch.arange(N, device=x.device), k]); da = Categorical(logits=al)
                a = al.argmax(-1) if greedy else da.sample(); lp = dt.log_prob(k) + da.log_prob(a)
            else:
                d = Categorical(logits=lg); j = lg.argmax(-1) if greedy else d.sample(); lp = d.log_prob(j); k, a = j // A, j % A
            return k, a, lp, v

        @torch.no_grad()
        def value(self, x): return self._parts(x)[2]

        def evaluate(self, x, k, a):
            lg, feat, v = self._parts(x); N = x.shape[0]
            if self.kind == "hier":
                dt = Categorical(logits=lg); al = self.actor(feat[torch.arange(N, device=x.device), k]); da = Categorical(logits=al)
                return dt.log_prob(k) + da.log_prob(a), dt.entropy() + da.entropy(), v
            d = Categorical(logits=lg); return d.log_prob(k * A + a), d.entropy(), v

    VARIANTS = {   # name -> (slug, kind, uses_graph_features, uses_role_features)
        "H-PPO (ours)":     ("hppo",         "hier",       True,  True),
        "H-PPO (no graph)": ("hppo_nograph", "hier",       False, True),
        "H-PPO (no profile)": ("hppo_noprof", "hier",      True,  False),
        "H-PPO+GNN (ours)": ("hppognn",      "hier_gnn",   True,  True),
        "Flat-joint PPO":   ("flatjoint",    "flat_joint", True,  True),
        "Flat-MLP PPO":     ("flatmlp",      "flat_mlp",   True,  True),
    }
else:
    VARIANTS = {}

def build_obs_mask(graph, role, gid=False):
    m = np.ones(OBS_DIM, np.float32)
    if not gid: m[OBS_DIM - NGP:] = 0           # only the graph-encoder policy is given the graph identity (others see the graph only through the readiness features)
    if not graph: m[3 * K:4 * K] = 0           # remove explicit prerequisite-readiness features
    if not role:  m[K:3 * K] = 0               # remove role target + gap (policy cannot see which role it serves)
    return m

if TORCH:
    def make_policy(kind, graph=True, role=True):
        return TutorPolicy(kind, build_obs_mask(graph, role, gid=(kind == "hier_gnn"))).to(DEVICE)

    def rl_policy_fn(model, greedy=True):
        def fn(env, obs):
            with torch.no_grad():
                k, a, _, _ = model.act(torch.as_tensor(obs, device=DEVICE), greedy=greedy)
            return k.cpu().numpy(), a.cpu().numpy()
        return fn

    def train_ppo(kind, seed, sampler, cfg, updates, run_dir, graph=True, role=True, n_envs=128, n_steps=64,
                  init_state=None, cfgs=None, lr=3e-4, ent0=.02, ent1=.002, anneal=True, eval_fn=None, eval_every=10, ckpt_every=20,
                  gamma=.98, lam=.95, clip=.2, epochs=4, n_mb=4, rew_scale=5.0):
        run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
        model = make_policy(kind, graph, role)
        if (run_dir / "final.pt").exists():
            model.load_state_dict(torch.load(run_dir / "final.pt", map_location=DEVICE, weights_only=False))
            return model, pd.read_csv(run_dir / "log.csv")
        set_seed(seed)
        if init_state is not None: model.load_state_dict(init_state)
        opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
        rows, start, episodes = [], 0, 0
        if (run_dir / "ckpt.pt").exists():
            ck = torch.load(run_dir / "ckpt.pt", map_location=DEVICE, weights_only=False)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); rows, start, episodes = ck["rows"], ck["update"], ck["episodes"]
            LOG.info(f"  resumed {run_dir.name} from update {start}")
        env = TutorEnv(n_envs, cfg, role_fn=sampler, seed=seed * 1000 + 17 + start)
        o = torch.as_tensor(env.obs(), device=DEVICE)
        S, N = n_steps, n_envs
        ob = torch.zeros(S, N, OBS_DIM, device=DEVICE); kb = torch.zeros(S, N, dtype=torch.long, device=DEVICE); ab = torch.zeros_like(kb)
        lpb, vb, rb, db = [torch.zeros(S, N, device=DEVICE) for _ in range(4)]
        t0 = time.time(); rng_dr = np.random.default_rng(seed * 7 + start)
        if eval_fn is not None and start == 0:
            rows.append(dict(update=0, steps=0, episodes=0, **eval_fn(model)))
        for u in range(start, updates):
            frac = 1 - u / updates
            lr_now = lr * (.1 + .9 * frac) if anneal else lr; ent_c = (ent1 + (ent0 - ent1) * frac) if anneal else ent1
            for g_ in opt.param_groups: g_["lr"] = lr_now
            finals = []
            if cfgs is not None:                                   # domain randomisation over learner-model families
                env.cfg = cfgs[int(rng_dr.integers(len(cfgs)))]; env._init(env.ar); o = torch.as_tensor(env.obs(), device=DEVICE)
            for t in range(S):
                k, a, lp, v = model.act(o)
                o2, r, d, info = env.step(k.cpu().numpy(), a.cpu().numpy())
                ob[t], kb[t], ab[t], lpb[t], vb[t] = o, k, a, lp, v
                rb[t] = torch.as_tensor(r * rew_scale, dtype=torch.float32, device=DEVICE); db[t] = torch.as_tensor(d, dtype=torch.float32, device=DEVICE)
                if d.any(): finals.extend(info["final_phi"][d].tolist())
                o = torch.as_tensor(o2, device=DEVICE)
            episodes += len(finals)
            with torch.no_grad():
                vlast = model.value(o); adv = torch.zeros_like(rb); last = torch.zeros(N, device=DEVICE)
                for t in reversed(range(S)):
                    nxt = vlast if t == S - 1 else vb[t + 1]; nt = 1 - db[t]
                    last = rb[t] + gamma * nxt * nt - vb[t] + gamma * lam * nt * last
                    adv[t] = last
                ret = adv + vb
            of, kf, af, lpf, advf, retf = ob.reshape(-1, OBS_DIM), kb.reshape(-1), ab.reshape(-1), lpb.reshape(-1), adv.reshape(-1), ret.reshape(-1)
            B = S * N; mb = B // n_mb; stat = dict(pg=0., vl=0., ent=0., kl=0., cf=0.); ns = 0
            for ep in range(epochs):
                perm = torch.randperm(B, device=DEVICE)
                for i in range(0, B, mb):
                    ix = perm[i:i + mb]
                    lp, ent, v = model.evaluate(of[ix], kf[ix], af[ix])
                    ratio = (lp - lpf[ix]).exp(); ad = advf[ix]; ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                    pg = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean()
                    vl = .5 * ((v - retf[ix]) ** 2).mean(); loss = pg + .5 * vl - ent_c * ent.mean()
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), .5); opt.step()
                    with torch.no_grad():
                        stat["pg"] += pg.item(); stat["vl"] += vl.item(); stat["ent"] += ent.mean().item()
                        stat["kl"] += (lpf[ix] - lp).mean().item(); stat["cf"] += ((ratio - 1).abs() > clip).float().mean().item(); ns += 1
            row = dict(update=u + 1, steps=(u + 1) * S * N, episodes=episodes, train_attain=float(np.mean(finals)) if finals else np.nan,
                       lr=lr_now, ent_coef=ent_c, sec=time.time() - t0, **{k_: v_ / ns for k_, v_ in stat.items()})
            if eval_fn is not None and ((u + 1) % eval_every == 0 or u + 1 == updates): row.update(eval_fn(model))
            rows.append(row)
            if (u + 1) % ckpt_every == 0 and u + 1 < updates:
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), rows=rows, update=u + 1, episodes=episodes), run_dir / "ckpt.pt")
            if (u + 1) % 10 == 0 or u + 1 == updates:
                LOG.info(f"  {run_dir.name} u={u+1}/{updates} train_attain={row['train_attain']:.3f} "
                         + " ".join(f"{k_}={v_:.3f}" for k_, v_ in row.items() if k_.startswith(("val", "ev"))) + f" ent={row['ent']:.2f} kl={row['kl']:.4f}")
        log = pd.DataFrame(rows); log.to_csv(run_dir / "log.csv", index=False)
        torch.save(model.state_dict(), run_dir / "final.pt")
        if (run_dir / "ckpt.pt").exists(): (run_dir / "ckpt.pt").unlink()
        return model, log

# ===== CELL: PDDDQN-style baseline (prioritised dueling double DQN over the flat K*A action space) and KNN baseline =====
if TORCH:
    class DuelingQ(nn.Module):
        def __init__(self, hid=256):
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(OBS_DIM, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())
            self.v = nn.Sequential(nn.Linear(hid, 128), nn.ReLU(), nn.Linear(128, 1))
            self.adv = nn.Sequential(nn.Linear(hid, 128), nn.ReLU(), nn.Linear(128, K * A))
        def forward(self, x):
            x = torch.cat([x[:, :OBS_DIM - NGP], torch.zeros_like(x[:, OBS_DIM - NGP:])], 1)        # flat network: no graph identity
            h = self.trunk(x); a = self.adv(h); return self.v(h) + a - a.mean(1, keepdim=True)

    class GraphQ(nn.Module):
        """Graph-aware dueling Q-network (GITS/graph-RL style): per-subdomain features -> message passing over the prerequisite graph -> Q(k,a); shared across subdomains."""
        def __init__(self, hid=256, gch=64, emb=8, mh=128):
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(OBS_DIM, hid), nn.ReLU(), nn.Linear(hid, 64), nn.ReLU())
            self.emb = nn.Embedding(K, emb); self.genc = GraphEnc(4 + A + emb + 64, gch)
            self.adv = nn.Sequential(nn.Linear(gch + 4 + A + emb + 64, mh), nn.ReLU(), nn.Linear(mh, A))
            self.v = nn.Sequential(nn.Linear(gch + 64, 64), nn.ReLU(), nn.Linear(64, 1))
        def forward(self, x):
            N = x.shape[0]; gi = x[:, -NGP:].argmax(1); g = self.trunk(x)
            est, T, gap, rd = [x[:, i * K:(i + 1) * K] for i in range(4)]; cnt = x[:, 4 * K:4 * K + K * A].reshape(N, K, A)
            local = torch.cat([est[..., None], T[..., None], gap[..., None], rd[..., None], cnt, self.emb.weight[None].expand(N, K, -1), g[:, None, :].expand(N, K, -1)], -1)
            h = self.genc(local, gi); a = self.adv(torch.cat([h, local], -1)); v = self.v(torch.cat([h.mean(1), g], -1))
            return (v[:, None, :] + a - a.mean((1, 2), keepdim=True)).reshape(N, K * A)

    def train_pdddqn(seed, sampler, cfg, iters, run_dir, net_cls=None, n_envs=64, batch=256, gamma=.98, lr=3e-4, buf_cap=200_000, tgt_every=500,
                     alpha=.6, beta0=.4, eps0=.6, eps1=.05, rew_scale=5.0, warm=2000, eval_fn=None, eval_every=2000):
        """Prioritised experience replay + dueling heads + double-Q targets (PDDDQN family, cf. GITS/PAI). Flat actions, no hierarchy."""
        run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
        net_cls = net_cls or DuelingQ; net = net_cls().to(DEVICE)
        if (run_dir / "final.pt").exists():
            net.load_state_dict(torch.load(run_dir / "final.pt", map_location=DEVICE, weights_only=False)); return net, pd.read_csv(run_dir / "log.csv")
        set_seed(seed); tgt = net_cls().to(DEVICE); tgt.load_state_dict(net.state_dict())
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        env = TutorEnv(n_envs, cfg, role_fn=sampler, seed=seed * 1000 + 5)
        S = torch.zeros(buf_cap, OBS_DIM, device=DEVICE); S2 = torch.zeros_like(S); AC = torch.zeros(buf_cap, dtype=torch.long, device=DEVICE)
        R = torch.zeros(buf_cap, device=DEVICE); D = torch.zeros(buf_cap, device=DEVICE); PR = torch.zeros(buf_cap, device=DEVICE)
        ptr, size, maxp = 0, 0, 1.0
        o = torch.as_tensor(env.obs(), device=DEVICE); rows = []; finals = []; t0 = time.time(); rng = np.random.default_rng(seed)
        for it in range(iters):
            frac = it / max(iters - 1, 1); eps = max(eps1, eps0 + (eps1 - eps0) * min(frac / .6, 1.0))
            with torch.no_grad(): q = net(o); greedy = q.argmax(1)
            rnd = torch.as_tensor(rng.integers(0, K * A, n_envs), device=DEVICE)
            a = torch.where(torch.as_tensor(rng.random(n_envs) < eps, device=DEVICE), rnd, greedy)
            o2, r, d, info = env.step((a // A).cpu().numpy(), (a % A).cpu().numpy())
            o2t = torch.as_tensor(o2, device=DEVICE); n = n_envs; ix = (torch.arange(n, device=DEVICE) + ptr) % buf_cap
            S[ix], S2[ix], AC[ix] = o, o2t, a; R[ix] = torch.as_tensor(r * rew_scale, dtype=torch.float32, device=DEVICE)
            D[ix] = torch.as_tensor(d, dtype=torch.float32, device=DEVICE); PR[ix] = maxp
            ptr = (ptr + n) % buf_cap; size = min(size + n, buf_cap)
            if d.any(): finals.extend(info["final_phi"][d].tolist())
            o = o2t   # after autoreset env returns the new episode's first obs; transition's S2 for done steps is irrelevant (masked by D)
            if size >= warm:
                p = PR[:size] ** alpha; probs = p / p.sum(); idx = torch.multinomial(probs, batch, replacement=True)
                w = (size * probs[idx]) ** (-(beta0 + (1 - beta0) * frac)); w = w / w.max()
                with torch.no_grad():
                    a2 = net(S2[idx]).argmax(1, keepdim=True); qn = tgt(S2[idx]).gather(1, a2).squeeze(1)
                    y = R[idx] + gamma * (1 - D[idx]) * qn
                qs = net(S[idx]).gather(1, AC[idx][:, None]).squeeze(1); td = y - qs
                loss = (w * nn.functional.smooth_l1_loss(qs, y, reduction="none")).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 10.0); opt.step()
                PR[idx] = td.abs().detach() + 1e-3; maxp = max(maxp, float(PR[idx].max()))
                if it % tgt_every == 0: tgt.load_state_dict(net.state_dict())
            if (it + 1) % eval_every == 0 or it + 1 == iters:
                row = dict(update=it + 1, steps=(it + 1) * n_envs, train_attain=float(np.mean(finals[-200:])) if finals else np.nan, eps=eps, sec=time.time() - t0)
                if eval_fn is not None: row.update(eval_fn(net))
                rows.append(row); LOG.info(f"  {run_dir.name} it={it+1}/{iters} train_attain={row['train_attain']:.3f} " + " ".join(f"{k_}={v_:.3f}" for k_, v_ in row.items() if k_.startswith("val")))
        log = pd.DataFrame(rows); log.to_csv(run_dir / "log.csv", index=False); torch.save(net.state_dict(), run_dir / "final.pt")
        return net, log

    def dqn_policy_fn(net):
        def fn(env, obs):
            with torch.no_grad(): j = net(torch.as_tensor(obs, device=DEVICE)).argmax(1).cpu().numpy()
            return j // A, j % A
        return fn

# ---------------- KNN baseline (logged-data nearest-neighbour recommender, cf. GITS baselines) ----------------
def _knn_feat(obs):                         # [est(K), T(K), time_left]
    return np.concatenate([obs[:, :K], obs[:, K:2 * K], obs[:, OFF_T:OFF_T + 1]], 1).astype(np.float32)

def build_knn_data(sampler, cfg, n_envs, n_steps, seed=0, eps=.25, gamma=.98):
    """Logs trajectories of a noisy tuned-Greedy teacher (eps-random) on TRAINING profiles; stores discounted return-to-go of attainment gain."""
    env = TutorEnv(n_envs, cfg, role_fn=sampler, seed=seed + 99); rng = np.random.default_rng(seed + 3)
    gk = make_greedy(0.0, 1, 6); F, Aq, Rw, Dn = [], [], [], []
    obs = env.obs()
    for t in range(n_steps):
        k, a = gk(env, obs); rnd = rng.random(n_envs) < eps
        k = np.where(rnd, rng.integers(0, K, n_envs), k); a = np.where(rnd, rng.integers(0, A, n_envs), a)
        F.append(_knn_feat(obs)); Aq.append(k * A + a)
        obs, r, d, _ = env.step(k, a); Rw.append(r); Dn.append(d)
    F = np.stack(F); Aq = np.stack(Aq); Rw = np.stack(Rw); Dn = np.stack(Dn)
    G = np.zeros_like(Rw); run = np.zeros(n_envs)
    for t in reversed(range(n_steps)):
        run = Rw[t] + gamma * run * (1 - Dn[t]); G[t] = run
    return F.reshape(-1, F.shape[-1]), Aq.reshape(-1), G.reshape(-1)

def make_knn_policy(data, kk=10):
    F, Aq, G = data
    if TORCH:
        Ft = torch.as_tensor(F, device=DEVICE); Ft2 = (Ft ** 2).sum(1); Gt = torch.as_tensor(G, device=DEVICE); At = torch.as_tensor(Aq, device=DEVICE)
        def fn(env, obs):
            q = torch.as_tensor(_knn_feat(obs), device=DEVICE); out = np.zeros(len(q), int)
            for i in range(0, len(q), 1024):
                qq = q[i:i + 1024]; d = (qq ** 2).sum(1, keepdim=True) - 2 * qq @ Ft.T + Ft2[None]
                nn_ix = d.topk(kk, largest=False).indices; best = Gt[nn_ix].argmax(1)
                out[i:i + 1024] = At[nn_ix.gather(1, best[:, None]).squeeze(1)].cpu().numpy()
            return out // A, out % A
    else:
        F2 = (F ** 2).sum(1)
        def fn(env, obs):
            q = _knn_feat(obs); out = np.zeros(len(q), int)
            for i in range(0, len(q), 256):
                qq = q[i:i + 256]; d = (qq ** 2).sum(1, keepdims=True) - 2 * qq @ F.T + F2[None]
                nn_ix = np.argpartition(d, kk, axis=1)[:, :kk]; best = G[nn_ix].argmax(1); out[i:i + 256] = Aq[nn_ix[np.arange(len(qq)), best]]
            return out // A, out % A
    return fn

# ===== CELL: evaluation caching, profiles, graph sets, method registry (v6: multi-graph world) =====
PROF_ALL = {p: targets(PROFILE_LEVELS[p], SPEC.get(p, ())) for p in PROFILE_LEVELS}
PROF_TRAIN = {p: PROF_ALL[p] for p in TRAIN_P}; PROF_HELD = {p: PROF_ALL[p] for p in HELD_P}
SEEDS = PC["seeds"]; NE = PC["n_eval"]
GRAPH_SETS = {"train graphs": TRAIN_G, "unseen graphs": TEST_G, "consensus graph": [0]}
def _n_per_graph(setname): return max(NE // 6, 12) if setname != "consensus graph" else NE
def rl_dir(slug, seed): return OUT / "runs" / f"v6_{slug}_s{seed}"

def eval_policy(policy_fn, graphs, n, cfg=None, bank_seed=1234, profiles=None):
    """Runs one policy on every graph in `graphs` (same learner bank for every method => paired comparison)."""
    cfg = cfg or NOM_CFG; dfs, curves = [], []
    for g in graphs:
        r = run_eval(policy_fn, profiles or PROF_ALL, n, cfg, bank_seed + g, gid=g); r["df"]["graph"] = g; dfs.append(r["df"]); curves.append(r["curve"])
    return dict(df=pd.concat(dfs, ignore_index=True), curve=np.vstack(curves))

def cached_eval(tag, policy_fn, graphs, n, bank_seed=1234):
    f = OUT / "evalcache" / f"{tag}.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    res = eval_policy(policy_fn, graphs, n, None, bank_seed); pickle.dump(res, open(f, "wb")); return res

def paired_stats(a, b, rng):
    d = np.asarray(a) - np.asarray(b); lo, hi = boot_ci(d, rng)
    try: p = stats.wilcoxon(d).pvalue
    except Exception: p = np.nan
    return dict(mean_diff=d.mean(), ci_lo=lo, ci_hi=hi, cohen_dz=d.mean() / (d.std(ddof=1) + 1e-12), wilcoxon_p=p)

def tune_greedy():
    """Greedy hyper-parameters tuned on TRAINING graphs/profiles with a separate learner bank (fair, strong baseline)."""
    best = None; rows = []
    for mr in [4, 6, 8, 10]:
        for mg in [0.0, .1]:
            for st in [.30, .40, .50, .62]:
                d = eval_policy(make_greedy(mg, 1, mr, st), [0, 3, 6, 9], max(PC["val_n"] // 2, 10), None, 777, PROF_TRAIN)["df"].final.mean(); rows.append(dict(maxrep=mr, margin=mg, solo_thr=st, val_final=d))
                if best is None or d > best[0]: best = (d, mg, mr, st)
    save_table(pd.DataFrame(rows), "baseline_greedy_tuning"); LOG.info(f"Greedy tuned: margin={best[1]} maxrep={best[2]} solo_thr={best[3]} val={best[0]:.3f}")
    return make_greedy(best[1], 1, best[2], best[3])

M_BASE = {}
MODEL_SPECS = {k: (v[0], v[1:]) for k, v in (VARIANTS.items() if TORCH else [])}
V6_PPO = ["Flat-MLP PPO", "Flat-joint PPO", "H-PPO (ours)", "H-PPO (no graph)", "H-PPO+GNN (ours)"]
DQN_SPECS = {"PDDDQN (graph DQN)": ("pdddqn", DuelingQ), "G-DQN (graph-encoder DQN)": ("gdqn", GraphQ)} if TORCH else {}
def load_model(name, seed):
    slug, (kind, g, r) = MODEL_SPECS[name]; m = make_policy(kind, g, r)
    m.load_state_dict(torch.load(rl_dir(slug, seed) / "final.pt", map_location=DEVICE, weights_only=False)); m.eval(); return m
def load_dqn(seed, name="PDDDQN (graph DQN)"):
    slug, cls = DQN_SPECS[name]; net = cls().to(DEVICE); net.load_state_dict(torch.load(rl_dir(slug, seed) / "final.pt", map_location=DEVICE, weights_only=False)); net.eval(); return net
def available_seeds(slug): return [s for s in SEEDS if (rl_dir(slug, s) / "final.pt").exists()]

def _slug(x): return "".join(c for c in x if c.isalnum())
def eval_method(name, setname, n=None):
    """Returns (df averaged over seeds for learned methods, mean curve, per-seed dfs)."""
    n = n or _n_per_graph(setname); graphs = GRAPH_SETS[setname]; tag0 = f"v6_{_slug(name)}_{_slug(setname)}_n{n}"
    if name in M_BASE: r = cached_eval(tag0, M_BASE[name], graphs, n); return r["df"], r["curve"], [r["df"]]
    if name in DQN_SPECS: slug, mk = DQN_SPECS[name][0], (lambda s: dqn_policy_fn(load_dqn(s, name)))
    else: slug = MODEL_SPECS[name][0]; mk = (lambda s: rl_policy_fn(load_model(name, s), greedy=True))
    outs = [cached_eval(f"{tag0}_s{s}", mk(s), graphs, n) for s in available_seeds(slug)]
    if not outs: return None, None, []
    num = [c for c in outs[0]["df"].columns if c not in ("profile", "learner", "graph")]
    dfm = outs[0]["df"][["profile", "learner", "graph"]].copy()
    for c in num: dfm[c] = np.mean([o["df"][c].values for o in outs], 0)
    return dfm, np.mean([o["curve"] for o in outs], 0), [o["df"] for o in outs]


# ===== CELL: stages 0-2 (domain + graph pool, baselines, training) =====
def stage_domain():
    rows = [dict(id=CID[k], subdomain=CNAME[k], domain=DOMAINS[DOM[k]], emph_I=EMPH[k, 0], emph_II=EMPH[k, 1], emph_III=EMPH[k, 2], entry=LEVELS[int(ENTRY[k])], depth=int(DEPTH[k]), n_prereq=int((P[k] > 0).sum())) for k in range(K)]
    save_table(pd.DataFrame(rows), "domain_subdomains")
    pr = []
    for p, lv in PROFILE_LEVELS.items():
        T = PROF_ALL[p]; pr.append(dict(profile=p, name=PROFILE_NAMES[p], levels_I_II_III="/".join("-" if l is None else LEVELS[l] for l in lv), n_required=int((T > 0).sum()), mean_target=float(T[T > 0].mean()) if (T > 0).any() else 0.0, budget=budget_for(T), split="train" if p in TRAIN_P else "held-out (zero-shot)"))
    save_table(pd.DataFrame(pr), "domain_profiles")
    gr = []
    for g in range(NGP):
        e0 = set(map(tuple, np.argwhere(PP[0] > 0))); e1 = set(map(tuple, np.argwhere(PP[g] > 0)))
        gr.append(dict(graph=g, role="expert consensus" if g == 0 else ("train" if g in TRAIN_G else "unseen test"), n_edges=len(e1), edges_removed=len(e0 - e1), edges_added=len(e1 - e0), max_depth=int(PD[g].max())))
    save_table(pd.DataFrame(gr), "graph_pool")
    if CONS.get("agree") is not None:
        save_table(CONS["agree"], "rater_agreement")
        if "edge_table" in CONS: save_table(CONS["edge_table"], "rater_edge_ratings")
    (OUT / "logs" / "graph_source.txt").write_text(CONS["source"])

def stage_baselines():
    M_BASE["Random"] = pol_random; M_BASE["Fixed-linear"] = pol_fixed; M_BASE["Prereq-planner"] = pol_planner
    M_BASE["Greedy (tuned)"] = tune_greedy(); M_BASE["Read+guided heuristic"] = pol_read_guided; M_BASE["True-state heuristic (ref.)"] = pol_oracle
    rows = []
    for nm in M_BASE:
        row = dict(method=nm)
        for sn in GRAPH_SETS: d, _, _ = eval_method(nm, sn, n=max(PC["val_n"] // 2, 10)); row[sn] = d.final.mean()
        rows.append(row)
    t = save_table(pd.DataFrame(rows), "sanity_baselines"); LOG.info("baseline sanity:\n" + df_to_md(t))

def make_val_fn():
    def fn(model):
        pol = dqn_policy_fn(model) if isinstance(model, (DuelingQ, GraphQ)) else rl_policy_fn(model, greedy=True)
        a = eval_policy(pol, [0, 4, 8], max(PC["val_n"] // 3, 8), None, 4321, PROF_TRAIN)["df"].final.mean()
        b = eval_policy(pol, [12, 14], max(PC["val_n"] // 3, 8), None, 4321, PROF_ALL)["df"].final.mean()
        return dict(val_train=a, val_unseen_monitor=b)          # unseen-graph value is logged for monitoring ONLY (never used for selection)
    return fn

def stage_knn():
    GRAPH_SET[:] = TRAIN_G; S_P = ProfileSampler("P", TRAIN_P)
    data = build_knn_data(S_P, NOM_CFG, PC["knn_envs"], PC["knn_steps"], seed=0)
    LOG.info(f"KNN logged data: {len(data[0])} transitions"); M_BASE["KNN (logged data)"] = make_knn_policy(data)

def stage_train():
    GRAPH_SET[:] = TRAIN_G; S_P = ProfileSampler("P", TRAIN_P)
    vf = make_val_fn(); U = PC["updates"]; kw = dict(n_envs=PC["n_envs"], n_steps=PC["n_steps"], eval_fn=vf, eval_every=PC["eval_every"])
    for s in SEEDS:
        for name in V6_PPO:
            if time_left_h() < .4: LOG.info("time limit reached: skipping remaining training"); return
            slug, (kind, g, r) = MODEL_SPECS[name]; LOG.info(f"--- training {name} seed {s}")
            train_ppo(kind, s, S_P, NOM_CFG, U, rl_dir(slug, s), graph=g, role=r, **kw)
        for name, (slug, cls) in DQN_SPECS.items():
            if time_left_h() < .4: return
            LOG.info(f"--- training {name} seed {s}")
            train_pdddqn(s, S_P, NOM_CFG, PC["dqn_iters"], rl_dir(slug, s), net_cls=cls, n_envs=PC["dqn_envs"], eval_fn=vf, eval_every=max(PC["dqn_iters"] // 10, 50))

def selftest():
    """Tiny end-to-end run of every learner type on the multi-graph world (fails fast)."""
    LOG.info("selftest: all learners on a tiny budget"); GRAPH_SET[:] = TRAIN_G
    S_P = ProfileSampler("P", TRAIN_P); tmp = OUT / "selftest"; tmp.mkdir(exist_ok=True)
    o = TutorEnv(4, NOM_CFG, role_fn=S_P, seed=1).obs(); assert o.shape == (4, OBS_DIM) and np.isfinite(o).all()
    for kind in ["hier", "hier_gnn", "flat_joint", "flat_mlp"]:
        m, _ = train_ppo(kind, 0, S_P, NOM_CFG, 2, tmp / f"ppo_{kind}", n_envs=8, n_steps=16, eval_fn=None)
        r = eval_policy(rl_policy_fn(m), [0, 13], 4, None, 1234, {"P1": PROF_ALL["P1"], "P6": PROF_ALL["P6"]})["df"]; assert len(r) == 16 and np.isfinite(r.final).all(), kind
    for cls in [DuelingQ, GraphQ]:
        net, _ = train_pdddqn(0, S_P, NOM_CFG, 60, tmp / f"dqn_{cls.__name__}", net_cls=cls, n_envs=8, batch=16, warm=40, eval_every=60)
        r = eval_policy(dqn_policy_fn(net), [0, 14], 4, None, 1234, {"P1": PROF_ALL["P1"]})["df"]; assert np.isfinite(r.final).all()
    for nm, pol in [("planner", pol_planner), ("greedy", make_greedy(0.0, 1, 6)), ("oracle", pol_oracle)]:
        r = eval_policy(pol, [0, 12], 4, None, 1234, {"P1": PROF_ALL["P1"], "P6": PROF_ALL["P6"]})["df"]; assert np.isfinite(r.final).all(), nm
    d = build_knn_data(S_P, NOM_CFG, 8, 30); r = eval_policy(make_knn_policy(d, 5), [0], 4, None, 1234, {"P1": PROF_ALL["P1"]})["df"]; assert np.isfinite(r.final).all()
    shutil.rmtree(tmp, ignore_errors=True); LOG.info("selftest passed")


# ===== CELL: stages 3-7 (multi-graph comparison, seed-level statistics, per-graph breakdown, brief, zip) =====
CORE = ["Random", "Fixed-linear", "Prereq-planner", "Greedy (tuned)", "Read+guided heuristic", "KNN (logged data)", "PDDDQN (graph DQN)", "G-DQN (graph-encoder DQN)", "Flat-MLP PPO", "Flat-joint PPO", "H-PPO (ours)", "H-PPO+GNN (ours)"]
ABL = ["H-PPO (ours)", "H-PPO (no graph)", "H-PPO+GNN (ours)"]
REFM = ["True-state heuristic (ref.)"]
OURS_LIST = ["H-PPO+GNN (ours)", "H-PPO (ours)"]
COL = {"Random": GREY, "Fixed-linear": "#b9b7b0", "Prereq-planner": YELLOW, "Greedy (tuned)": ORANGE, "Read+guided heuristic": "#c9a227", "KNN (logged data)": MAGENTA, "PDDDQN (graph DQN)": VIOLET, "G-DQN (graph-encoder DQN)": "#6a3d9a",
       "Flat-MLP PPO": AQUA, "Flat-joint PPO": GREEN, "H-PPO (ours)": BLUE, "H-PPO+GNN (ours)": "#08306b", "True-state heuristic (ref.)": INK, "H-PPO (no graph)": "#7fa8d9"}
RNG = np.random.default_rng(0)
RES = {}          # (method, graph-set) -> (df, curve, per-seed dfs)

def collect(setname, methods):
    out = {}
    for m in methods:
        try:
            d, c, per = eval_method(m, setname)
            if d is not None: out[m] = (d, c, per)
        except Exception as e: LOG.info(f"  eval failed for {m} on {setname}: {type(e).__name__}: {e}")
    return out

def ci_str(x):
    lo, hi = boot_ci(x, RNG); return f"{np.mean(x):.3f} [{lo:.3f}, {hi:.3f}]"

def stage_main():
    global RES
    for sn in GRAPH_SETS:
        for m, v in collect(sn, CORE + ABL[1:2] + REFM).items(): RES[(m, sn)] = v
    rows = []
    for (m, sn), (d, c, per) in RES.items():
        tr, he = d[d.profile.isin(TRAIN_P)], d[d.profile.isin(HELD_P)]
        rows.append(dict(graphs=sn, method=m, final_trainprof=ci_str(tr.final), final_heldprof=ci_str(he.final), final_all=ci_str(d.final), auc=d.auc.mean(), time_to_80pct=d.ttc.mean(), success80=d.success.mean(), met_targets=d.met.mean(), n_seeds=len(per)))
    T1 = save_table(pd.DataFrame(rows), "main_results_by_graphset")
    for sn in GRAPH_SETS: LOG.info(f"main results [{sn}]:\n" + df_to_md(T1[T1.graphs == sn][["method", "final_trainprof", "final_heldprof", "final_all", "success80"]]))
    # per-graph breakdown (all profiles)
    pg = pd.DataFrame({m: pd.concat([RES[(m, sn)][0].groupby("graph").final.mean() for sn in ("train graphs", "unseen graphs") if (m, sn) in RES]) for m in dict.fromkeys(k[0] for k in RES)}).T
    save_table(pg, "per_graph_final", index=True)
    # activity mix
    am = pd.DataFrame({m: d[[f"act{j}" for j in range(A)]].mean().values for (m, sn), (d, _, _) in RES.items() if sn == "unseen graphs"}, index=ACT_NAMES).T; save_table(am, "activity_mix_unseen", index=True)
    # figure: three panels (graph sets)
    ms = [m for m in CORE if (m, "unseen graphs") in RES]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for a_, sn in zip(ax, GRAPH_SETS):
        vals = [RES[(m, sn)][0].final for m in ms]; mu = [v.mean() for v in vals]; ci = [boot_ci(v, RNG) for v in vals]
        a_.bar(range(len(ms)), mu, color=[COL[m] for m in ms], yerr=[[mu[i] - ci[i][0] for i in range(len(ms))], [ci[i][1] - mu[i] for i in range(len(ms))]], capsize=2, edgecolor="none")
        if (REFM[0], sn) in RES: a_.axhline(RES[(REFM[0], sn)][0].final.mean(), color=INK, ls="--", lw=1, label="reference heuristic with true mastery (not an upper bound)")
        a_.set_xticks(range(len(ms))); a_.set_xticklabels(ms, rotation=35, ha="right"); a_.set_ylim(0, 1); a_.set_title(sn); a_.set_ylabel("final attainment"); a_.grid(axis="x", visible=False)
    ax[0].legend(loc="lower right"); savefig(fig, "fig02_main_by_graphset")
    # figure: held-out profiles on unseen graphs
    fig, a_ = plt.subplots(figsize=(8.5, 4))
    vals = [RES[(m, "unseen graphs")][0][RES[(m, "unseen graphs")][0].profile.isin(HELD_P)].final for m in ms]; mu = [v.mean() for v in vals]; ci = [boot_ci(v, RNG) for v in vals]
    a_.bar(range(len(ms)), mu, color=[COL[m] for m in ms], yerr=[[mu[i] - ci[i][0] for i in range(len(ms))], [ci[i][1] - mu[i] for i in range(len(ms))]], capsize=2, edgecolor="none")
    a_.set_xticks(range(len(ms))); a_.set_xticklabels(ms, rotation=35, ha="right"); a_.set_ylim(0, 1); a_.set_ylabel("final attainment"); a_.set_title("Held-out profiles on unseen prerequisite graphs (double zero-shot)"); savefig(fig, "fig03_double_zero_shot")
    # training curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, slug in [(n_, MODEL_SPECS[n_][0]) for n_ in V6_PPO] + [(n_, v_[0]) for n_, v_ in DQN_SPECS.items()]:
        logs = [pd.read_csv(rl_dir(slug, s) / "log.csv") for s in available_seeds(slug) if (rl_dir(slug, s) / "log.csv").exists()]
        if not logs: continue
        for a_, col in zip(ax, ["val_train", "val_unseen_monitor"]):
            try: L = pd.concat(logs).dropna(subset=[col]).groupby("steps")[col].mean(); a_.plot(L.index, L.values, color=COL.get(name, GREY), label=name)
            except Exception: pass
    ax[0].set_title("Validation attainment (training graphs)"); ax[1].set_title("Unseen graphs (monitor only)"); [a_.set_xlabel("environment steps (log scale)") for a_ in ax]; [a_.set_xscale("symlog", linthresh=1e4) for a_ in ax]; ax[0].legend(fontsize=6); savefig(fig, "fig07_training_curves")

def stage_seedstats():
    """Seed-level inference (training seed = independent unit)."""
    def sm(m, sn, msk=None): return np.array([(dd if msk is None else dd[dd.profile.isin(msk)]).final.mean() for dd in RES[(m, sn)][2]])
    rows = []
    for OURS in OURS_LIST:
        for sn in GRAPH_SETS:
            for grp, msk in [("all profiles", None), ("held-out profiles", HELD_P)]:
                if (OURS, sn) not in RES: continue
                a = sm(OURS, sn, msk)
                for m in CORE:
                    if m == OURS or (m, sn) not in RES: continue
                    b = sm(m, sn, msk); lo, hi = boot_ci(np.subtract.outer(a, b).ravel(), RNG)
                    try: p = stats.mannwhitneyu(a, b, alternative="greater").pvalue if len(b) > 1 else np.nan
                    except Exception: p = np.nan
                    rows.append(dict(ours=OURS, graphs=sn, profiles=grp, versus=m, ours_mean=a.mean(), ours_seed_sd=a.std(ddof=1) if len(a) > 1 else np.nan, other_mean=b.mean(), other_seed_sd=b.std(ddof=1) if len(b) > 1 else np.nan,
                                     diff=a.mean() - b.mean(), seedpair_ci_lo=lo, seedpair_ci_hi=hi, frac_seed_pairs_won=float(np.mean(a[:, None] > b[None, :])), worst_ours_minus_best_other=a.min() - b.max(), mannwhitney_p=p))
    if rows: save_table(pd.DataFrame(rows), "seed_level_stats")

def stage_graphuse():
    """Does knowing the graph matter? H-PPO+GNN / H-PPO / H-PPO(no graph) and the Prereq-planner: train-graph vs unseen-graph gap."""
    rows = []
    for m in ["H-PPO+GNN (ours)", "H-PPO (ours)", "H-PPO (no graph)", "G-DQN (graph-encoder DQN)", "PDDDQN (graph DQN)", "Flat-joint PPO", "Prereq-planner", "Greedy (tuned)"]:
        if (m, "train graphs") in RES and (m, "unseen graphs") in RES:
            a, b = RES[(m, "train graphs")][0].final.mean(), RES[(m, "unseen graphs")][0].final.mean(); rows.append(dict(method=m, train_graphs=a, unseen_graphs=b, generalisation_gap=a - b))
    if rows: save_table(pd.DataFrame(rows), "graph_generalisation_gap")

def stage_brief():
    lines = [f"# Results brief (auto-generated) - v6 multi-graph benchmark - profile `{PROFILE}`", "", f"- graph / emphasis / entry-levels source: **{CONS['source']}**", f"- seeds: {SEEDS} | PPO updates: {PC['updates']} | eval learners per profile: {NE}",
             f"- stage status: {json.dumps(STAGE_STATUS)}", f"- wall-clock: {(time.time() - T_START) / 3600:.2f} h", ""]
    for nm, title in [("main_results_by_graphset", "Main results by graph set"), ("seed_level_stats", "Seed-level statistics (primary inference)"), ("graph_generalisation_gap", "Train-graph vs unseen-graph gap"), ("per_graph_final", "Per-graph final attainment"),
                      ("graph_pool", "Graph pool"), ("rater_agreement", "Expert agreement"), ("domain_profiles", "CFQT profiles in the simulator"), ("sanity_baselines", "Baseline sanity")]:
        f = OUT / "tables" / f"{nm}.md"
        if f.exists(): lines += [f"## {title}", f.read_text(), ""]
    (OUT / "RESULTS_BRIEF.md").write_text("\n".join(lines))

def stage_zip():
    cfg = dict(profile=PROFILE, PC=PC, graph_source=CONS["source"], FAMILIES={k: asdict(v) for k, v in FAMILIES.items()}, TRAIN_P=TRAIN_P, HELD_P=HELD_P, TAU=TAU.tolist(), BUDGET=dict(A=BUD_A, B=BUD_B, MIN=BUD_MIN),
               env=dict(python=platform.python_version(), torch=torch.__version__ if TORCH else None, cuda=(torch.cuda.get_device_name(0) if TORCH and torch.cuda.is_available() else None), numpy=np.__version__, pandas=pd.__version__))
    json.dump(cfg, open(OUT / "config.json", "w"), indent=1, default=str)
    base = Path("."); MAXB = 24 * 1024 * 1024        # every zip stays below ~24 MB 
    def add_group(label, files):
        """greedy split of `files` into zips of at most MAXB bytes (uncompressed estimate)."""
        out, cur, size, n = [], [], 0, 1
        def flush():
            nonlocal cur, size, n
            if not cur: return
            zp = base / f"qrl_{PROFILE}_{label}_part{n}.zip"
            with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
                for f in cur: z.write(f, f.relative_to(OUT.parent))
            out.append(zp); cur, size, n = [], 0, n + 1
        for f in files:
            s = f.stat().st_size
            if cur and size + s > MAXB: flush()
            cur.append(f); size += s
        flush(); return out
    allf = [f for f in sorted(OUT.rglob("*")) if f.is_file() and "evalcache" not in f.parts and "selftest" not in f.parts and f.suffix != ".pkl"]
    core = [f for f in allf if f.suffix.lower() in (".md", ".csv", ".json", ".txt", ".log", ".tex", ".png") and "runs" not in f.parts or (f.name == "log.csv" and "runs" in f.parts)]
    pdfs = [f for f in allf if f.suffix.lower() == ".pdf"]
    ckpt = [f for f in allf if f.name == "final.pt"]             # intermediate ckpt.pt files are not exported
    made = add_group("1_core_results", core) + add_group("2_figures_pdf", pdfs) + add_group("3_checkpoints_optional", ckpt)
    for zp in made: LOG.info(f"RESULT ZIP: {zp} ({zp.stat().st_size / 1e6:.1f} MB)")
    LOG.info("Archives written: core results, figures (PDF) and optional checkpoints (needed only to resume).")
    try:
        from IPython.display import FileLink, display; [display(FileLink(str(z_))) for z_ in made]
    except Exception: pass

# ===== CELL: RUN EVERYTHING =====
run_stage("0_domain", stage_domain)
run_stage("1_baselines", stage_baselines)
if TORCH:
    run_stage("2a_selftest", selftest, critical=True)
    run_stage("2b_knn", stage_knn)
    run_stage("2c_train", stage_train)
    run_stage("3_main", stage_main)
    run_stage("3b_seedstats", stage_seedstats)
    run_stage("3c_graphuse", stage_graphuse)
else:
    LOG.info("torch missing: only baselines/domain stages ran")
run_stage("7_brief", stage_brief)
run_stage("8_zip", stage_zip)
print(open(OUT / "RESULTS_BRIEF.md").read()[:3000])
