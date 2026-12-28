"""用 AI 模型把第一批的候選放鬆到底，估計 DFT 精修以後會降多少，也看哪些候選其實是同一個山口。

在 tsfinder 資料夾裡，用你跑 `search --surface esen` 的同一個 Python 執行。KIT 是這個檔案所在的資料夾：

    python KIT/relax_on_model.py --check                核對檔案和兩個模型，順便估計全部要多久
    python KIT/relax_on_model.py                        兩個模型、全部的結構，依序算完
    python KIT/relax_on_model.py --model esen           只用一個模型，另一個可以同時在別張卡上算
    python KIT/relax_on_model.py --model uma rxn4_s0    只算這幾個
    python KIT/relax_on_model.py --list                 每一個算到哪裡

中斷了就再執行同一行，算完的不會重算。結果存在 out/<模型>/，算完用 check_results.py 看。

第一批的 19 個候選，從你那邊 DFT 算完的結構開始，檔案在第一批那個 repo 的 out/。反應物和 rxn3 的 s0、s4 從 start/ 附的結構開始。

放鬆的方法和 rxn3 的精修（refine_rxn3.py）相同，只是能量和受力由模型算，不是 DFT：只沿反應的方向往上爬，其他方向全部
往下放鬆，直到受力小於 0.0005 Ha/Å，而且估計再放鬆也低不到 0.0005 eV。多出來的虛頻就推開再放鬆，最多三輪。

模型只用來估計，不能判定一個結構是不是過渡態，所以這裡不會印通過或不通過。
"""
import argparse
import json
import logging
import os
import re
import sys
import time
import traceback
import warnings
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")    # the model files are on this machine; do not look for them on the net
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)                # fairchem says something harmless each time it loads UMA

import numpy as np

try:
    import tsfind  # noqa: F401
except ImportError:
    sys.path.insert(0, os.getcwd())

HERE = Path(__file__).resolve().parent
MODELS = {"esen": "eSEN", "uma": "UMA"}
EV, CM = 27.211386245988, 521.47                # Ha -> eV; sqrt(eV / A^2 / amu) -> cm^-1
MASS = {"H": 1.008, "C": 12.011, "O": 15.999, "Si": 28.085, "Cl": 35.45}
SAME_START, SAME_END = 0.002, 0.005             # eV; further off from our numbers, something is different
SETTLED, TO_GAIN = 0.0005, 0.0005               # Ha/A; eV that the quadratic model still sees below
SOFT, UP, DOWN, MOST = 0.001, 0.10, 0.20, 80    # Ha/A^2; A that an atom moves at most in one step; steps
RENEW = 10                                      # steps on one exact Hessian
PUSHES, PUSH = 3, 0.25                          # rounds; A
EXPECTED = 0.003                                # Ha/A that the forces may be off after a step of full length
CALLS = {26: 700, 27: 700, 33: 1100}            # what one structure takes, by its number of atoms; for the estimate


# --- the reactions and the structures to start from ----------------------------------------------

class Reaction:
    """The atoms, the four bonds that change (the first two break) and the pairs of atoms at a stiff distance."""

    def __init__(self, short, q):
        self.short, self.name, self.symbols = short, q["name"], q["symbols"]
        self.changing, self.breaks = np.array(q["breaking"] + q["forming"]) - 1, len(q["breaking"])
        self.labels = ["-".join(f"{self.symbols[i]}{i + 1}" for i in pair) for pair in self.changing]
        bonds = {frozenset(pair) for pair in q["bonds"]}            # those that exist at either end
        near = bonds | {a ^ b for a in bonds for b in bonds if len(a & b) == 1}
        self.stiff = np.array(sorted(map(sorted, near))) - 1        # bonded, or bonded to the same atom


@lru_cache(None)
def reaction(short):
    return Reaction(short, json.loads((HERE / "reactions.json").read_text(encoding="utf-8"))[short])


def ours(name):
    """A structure of start/, with the atoms checked."""
    lines = (HERE / "start" / f"{name}.xyz").read_text(encoding="utf-8").split("\n")
    rows = [line.split() for line in lines[2:2 + int(lines[0])]]
    if [r[0] for r in rows] != reaction(name.split("_")[0]).symbols:
        raise SystemExit(f"start/{name}.xyz 的原子種類或順序不對，請重新下載這個 repo")
    return np.array([[float(v) for v in r[1:4]] for r in rows]).reshape(-1)


def yours(name, batch1):
    """What the DFT of batch 1 made of this candidate: dict(x, eV, verdict), or None if it is not there."""
    f = batch1 / name / "result.json"
    q = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if not q.get("finished") or not q.get("ts"):
        return None
    x, rx = np.asarray(q["ts"]["x"], float).reshape(-1), reaction(name.split("_")[0])
    if q["reaction"] != rx.name or len(x) != 3 * len(rx.symbols):
        raise SystemExit(f"第一批的 out/{name} 不是 {rx.name} 的結果，請確認 --batch1 指的資料夾")
    return dict(x=x, eV=q["ts"]["barrier_vs_complex_eV"], verdict=q["verdict"])


# --- the models ---------------------------------------------------------------------------------

class Model:
    """One of tsfind's learned surfaces for one reaction. It remembers the last structure it was asked about."""

    def __init__(self, key, symbols, device):
        from tsfind.surfaces import make_surface

        self.raw, self.calls, self.at, self.curved_at = make_surface(key, symbols, device=device), 0, None, None

    def both(self, x):
        """(energy in Ha, gradient in Ha/A)"""
        if self.at is None or not np.array_equal(self.at, x):
            self.value = float(self.raw.energy(x)), np.asarray(self.raw.gradient(x), float).reshape(-1)
            self.at, self.calls = np.array(x, float), self.calls + 1
        return self.value

    def hessian(self, x, h=0.01):
        """The curvature in Ha/A^2, from the gradients at 0.01 A to either side along every coordinate."""
        if self.curved_at is None or not np.array_equal(self.curved_at, x):
            rows = []
            for i in range(len(x)):
                step = np.zeros(len(x))
                step[i] = h
                rows.append((self.both(x + step)[1] - self.both(x - step)[1]) / (2 * h))
            self.curved, self.curved_at = (np.array(rows) + np.array(rows).T) / 2, np.array(x, float)
        return self.curved


@lru_cache(4)
def model_for(key, short, device):
    return Model(key, reaction(short).symbols, device)


# --- directions ---------------------------------------------------------------------------------

def largest_force(g):
    return float(np.linalg.norm(np.asarray(g).reshape(-1, 3), axis=1).max())


def shape_only(weight, centred):
    """An orthonormal basis of all ways to move the atoms except shifting and turning the whole molecule."""
    shifts = [np.tile(e, (len(centred), 1)) for e in np.eye(3)]
    turns = [np.cross(e, centred) for e in np.eye(3)]
    whole = np.array([(weight[:, None] * v).ravel() for v in shifts + turns]).T
    return np.linalg.svd(whole, full_matrices=True)[0][:, 6:]


def directions(H, x):
    """(curvature, direction) of every way to change the shape, from the most downward one up; directions in columns."""
    p = np.asarray(x).reshape(-1, 3)
    Q = shape_only(np.ones(len(p)), p - p.mean(0))
    lam, V = np.linalg.eigh(Q.T @ H @ Q)
    return lam, Q @ V


def frequencies(H, x, symbols):
    """All vibrations in cm^-1, imaginary ones as negative numbers, as Gaussian and PySCF work them out."""
    m, p = np.array([MASS[s] for s in symbols]), np.asarray(x).reshape(-1, 3)
    Q, w = shape_only(np.sqrt(m), p - m @ p / m.sum()), np.repeat(m, 3) ** -0.5
    lam = np.linalg.eigvalsh(Q.T @ (H * EV * np.outer(w, w)) @ Q)
    return np.sign(lam) * CM * np.sqrt(np.abs(lam))


def stretch(x, pairs):
    """The distances of these pairs of atoms, and the matrix that turns a small step into the change of each."""
    p, (i, j), rows = np.asarray(x).reshape(-1, 3), pairs.T, np.arange(len(pairs))
    d = np.linalg.norm(p[i] - p[j], axis=1)
    B = np.zeros((len(pairs), len(p), 3))
    B[rows, i], B[rows, j] = (p[i] - p[j]) / d[:, None], (p[j] - p[i]) / d[:, None]
    return d, B.reshape(len(pairs), -1)


def reaction_in(rx, x, U):
    """How much of the reaction is in each direction, A per A: bonds that break grow while those that form shrink."""
    change = stretch(x, rx.changing)[1] @ U
    return np.abs(change[:rx.breaks].sum(0) - change[rx.breaks:].sum(0))


def along_arcs(rx, x, s):
    """x + s, with the parts of the molecule that turn going along arcs.

    On a straight line their bonds would stretch, and the stiff forces from that would drown the weak ones that matter
    here. So every distance between two atoms that are bonded, or bonded to the same atom, changes by what s means to
    first order and by nothing more.
    """
    d, B = stretch(x, rx.stiff)
    want, y = d + B @ s, x + s
    for _ in range(30):
        d, B = stretch(y, rx.stiff)
        fix = np.linalg.pinv(B, rcond=0.03) @ (want - d)
        y = y + fix
        if np.abs(fix).max() < 1e-7:
            break
    return y


def felt(rx, H, g, x):
    """The curvature that steps along arcs feel: H without the part that comes from bonds under force turning."""
    p, H = np.asarray(x).reshape(-1, 3), H.copy()
    d, B = stretch(x, rx.stiff)
    for (i, j), r, f in zip(rx.stiff, d, np.linalg.pinv(B, rcond=0.03).T @ g):
        u = (p[i] - p[j]) / r
        turn, a, b = f / r * (np.eye(3) - np.outer(u, u)), slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
        H[a, a] -= turn
        H[b, b] -= turn
        H[a, b] += turn
        H[b, a] += turn
    return H


def updated(H, s, y):
    """Bofill's update of the curvature after a step s that changed the gradient by y."""
    e, ss = y - H @ s, float(s @ s)
    ee, es = float(e @ e), float(e @ s)
    if ss < 1e-12 or ee < 1e-12:
        return H
    phi = es * es / (ee * ss)
    one = np.outer(e, e) / es if abs(es) > 1e-12 else 0.0
    two = (np.outer(e, s) + np.outer(s, e)) / ss - es * np.outer(s, s) / ss ** 2
    H = H + phi * one + (1 - phi) * two
    return (H + H.T) / 2


# --- all the way down, or up to the pass itself ---------------------------------------------------

def tighten(pes, rx, x, climbing, note):
    """Relax completely: down along every direction, except up along the reaction's own one if `climbing`.

    Whenever there is an exact Hessian, that is the direction with most of the reaction in it among those that curve
    downward; between two of them it is the one that continues the last. All others go down, also where the surface
    curves downward. A small force is not enough where the molecule is soft, so it also asks how much the quadratic
    model could still gain. An exact Hessian every RENEW steps and at the end, updates from the forces in between; the
    steps get shorter when the forces are not what the quadratic model said.
    Returns (x, the reaction's direction there, steps, whether it settled).
    """
    (e, g), H, age, reach, step, follow = pes.both(x), pes.hessian(x), 0, 0.5, 0, None
    while True:
        lam, U = directions(felt(rx, H, g, x), x)
        t, sinking = None, np.ones(len(lam), bool)
        if climbing:
            if not age:
                t = int(np.argmax(reaction_in(rx, x, U[:, :max(int((lam < 0).sum()), 1)])))
            else:
                t = int(np.argmax(np.abs(U.T @ follow)))
            follow, sinking[t] = U[:, t], False
        q, k = U.T @ g, np.maximum(np.abs(lam), SOFT)
        left = float((q ** 2 / k).sum()) / 2 * EV
        if largest_force(g) < SETTLED and left < TO_GAIN and (t is None or lam[t] < 0):
            if not age:
                return x, follow, step, True
            H, age = pes.hessian(x), 0
            continue
        if step == MOST:
            return x, follow, step, False
        sink = U[:, sinking] @ (-q[sinking] / k[sinking])
        sink *= min(1.0, reach * DOWN / max(largest_force(sink), 1e-12))
        climb = np.zeros_like(x) if t is None else follow * (q[t] / k[t])
        climb *= min(1.0, reach * UP / max(largest_force(climb), 1e-12))
        x1, step = along_arcs(rx, x, sink + climb), step + 1
        s, (e1, g1) = x1 - x, pes.both(x1)
        climb = np.zeros_like(x) if t is None else follow * (follow @ s)
        got, off = (g + g1) @ (s - climb) / 2 * EV, largest_force(g1 - g - H @ s)
        note(f"第 {step} 步：{(e1 - e) * EV:+.4f} eV，fmax {largest_force(g1):.5f}，走之前估計還有 {left:.4f} eV")
        H = updated(H, s, g1 - g)
        shrink = min(1.5, max(0.5, (EXPECTED / max(off, 1e-12)) ** 0.5))
        if got > 5e-4:                          # it went up where it should go down: go back, a bit wiser
            reach *= 0.5
            if age > 1:
                H, age = pes.hessian(x), 0
            continue
        reach = min(1.0, reach * shrink)
        x, e, g, age = x1, e1, g1, age + 1
        if age == RENEW:
            H, age = pes.hessian(x), 0


def look(pes, rx, x, zero):
    """Energy in eV above `zero`, forces, vibrations and the four bonds at x."""
    (e, g), cm = pes.both(x), frequencies(pes.hessian(x), x, rx.symbols)
    return dict(eV=(e - zero) * EV, fmax=largest_force(g), n_negative=int((cm < 0).sum()), lowest_cm=cm[:6].tolist(),
                bonds=stretch(x, rx.changing)[0].tolist(), x=np.asarray(x).tolist())


def refine(pes, rx, x, climbing, zero, note):
    """Tighten, count, push away from the imaginary modes that should not be there, and again.

    Returns (what it looks like at the end, whether it settled, steps in each round)."""
    rounds = []
    while True:
        x, follow, steps, settled = tighten(pes, rx, x, climbing, note)
        found, (lam, U) = look(pes, rx, x, zero), directions(pes.hessian(x), x)
        rounds.append(steps)
        extra = [i for i in range(len(lam)) if lam[i] < 0]
        if climbing:
            t = int(np.argmax(np.abs(U.T @ follow)))
            extra = [i for i in extra if i != t]
            found["reaction_in_mode"] = float(reaction_in(rx, x, U[:, [t]])[0])
        note(f"{found['eV']:+.4f} eV，虛頻 {found['n_negative']} 個，最低的頻率 {np.round(found['lowest_cm'], 1)}")
        if not settled or not extra or len(rounds) > PUSHES:
            return found, settled, rounds
        note(f"有 {len(extra)} 個和反應無關的方向還往下彎，推開再放鬆，第 {len(rounds)} 輪")
        for i in extra:
            v = U[:, i] * PUSH / largest_force(U[:, i])
            x = min((x + v, x - v), key=lambda y: pes.both(y)[0])


# --- one structure from start to finish ------------------------------------------------------------

def moved(a, b):
    """RMSD in A between two structures of the same molecule after the best fit, every atom to itself."""
    a, b = (np.asarray(q, float).reshape(-1, 3) for q in (a, b))
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    turn = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return float(np.sqrt(((a @ turn - b) ** 2).sum(1).mean()))


def versions(device):
    from importlib.metadata import version

    import torch

    return dict(fairchem=version("fairchem-core"), torch=torch.__version__,
                device=torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU")


def clean(exc):
    """The error in one line, without the paths of this machine: check_results.py shows it on the screen."""
    return re.sub(r"[^\s'\"]*[/\\][^\s'\"]*", "…", " ".join(f"{type(exc).__name__}: {exc}".split()))[:300]


def save(path, q):
    part = path.with_name(path.name + ".part")  # never leave a half-written file behind
    part.write_text(json.dumps(q, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(part, path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def run(key, name, start, path, device):
    """Relax one structure on one model. `start` holds x and, if it comes from batch 1, what DFT said about it."""
    rx, t0 = reaction(name.split("_")[0]), time.time()
    pes, log = model_for(key, rx.short, device), open(path.with_suffix(".log"), "w", encoding="utf-8")

    def note(text):
        print(f"{time.time() - t0:6.0f} 秒  {text}", file=log, flush=True)

    with log:
        zero, before = pes.both(ours(f"{rx.short}_reactant"))[0], pes.calls
        first = look(pes, rx, start["x"], zero)
        note(f"起點 {first['eV']:+.4f} eV，fmax {first['fmax']:.5f}，最低的頻率 {np.round(first['lowest_cm'], 1)}")
        last, settled, rounds = refine(pes, rx, start["x"], not name.endswith("reactant"), zero, note)
    q = dict(name=name, model=key, reaction=rx.name, bonds=rx.labels, finished=True, settled=settled, start=first,
             end=last, drop_eV=first["eV"] - last["eV"], moved_A=moved(first["x"], last["x"]), steps=rounds,
             start_from="第一批的 DFT 結構" if "verdict" in start else "任務包附的結構", dft_eV=start.get("eV"),
             dft_verdict=start.get("verdict"), calls=pes.calls - before, seconds=round(time.time() - t0),
             versions=versions(device))
    save(path, q)
    print(f"{MODELS[key]:4s} {name:14s} {first['eV']:7.3f} 變成 {last['eV']:6.3f} eV，降 {q['drop_eV']:.3f}；"
          f"虛頻 {last['n_negative']} 個，最低 {last['lowest_cm'][0]:.0f} cm-1；{q['seconds']} 秒"
          + ("" if settled else f"；走了 {MOST} 步還沒停"), flush=True)
    return q


def attempt(key, name, start, path, device):
    """One structure. An error in it does not stop the ones after it."""
    try:
        return run(key, name, start, path, device)
    except Exception as exc:
        traceback.print_exc()                   # on the screen only: it shows the paths of this machine
        save(path, dict(name=name, model=key, finished=False, error=clean(exc)))
        print(f"{MODELS[key]:4s} {name:14s} 中途出錯，先跳過：{clean(exc)}", flush=True)
        return None


# --- is this the same model as ours? -----------------------------------------------------------------

def same_model(key, known, folder, device):
    """Seconds that one call takes on this machine, if the energies of our starting structures agree; else None."""
    try:
        import torch

        if device.startswith("cuda") and not torch.cuda.is_available():
            print("這個 Python 看不到顯示卡。沒有顯示卡也能算，請加 --device cpu，一個結構要 5 到 15 分鐘")
            return None
        got, took = {}, []
        for name in sorted(known["start_eV"][key]):
            pes, x = model_for(key, name.split("_")[0], device), ours(name)
            zero = pes.both(ours(f"{name.split('_')[0]}_reactant"))[0]
            t = time.time()
            got[name] = (pes.both(x)[0] - zero) * EV
            took.append(time.time() - t)
    except Exception as exc:
        traceback.print_exc()
        print(f"\n{MODELS[key]} 沒有載入成功：{clean(exc)}")
        print("模型檔怎麼取得、要用哪個 Python，請看 README 的「模型檔」。還是不行就把這兩行告訴我們")
        return None
    off = {name: abs(got[name] - eV) for name, eV in known["start_eV"][key].items()}
    worst, seconds = max(off, key=off.get), float(np.median(took))
    good = off[worst] <= SAME_START
    save(folder / "check.json", dict(same=good, structures=len(off), largest_eV=off[worst], where=worst,
                                     seconds=seconds, versions=versions(device)))
    print(f"{MODELS[key]:4s} {len(off)} 個結構的能量和我們算的{'相符' if good else '不符'}，"
          f"最大差 {off[worst]:.4f} eV（{worst}）；算一次 {seconds:.2f} 秒", flush=True)
    if not good:
        print("模型檔或 fairchem-core 的版本和我們的不同。請先停下來，把這個畫面告訴我們")
        return None
    return seconds


def as_ours(key, name, q, known):
    """Whether this run from start/ ended where ours did."""
    want = known["end"][key][name]
    good = bool(q) and q["settled"] and abs(q["end"]["eV"] - want["eV"]) <= SAME_END
    print(f"     核對環境：{name} 我們算的是 {want['eV']:.3f} eV，{'相符' if good else '不符'}", flush=True)
    return good


def main() -> int:
    known = json.loads((HERE / "known.json").read_text(encoding="utf-8"))
    everything = sorted(f.stem for f in (HERE / "start").glob("*.xyz"))
    ap = argparse.ArgumentParser(description="用 AI 模型把第一批的候選放鬆到底，說明在檔案開頭")
    ap.add_argument("names", nargs="*", metavar="結構", help="例如 rxn1_s0、rxn1_reactant；不給就全部算")
    ap.add_argument("--model", choices=list(MODELS), help="只用這個模型；不給就兩個都用")
    ap.add_argument("--check", action="store_true", help="只核對檔案和模型，並估計要多久")
    ap.add_argument("--list", action="store_true", help="每一個算到哪裡")
    ap.add_argument("--batch1", type=Path, metavar="OUT",
                    default=HERE.parent / "tsfinder-gpu-tasks" / "batch1-kit" / "out",
                    help="第一批的 out/ 在哪裡，預設是旁邊的 tsfinder-gpu-tasks/batch1-kit/out")
    ap.add_argument("--from-kit", action="store_true", help="不用第一批的 DFT 結構，全部從任務包附的結構開始")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="結果放哪裡，預設是這個檔案旁邊的 out/")
    ap.add_argument("--device", default="cuda", help="cuda 或 cpu，預設 cuda")
    a = ap.parse_args()
    if unknown := [name for name in a.names if name not in everything]:
        ap.error(f"沒有這個結構：{'、'.join(unknown)}。可以用的有：{'、'.join(everything)}")
    names, keys = a.names or everything, [a.model] if a.model else list(MODELS)

    def path(key, name, from_kit=a.from_kit):   # a candidate of batch 1 that starts from start/ gets a name of its own
        return a.out / key / f"{'kit_' if from_kit and name in known['batch1'] else ''}{name}.json"

    if a.list:
        for name in names:
            state = {key: read(path(key, name)) for key in keys}
            print(f"{name:14s} " + "　".join(f"{MODELS[key]} " + (
                f"{q['end']['eV']:.3f} eV" if q.get("finished") else f"出錯（{q['error']}）" if q else "還沒算")
                for key, q in state.items()))
        return 0

    theirs = {name: None if a.from_kit else yours(name, a.batch1) for name in names if name in known["batch1"]}
    lost = [name for name, q in theirs.items() if q is None]
    if theirs and not a.from_kit:
        if len(lost) == len(theirs):
            print("找不到第一批的 DFT 結果。請加上 --batch1 和第一批 out 資料夾的位置；\n"
                  "如果那個資料夾已經刪掉了，改加 --from-kit，就會從任務包附的結構開始")
            return 1
        print(f"第一批的 DFT 結構找到 {len(theirs) - len(lost)} 個"
              + (f"，{'、'.join(lost)} 沒有，改用任務包附的" if lost else ""))
    starts, failed = {name: theirs.get(name) or dict(x=ours(name), eV=known["dft_eV"].get(name)) for name in names}, 0

    for key in keys:
        folder = a.out / key
        folder.mkdir(parents=True, exist_ok=True)
        if (seconds := same_model(key, known, folder, a.device)) is None:
            return 1
        left = [name for name in names if not read(path(key, name)).get("finished")]
        cost = [CALLS[len(reaction(name.split("_")[0]).symbols)] for name in left]
        print(f"     還有 {len(left)} 個要算，大約 {sum(cost) * seconds / 60:.0f} 分鐘", flush=True)
        if a.check:
            continue
        for name in known["first"][key]:        # before anything else, against our numbers
            f = path(key, name, from_kit=True)
            q = read(f)
            if not q.get("finished"):
                q = attempt(key, name, dict(x=ours(name)), f, a.device)
            if not as_ours(key, name, q, known):
                print("請先停下來，把這個畫面告訴我們")
                return 1
        for name in left:
            if not read(path(key, name)).get("finished"):           # with --from-kit it may be one of those
                failed += attempt(key, name, starts[name], path(key, name), a.device) is None
    if a.check:
        print("檔案和模型都核對過了，可以開始算")
    elif failed:
        print(f"有 {failed} 個中途出錯。請再執行同一行，只會重算那幾個；還是一樣就把畫面告訴我們")
    else:
        print("算完了。請執行 check_results.py，把畫面告訴我們")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
