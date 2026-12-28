"""看 relax_on_model.py 算完的結果。只讀 out/，不用顯示卡，也不影響正在算的工作，幾秒鐘就好。

KIT 是這個檔案所在的資料夾：

    python KIT/check_results.py                   先核對環境，再列出全部的結果
    python KIT/check_results.py rxn1_s1           只看這一個的細節，可以一次給好幾個
    python KIT/check_results.py --out 路徑/out     out/ 不在這個檔案旁邊的時候

除了 numpy，不需要別的套件。哪些候選是同一個山口，是這裡用放鬆後的結構比出來的。畫面上不會出現電腦名稱、帳號或路徑。
"""
import argparse
import json
import sys
import time
import unicodedata
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = {"esen": "eSEN", "uma": "UMA"}
SAME_END = 0.005                                # eV; further off from our numbers, something is different
SAME_PASS = 0.08                                # A; copies of one pass were up to 0.05 apart, two passes at least 0.18


# --- reading what is on the disk ----------------------------------------------------------------

def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


class Result:
    """One structure on one model: the run that starts from the DFT of batch 1, or else the one from start/."""

    def __init__(self, key, name, out):
        found = [read(out / key / f"{prefix}{name}.json") for prefix in ("", "kit_")]
        self.q = next((q for q in found if q.get("finished")), found[0])
        self.key, self.name, self.done = key, name, bool(self.q.get("finished"))
        self.reaction, self.what = name.split("_")
        self.ours = self.done and self.q["start_from"] == "任務包附的結構"
        self.is_pass = self.done and self.q["settled"] and self.what != "reactant"
        self.letter = ""

    @property
    def hoped(self):
        """What the barrier of a DFT refinement may be: that of now, less what the model gained. None if not known."""
        return self.q["dft_eV"] - self.q["drop_eV"] if self.done and self.q["dft_eV"] is not None else None


# --- which candidates end in the same pass --------------------------------------------------------

def distances(symbols, x):
    """All distances in the molecule, sorted within each pair of elements.

    Two structures with the same list are the same pass. Equivalent atoms that have changed places do not matter, and
    neither does a mirror image, which has the same energy.
    """
    p, kinds = np.reshape(x, (-1, 3)), {}
    for i, j in combinations(range(len(p)), 2):
        kinds.setdefault(tuple(sorted((symbols[i], symbols[j]))), []).append(float(np.linalg.norm(p[i] - p[j])))
    return np.concatenate([np.sort(kinds[k]) for k in sorted(kinds)])


def apart(a, b):
    """How different two such lists are, in A."""
    return float(np.sqrt(((a - b) ** 2).mean()))


def nearest(shape, others):
    """The place in `others` of the most similar shape, or None if that is not the same pass."""
    gaps = [apart(shape, other) for other in others]
    return int(np.argmin(gaps)) if gaps and min(gaps) < SAME_PASS else None


def passes(results, symbols):
    """The results of one model and one reaction, sorted into passes: the lowest first, each as a list of results."""
    found = []
    for r in sorted((r for r in results if r.is_pass), key=lambda r: r.q["end"]["eV"]):
        r.shape = distances(symbols, r.q["end"]["x"])
        near = nearest(r.shape, [group[0].shape for group in found])
        found.append([r]) if near is None else found[near].append(r)
    return found


def name_passes(by_model):
    """One letter for each pass of a reaction, from the lowest one of the first model on, the same on both models."""
    known = []                                  # one shape for each letter
    for groups in by_model:
        for group in groups:
            near = nearest(group[0].shape, known)
            if near is None:
                near = len(known)
                known.append(group[0].shape)
            for r in group:
                r.letter = chr(ord("A") + near)


# --- printing -----------------------------------------------------------------------------------

def row(*cells):
    """(text, width) pairs, a Chinese character being two wide; a negative width aligns to the right."""
    out = []
    for text, width in cells:
        gap = " " * (abs(width) - sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text))
        out.append(text + gap if width > 0 else gap + text)
    print("  ".join(out).rstrip())


def checks(results, known, out):
    """The first part of the screen. True if everything agrees that should."""
    fine = True
    for key, name in MODELS.items():
        q = read(out / key / "check.json")
        if q:
            fine &= q["same"]
            row(("起點能量", 12), ("相符" if q["same"] else "不符", 6),
                (f"{name} 有 {q['structures']} 個結構和我們算的比，最大差 {q['largest_eV']:.4f} eV", 1))
    for key, name in MODELS.items():
        same, text = True, []
        for n in known["first"][key]:           # the others may stop in the next pass on another machine
            q, want = read(out / key / f"kit_{n}.json"), known["end"][key][n]
            if q.get("finished"):
                good = q["settled"] and abs(q["end"]["eV"] - want["eV"]) <= SAME_END
                same &= good
                text.append(f"{n} {q['end']['eV']:.3f}（{want['eV']:.3f}{'' if good else '，不符'}）")
        if text:
            fine &= same
            for i in range(0, len(text), 3):
                row(("算過的答案" if not i else "", 12), (("相符" if same else "不符") if not i else "", 6),
                    (f"{name if not i else '    '} " + "、".join(text[i:i + 3]), 1))
    done = [r for r in results if r.done and r.name in known["batch1"]]
    if done:
        ours = sorted({r.name for r in done if r.ours})
        row(("起點", 12), ("", 6), (f"{len({r.name for r in done}) - len(ours)} 個候選從第一批的 DFT 結構開始"
                                  + (f"，{len(ours)} 個從任務包附的開始（標 *）" if ours else ""), 1))
    for key in MODELS:
        if v := next((r.q["versions"] for r in results if r.key == key and r.done), None):
            row(("版本", 12), ("", 6), (f"fairchem-core {v['fairchem']}、torch {v['torch']}，{v['device']}", 1))
            break
    return fine


def table(results, names, known):
    form = (11, -6) + (-7, -6, -4, -6, 4) * 2
    row(("", 11), ("", 6), ("eSEN", -7), ("", 26), ("UMA", -7))
    row(*zip(("", "DFT", *("放鬆後", "降", "虛頻", "頻率", "山口") * 2), form))
    for name in names:
        two, dft = [r for r in results if r.name == name], None
        cells = []
        for r in two:
            if r.done:
                q, dft = r.q, r.q["dft_eV"] if r.what != "reactant" else 0.0
                cells += [f"{q['end']['eV']:.3f}", f"{q['drop_eV']:.3f}", str(q["end"]["n_negative"]),
                          f"{q['end']['lowest_cm'][0]:.0f}",
                          r.letter if q["settled"] else "沒停" if r.what != "reactant" else ""]
            else:
                cells += ["出錯" if r.q else "還沒算", "", "", "", ""]
        mark = "*" if any(r.ours for r in two) and name in known["batch1"] else ""
        row(*zip((name.replace("_reactant", " 反應物") + mark, "" if dft is None else f"{dft:.3f}", *cells), form))


def listed(group):
    return " ".join(r.what for r in sorted(group, key=lambda r: r.what))


def pass_table(grouped):
    form = (10, 4, -7, 14, 25, 1)
    row(*zip(("", "山口", "放鬆後", "DFT 精修後估計", "四根鍵的長度 Å", "哪些候選到這裡"), form))
    for (reaction, key), groups in grouped.items():
        for group in groups:
            hoped = [r.hoped for r in group if r.hoped is not None]
            text = "" if not hoped else f"{min(hoped):.2f}" + (
                f" 到 {max(hoped):.2f}" if f"{min(hoped):.2f}" != f"{max(hoped):.2f}" else "")
            low = group[0].q["end"]
            row(*zip((f"{reaction} {MODELS[key]}", group[0].letter, f"{low['eV']:.3f}", text,
                      " ".join(f"{d:.3f}" for d in low["bonds"]), listed(group)), form))


def remarks(results, grouped, reactions):
    for reaction in reactions:
        both = {}                               # candidate -> its passes on the two models
        for r in results:
            if r.reaction == reaction and r.is_pass:
                both.setdefault(r.what, []).append(r.letter)
        both = {what: letters for what, letters in both.items() if len(letters) == len(MODELS)}
        if both:
            other = [what for what, letters in both.items() if len(set(letters)) > 1]
            print(f"{reaction}：{len(both)} 個候選剩下 {len(set(sum(both.values(), [])))} 個山口，兩個模型"
                  + (f"不一致的有 {'、'.join(other)}" if other else "說的一樣"))
    if any(r.done and r.what == "reactant" for r in results):
        print("想知道從放鬆過的反應物算起是多少，就把能障加上反應物那一列降的量")
    for r in results:
        if r.q.get("error"):
            print(f"{MODELS[r.key]} {r.name} 中途出錯：{r.q['error']}"[:150])
        elif r.done and not r.q["settled"]:
            print(f"{MODELS[r.key]} {r.name} 沒有停穩，受力還有 {r.q['end']['fmax']:.4f} Ha/Å")
        elif r.is_pass and r.q["end"]["n_negative"] != 1:
            print(f"{MODELS[r.key]} {r.name} 放鬆到底還有 {r.q['end']['n_negative']} 個虛頻")
    took = {name: [r.q["seconds"] for r in results if r.key == key and r.done] for key, name in MODELS.items()}
    print("平均一個要算多久：" + "，".join(f"{name} {np.mean(s):.0f} 秒" for name, s in took.items() if s))


def details(r):
    print(f"{MODELS[r.key]} {r.name}：" + ("" if r.done else r.q.get("error") or "還沒算"))
    if not r.done:
        return
    q = r.q
    print(f"  從{q['start_from']}開始" + (f"，DFT 的能障 {q['dft_eV']:.3f} eV" if q["dft_eV"] is not None else ""))
    for word, s in (("放鬆前", q["start"]), ("放鬆後", q["end"])):
        print(f"  {word} {s['eV']:.4f} eV，受力 {s['fmax']:.5f} Ha/Å，虛頻 {s['n_negative']} 個，頻率 "
              + " ".join(f"{v:.0f}" for v in s["lowest_cm"]))
        print("         鍵長 " + "  ".join(f"{bond} {d:.3f}" for bond, d in zip(q["bonds"], s["bonds"])))
    print(f"  降了 {q['drop_eV']:.4f} eV，結構移動 {q['moved_A']:.2f} Å，走了 {'、'.join(map(str, q['steps']))} 步，"
          f"{'停穩了' if q['settled'] else '沒有停穩'}，算了 {q['calls']} 次，{q['seconds']} 秒")


def main() -> int:
    ap = argparse.ArgumentParser(description="看 relax_on_model.py 的結果，說明在檔案開頭")
    ap.add_argument("names", nargs="*", metavar="結構", help="只看這幾個的細節，例如 rxn1_s1")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="結果在哪裡，預設是這個檔案旁邊的 out/")
    a = ap.parse_args()
    known, atoms = read(HERE / "known.json"), read(HERE / "reactions.json")
    everything = sorted((f.stem for f in (HERE / "start").glob("*.xyz")),
                        key=lambda n: (n.split("_")[0], n.endswith("reactant"), n))
    if not known or not everything:
        ap.error("旁邊缺少 known.json 或 start 資料夾。請把這個檔案留在任務包裡執行，結果在別的地方就用 --out 指過去")
    if unknown := [n for n in a.names if n not in everything]:
        ap.error(f"沒有這個結構：{'、'.join(unknown)}。可以用的有：{'、'.join(everything)}")
    results = [Result(key, name, a.out) for name in a.names or everything for key in MODELS]
    if not any(r.q for r in results):
        ap.error("找不到結果。請用 --out 指到 relax_on_model.py 存結果的那個 out 資料夾")
    if a.names:
        for r in results:
            details(r)
        return 0

    left = sum(not r.done for r in results)
    print(f"模型估計核對　{time.strftime('%m-%d %H:%M')}　算完 {len(results) - left} 個，共 {len(results)} 個")
    good = checks(results, known, a.out)
    grouped = {(rx, key): passes([r for r in results if r.key == key and r.reaction == rx], atoms[rx]["symbols"])
               for rx in atoms for key in MODELS}
    for rx in atoms:
        name_passes([grouped[rx, key] for key in MODELS])
    print("\n能量都是 eV，從專案附的反應物算起。頻率是最低的一個，cm-1")
    table(results, everything, known)
    print("\n同一個字母是同一個山口，鏡像也算")
    pass_table(grouped)
    print()
    remarks(results, grouped, atoms)
    print("結論：" + ("有「不符」，請把整個畫面告訴我們" if not good else
                    "環境和我們的相符" + (f"，還有 {left} 個沒算完" if left else "，全部算完了")))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
