"""Tables of the review experiments (E20) from the result JSONs of branch numberline-comma-results.
Usage: python3 make_review_tables.py <repo>/results   (writes sections/tab_review_*.tex)"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

R = Path(sys.argv[1])
OUT = Path(__file__).parent / "sections"
NAMES = {"base": "no-code 300M", "dd_code": "code 300M", "base1b": "no-code 1B", "dd_code1b": "code 1B"}
MODELS = list(NAMES)


def J(p):
    return json.loads((R / p).read_text())


def write(name, body):
    (OUT / f"{name}.tex").write_text(body)


# ---------------------------------------------------------------- non-numeric controls (W8)
c = J("e20/controls.json")
rows = "\n".join(f"{NAMES[m]} & {c[m]['numeral']['abs_rho']:.2f} & {c[m]['matched']['abs_rho']:.2f} & "
                 f"{c[m]['equal']['abs_rho']:.2f} \\\\" for m in MODELS if m in c)
write("tab_review_controls", rf"""\begin{{table}}[t]
\centering\small
\begin{{tabular}}{{@{{}}lccc@{{}}}}
\toprule
Model & numerals & letters, matched & letters, equal \\
\midrule
{rows}
\bottomrule
\end{{tabular}}
\caption{{Non-numeric controls in the copy format: $|\rho|$ between PC1 and band index (layers 5--11, median of three
prompt seeds). Matched letters have the token count of a numeral of their band; equal letters all have two tokens.}}
\label{{tab:review-controls}}
\end{{table}}
""")

# ---------------------------------------------------------------- probe readouts (W6)
p = J("e20/probe.json")
FM = [("eq", r"\texttt{a,b}"), ("eqcsp", r"\texttt{a, b}"), ("eqsemi", r"\texttt{a;b}"), ("prose", "English")]
rows = []
for m in MODELS:
    if m not in p:
        continue
    for ref, lab in (("prose", "prose"), ("mix", "mix"), ("same", "same")):
        cells = " & ".join(f"{p[m][f'{ref}->{f}']['beta']:.2f}" for f, _ in FM)
        rows.append(f"{NAMES[m] if ref == 'prose' else ''} & {lab} & {cells} \\\\")
    rows.append(r"\addlinespace[2pt]")
write("tab_review_probe", rf"""\begin{{table}}[t]
\centering\small
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}llcccc@{{}}}}
\toprule
Model & probe fit on & {' & '.join(l for _, l in FM)} \\
\midrule
{chr(10).join(rows[:-1])}
\bottomrule
\end{{tabular}}
\caption{{$\beta$ of a ridge probe for $\log n$ read out on each test format. The probe is fit on English prompts (prose,
as in the main text), on a mix of the four formats, or on the same format with another prompt seed.}}
\label{{tab:review-probe}}
\end{{table}}
""")

# ---------------------------------------------------------------- next-token test (W1)
nt = J("e20/nexttok.json")
rows = "\n".join(f"{NAMES[m]} & " + " & ".join(f"{nt[m][f]['3']['p_digit']:.2f}" for f in ("eq", "eqsemi", "eqcsp"))
                 + " & " + " & ".join(f"{nt[m][f]['2']['p_digit']:.2f}" for f in ("eq", "eqcsp")) + r" \\"
                 for m in MODELS if m in nt)
write("tab_review_nexttok", rf"""\begin{{table}}[t]
\centering\small
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
& \multicolumn{{3}}{{c}}{{3-digit $n$}} & \multicolumn{{2}}{{c}}{{2-digit $n$}} \\
\cmidrule(lr){{2-4}}\cmidrule(l){{5-6}}
Model & \texttt{{a,b}} & \texttt{{a;b}} & \texttt{{a, b}} & \texttt{{a,b}} & \texttt{{a, b}} \\
\midrule
{rows}
\bottomrule
\end{{tabular}}
\caption{{Probability of another digit right after the queried number (prompt cut before \texttt{{=}}), 200 prompts per cell.
A thousands-group reading of \texttt{{482,350}} predicts the lowest value for joined 3-digit $n$ in models without code only.}}
\label{{tab:review-nexttok}}
\end{{table}}
""")

# ---------------------------------------------------------------- band positions along PC1 (W1)
G = (1, 2, 4, 5, 7, 8)


def profile(npz):
    d = np.load(npz)
    out = []
    for s in (45, 46, 47):
        g, pc = d[f"seed{s}_groups"], d[f"seed{s}_pc_scores"].astype(float)
        per = []
        for layer in range(5, 12):
            m = np.array([pc[layer, g == k, 0].mean() for k in G])
            m = m if m[-1] > m[0] else -m
            per.append((m - m[0]) / (m[-1] - m[0]))
        out.append(np.mean(per, 0))
    return np.median(out, 0)


ARMS = [("control", "control"), ("code_commajoin", r"joined \texttt{a,b}"), ("code_semijoin", r"semicolons \texttt{a;b}"),
        ("code_commasp", r"spaced \texttt{a, b}")]
rows = []
for arm, lab in ARMS:
    ps = [profile(f) for f in sorted(glob.glob(str(R / f"e18/b/{arm}_s[0-4]/eq_t100.npz")))]
    m = np.mean(ps, 0)
    gaps = [m[1] - m[0], m[3] - m[2], m[5] - m[4], m[2] - m[1], m[4] - m[3]]
    rows.append(f"{lab} & {len(ps)} & " + " & ".join(f"{x:.2f}" for x in gaps) + r" \\")
write("tab_review_profile", rf"""\begin{{table}}[t]
\centering\small
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
& & \multicolumn{{3}}{{c}}{{within a length}} & \multicolumn{{2}}{{c}}{{across lengths}} \\
\cmidrule(lr){{3-5}}\cmidrule(l){{6-7}}
Arm (300M) & seeds & 2d & 3d & 4d & 2$\to$3d & 3$\to$4d \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\caption{{Where on the line joined-comma training acts: gaps between the mean PC1 positions of the six bands, with the
line scaled to $[0,1]$ (comma prompt, end of training).}}
\label{{tab:review-profile}}
\end{{table}}
""")
print("ok")

# ---------------------------------------------------------------- format exposure vs. comma (W2, planned in E20)
sys.path[:0] = [str(R.parent), str(R.parent / "src")]
from e16_analysis import robust_beta  # noqa: E402

B = R / "e20/b"
FS = [("eq", r"\texttt{a,b}"), ("eqsemi", r"\texttt{a;b}"), ("eqcsp", r"\texttt{a, b}")]
rb = {(a, s, f): robust_beta(B / f"{a}_s{s}" / f"{f}_t100.npz")["beta"]
      for a in ("control", "code_commajoin", "code_semijoin") for s in range(3) for f, _ in FS}
rows = []
for a, lab in (("code_commajoin", r"joined commas \texttt{f(2,4)}"), ("code_semijoin", r"semicolons \texttt{f(2;4)}")):
    cells = []
    for f, _ in FS:
        e = [rb[(a, s, f)] - rb[("control", s, f)] for s in range(3)]
        cells.append(f"${np.mean(e):+.3f}$ {{\\scriptsize[{min(e):+.2f}, {max(e):+.2f}]}}")
    rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
write("tab_review_w2", rf"""\begin{{table*}}[t]
\centering\small
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}lccc@{{}}}}
\toprule
& \multicolumn{{3}}{{c}}{{test prompt}} \\
\cmidrule(l){{2-4}}
Training arm (300M) & {' & '.join(l for _, l in FS)} \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\caption{{Format exposure or the comma: $\Delta\beta$ vs.\ control on each test prompt, mean over three seeds [range]. The
planned test compares the semicolon arm on \texttt{{a;b}} with the joined-comma arm on \texttt{{a,b}}.}}
\label{{tab:review-w2}}
\end{{table*}}
""")
print("ok w2")

# ---------------------------------------------------------------- without the three-digit bands (review W1)
P3 = J("e20/w1_position.json")
NO3_ARMS = [("code", 3, "", "code as found"), ("code_resample", 2, "", "code, numbers resampled"),
            ("code_commajoin", 5, "", r"joined commas \texttt{a,b}"), ("code_commasp", 5, "", r"spaced commas \texttt{a, b}"),
            ("code_semijoin", 5, "", r"semicolons \texttt{a;b}"), ("code_commajoin", 3, "_1B", r"joined commas, 1B"),
            ("code_commasp", 3, "_1B", r"spaced commas, 1B")]
E18B = R / "e18/b"
rows = []
for arm, n, size, lab in NO3_ARMS:
    d_all, d_no3, d_pos = [], [], []
    for s in range(n):
        a, c = f"e18/{arm}_s{s}{size}/eq_t100", f"e18/control_s{s}{size}/eq_t100"
        d_all.append(robust_beta(E18B / f"{arm}_s{s}{size}/eq_t100.npz")["beta"] - robust_beta(E18B / f"control_s{s}{size}/eq_t100.npz")["beta"])
        d_no3.append(P3[a]["beta_no3"] - P3[c]["beta_no3"])
        d_pos.append(P3[a]["position3"] - P3[c]["position3"])
    rows.append(f"{lab} & {n} & ${np.mean(d_all):+.3f}$ & ${np.mean(d_no3):+.3f}$ & ${np.mean(d_pos):+.3f}$ \\\\")
write("tab_review_no3", rf"""\begin{{table}}[t]
\centering\small
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
& & \multicolumn{{2}}{{c}}{{$\Delta\beta$}} & \\
\cmidrule(lr){{3-4}}
Arm (300M unless noted) & seeds & 6 bands & no 3-digit & $\Delta$position \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\caption{{Effects with and without the three-digit bands (vs.\ control, same seed, comma prompt). Position: where the
3-digit bands sit between the 2-digit (0) and 4-digit (1) bands. Without them, $\beta$ is fit on 2- and 4-digit numbers only
(control $\beta=0.84\pm0.04$ over seeds) and no layout effect remains; resampled numbers still shift the whole line.}}
\label{{tab:review-no3}}
\end{{table}}
""")
print("ok no3")

# ---------------------------------------------------------------- prompt-seed intervals for public models (E21-B)
iv = J("e21/intervals.json")
short = lambda m: m.split("/")[-1].replace("@step69369-seed-default", "").replace("DataDecide-dolma1_7", "DD").replace("base", "DD-no-code-300M").replace("dd_code", "DD-300M")
rows = []
for grp, lab in (("attached", "space attached to the number"), ("separate", "space kept separate")):
    rows.append(rf"\multicolumn{{2}}{{@{{}}l}}{{\emph{{{lab}}}}} \\")
    for r in sorted((r for r in iv if r["group"] == grp), key=lambda r: r["model"].lower()):
        rows.append(f"{short(r['model'])} & ${r['gap']:+.3f}$ [{r['lo']:+.3f}, {r['hi']:+.3f}] \\\\")
write("tab_review_intervals", rf"""\begin{{table}}[t]
\centering\small
\begin{{tabular}}{{@{{}}ll@{{}}}}
\toprule
Model & gap (\texttt{{a, b}} $-$ \texttt{{a,b}}) [95\% CI] \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\caption{{Fixed-direction $\beta$ gap between spaced and joined prompts over five prompt seeds (positive: joined more
compressed). Qwen2.5-14B, Qwen2.5-72B and Llama-3.1-70B could not be rerun.}}
\label{{tab:review-intervals}}
\end{{table}}
""")
print("ok intervals")
