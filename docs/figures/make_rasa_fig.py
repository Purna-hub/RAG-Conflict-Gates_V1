"""Figure 1 (v4): RASA as a two-row flow, legible at text width. Usage: python docs/figures/make_rasa_fig.py"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(7.4, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 47); ax.axis("off")
W, H = 20.5, 13.5


def box(x, y, title, body, col, w=W, h=H):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=col, ec="#333333", lw=0.9))
    ax.text(x + w / 2, y + h - 2.4, title, ha="center", va="center", fontweight="bold", fontsize=8.6)
    ax.text(x + w / 2, y + (h - 3.6) / 2, body, ha="center", va="center", fontsize=7.4, linespacing=1.3)


def arrow(a, b, label=None, off=(0, 1.2)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, lw=1.0, color="#333333"))
    if label:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], label, ha="center", fontsize=7, color="#333333")


y1, y2 = 28, 3
box(0.5, y1, "Inputs", "question $q$\nevidence set $E$\n($k=4$ passages)", "#DCE9F5", w=14)
box(18, y1, "1  Relation schema", "$q\\rightarrow$ relation $r$, subject $s$\nanswer type $\\tau(r)$\ncue words $K(r)$", "#F6E3C6", w=24)
box(45.5, y1, "2  Passage selection", "passages $A, B$ with the\nhighest subject coverage\n(ties broken by BM25)", "#E8E8E8", w=24)
box(73, y1, "3  Typed candidates", "$C_r(A)$, $C_r(B)$: top-2\nspans of type $\\tau(r)$,\nranked by cue proximity", "#E4F1DF", w=25.5)
box(68, y2, "4  Cross-passage support", "$\\sigma(c,p')=1$ if $c$ occurs in $p'$,\nelse $0.8\\,$[last token]$+0.2\\,$[share];\n$\\delta_{A\\to B}$ = least-supported in $C_r(A)$", "#C9E6C0", w=30.5)
box(36, y2, "5  Conflict score", "$s=\\min(\\mathrm{cov}_A,\\mathrm{cov}_B)$\n$\\times(1-\\mathrm{mean}_d\\,\\delta_d)$\n(0.25 if no candidates)", "#EADCF2", w=25)
box(4, y2, "Decision", "$s\\geq\\theta$: flag conflict\nand abstain;\notherwise answer", "#FFFFFF", w=22)
arrow((15.3, y1 + H / 2), (17.6, y1 + H / 2))
arrow((42.8, y1 + H / 2), (45.1, y1 + H / 2))
arrow((70.3, y1 + H / 2), (72.6, y1 + H / 2))
arrow((85.75, y1 - 0.6), (85.75, y2 + H + 0.6))
arrow((67.6, y2 + H / 2), (61.8, y2 + H / 2))
arrow((35.6, y2 + H / 2), (26.8, y2 + H / 2), "$\\theta$", (0, 1.4))
ax.annotate("", xy=(52, y2 + H + 0.6), xytext=(57.5, y1 - 0.6),
            arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#777777", ls="--"))
ax.text(57.8, (y1 + y2 + H) / 2 + 0.3, "subject coverage", fontsize=7, color="#555555", ha="left")
ax.annotate("", xy=(80, y1 + H + 0.6), xytext=(30, y1 + H + 0.6),
            arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#777777", ls="--", connectionstyle="arc3,rad=-0.06"))
ax.text(55, 45.6, "answer type and cue words", fontsize=7, color="#555555", ha="center")
fig.savefig("docs/figures/rasa.pdf", bbox_inches="tight", pad_inches=0.01); fig.savefig("docs/figures/rasa.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
