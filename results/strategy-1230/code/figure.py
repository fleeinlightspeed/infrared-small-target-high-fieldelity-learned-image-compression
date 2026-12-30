"""Draw the pre-specified matched PSNR contrasts using only verified summaries."""
import argparse
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"E1": "逐步实测奖励", "E2": "逐步整网前向", "E3W": "仅加宽",
          "E3D": "仅混合数据", "E3DW": "混合数据并加宽"}
SETS = {"test": "NUDT-SIRST  ·  历史测试", "ir_test": "IRSTD-1K  ·  测试",
        "si_val": "SIRST  ·  验证"}
INK, SUB, GUIDE = "#112D3C", "#475F71", "#D7E4E7"
ACCENT, NEG = "#007568", "#B14B24"


def bounds(values):
    half = max(max(abs(u["lo"]),abs(u["hi"])) for u in values) * 1.09
    base = 10 ** math.floor(math.log10(max(.0001, half)))
    return max(1, math.ceil(half / base * 2)) * base * .5


def plot(out):
    available = {f.name for f in font_manager.fontManager.ttflist}
    names = ["Noto Sans CJK SC","Source Han Sans SC","Noto Sans CJK JP","Microsoft YaHei","SimHei"]
    font = next((n for n in names if n in available), None)
    if font is None:
        raise RuntimeError("A CJK font such as Noto Sans CJK is required")
    plt.rcParams.update({"font.family":font, "font.size":12, "axes.unicode_minus":True,
                         "svg.fonttype":"path","svg.hashsalt":"ftic-1230"})
    data = {k:json.loads((ROOT / (k+".json")).read_text())["splits"] for k in MODELS
            if (ROOT / (k+".json")).exists()}
    sets = [(s, [(k,v[s]) for k,v in data.items() if s in v]) for s in SETS]
    sets = [(s,items) for s,items in sets if items]
    rows = sum(len(items)+2.6 for _,items in sets)
    h = rows*.421 + 2.10
    fig = plt.figure(figsize=(12.35,h),facecolor="white")
    def label(x,y,text,size=12,color=INK,bold=False,align="left",**kw):
        return fig.text(x,1-y/h,text,ha=align,va="center",color=color,fontsize=size,
                        weight="bold" if bold else "normal",**kw)
    label(.04,.38,"策略改动带来的目标重建增益",21,bold=True)
    label(.04,.86,"增益以 FTIC-L 为基准。点为与同图 M07 的差值，线段为按图配对的 95% 区间。右侧表示改善。",12,SUB)
    for x,t,align in [(.04,"训练条件","left"),(.334,"增益 / dB","right"),(.558,"相对 M07 的变化 / dB","center"),
                      (.96,"差值与 95% 区间 / dB","right")]:
        label(x,1.34,t,11,SUB,True,align)
    y=1.79
    for s,items in sets:
        ref=items[0][1]["ref_metrics"]
        assert all(abs(ref["gain"]-v["ref_metrics"]["gain"])<1e-9 for _,v in items)
        label(.04,y,SETS[s]+"  ·  "+str(ref["images"])+" 图",13,bold=True)
        label(.96,y,"M07   {:+.3f} dB".format(ref["gain"]),12,ACCENT,True,"right")
        y+=.29
        height=.421*len(items)
        ax=fig.add_axes((.372,1-(y+height)/h,.372,height/h))
        half=bounds([v["vs_M07"] for _,v in items])
        ax.set_xlim(-half,half)
        ax.set_ylim(len(items)-.5,-.5)
        ax.set_xticks([-half,-half/2,0,half/2,half],
                      [f"{t:+.3f}".rstrip("0").rstrip(".") if t else "0" for t in (-half,-half/2,0,half/2,half)])
        ax.tick_params(axis="x",length=0,pad=5,colors=SUB,labelsize=9)
        ax.set_yticks([])
        for edge in ax.spines.values():
            edge.set_visible(False)
        for t in (-half,-half/2,half/2,half):
            ax.axvline(t,color=GUIDE,lw=.75,zorder=0)
        ax.axvline(0,color=SUB,lw=1.1,zorder=0)
        for i,(k,v) in enumerate(items):
            cy=y+.421*(i+.5)
            est=v["vs_M07"]
            val,lo,hi=(est[x] for x in ("delta","lo","hi"))
            color=NEG if hi<0 else ACCENT if lo>0 else "#315C77"
            label(.04,cy,k,11,SUB,True)
            label(.113,cy,MODELS[k],11.7,INK)
            label(.334,cy,f"{v['metrics']['gain']:+.3f}",11.7,INK,False,"right")
            ax.plot([lo,hi],[i,i],color=color,lw=2.25,solid_capstyle="round")
            ax.plot([val],[i],marker="o",markersize=8,markeredgewidth=1.1,markeredgecolor="white",color=color)
            label(.96,cy,f"{val:+.3f}   [{lo:+.3f}, {hi:+.3f}]",11.3,color,False,"right")
        y+=height+.805
    label(.04,h-.34,"每组均为单种子、固定末轮。区间反映图像抽样波动，未包含更换训练种子的影响。各数据集的横轴刻度独立。",10.3,SUB)
    for ext in ("png","svg"):
        kw={"metadata":{"Date":None}} if ext=="svg" else {}
        fig.savefig(out.with_suffix("."+ext),dpi=165,**kw)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/"effects")
    plot(**vars(parser.parse_args()))

