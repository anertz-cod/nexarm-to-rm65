# -*- coding: utf-8 -*-
"""
生成《为什么当前 Revo 2 灵巧手拧瓶盖很困难》实证汇报 PPTX。
严格使用已核实的 8 篇国际前沿真机论文数据与本实验室实测结果，语言通俗直观。
"""

import os
import sys
from pathlib import Path

BASE_DIR = Path(r"E:\rm65\digital_twin\bottle_grasp")
CHART_DIR = BASE_DIR / "ppt_charts"
CLEAN_ASSET_DIR = CHART_DIR / "assets_clean"
MPL_CACHE_DIR = CHART_DIR / ".mplconfig"
OUT_PPTX = BASE_DIR / "为什么当前Revo2灵巧手拧瓶盖很困难_实证汇报.pptx"

CHART_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_ASSET_DIR.mkdir(parents=True, exist_ok=True)
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(MPL_CACHE_DIR)

import numpy as np
from PIL import Image, ImageOps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from pptx.oxml import parse_xml

# ---------------------------------------------------------------------------
# 全局样式配置
# ---------------------------------------------------------------------------
FONT_CN = "Microsoft YaHei"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"

# 调色板（专业咨询 / 现代学术风）
C_NAVY = RGBColor(0x0F, 0x17, 0x2A)       # #0F172A 深海藏青（封面/主标题）
C_NAVY_CARD = RGBColor(0x1E, 0x29, 0x3B)  # #1E293B 深色卡片
C_NAVY_BORDER = RGBColor(0x33, 0x41, 0x55)# #334155 深色边框
C_BG = RGBColor(0xF8, 0xFA, 0xFC)         # #F8FAFC 暖白浅灰底
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_TEXT = RGBColor(0x0F, 0x17, 0x2A)       # 主文字
C_BODY = RGBColor(0x33, 0x41, 0x55)       # 正文深灰
C_MUTED = RGBColor(0x64, 0x74, 0x8B)      # 辅助灰
C_BORDER = RGBColor(0xE2, 0xE8, 0xF0)     # 细边框
C_SLATE_LT = RGBColor(0xF1, 0xF5, 0xF9)   # 浅灰背景

C_BLUE = RGBColor(0x25, 0x63, 0xEB)       # 主强调蓝
C_BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)
C_BLUE_BD = RGBColor(0xBF, 0xDB, 0xFE)

C_RED = RGBColor(0xDC, 0x26, 0x26)        # 警示/短板红
C_RED_BG = RGBColor(0xFE, 0xF2, 0xF2)
C_RED_BD = RGBColor(0xFE, 0xCA, 0xCA)

C_GREEN = RGBColor(0x05, 0x96, 0x69)      # 方案/成功绿
C_GREEN_BG = RGBColor(0xEC, 0xFD, 0xF5)
C_GREEN_BD = RGBColor(0xA7, 0xF3, 0xD0)
C_GREEN_DK = RGBColor(0x06, 0x4E, 0x3B)

C_AMBER = RGBColor(0xD9, 0x77, 0x06)      # 提醒/中等橙
C_AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)
C_AMBER_BD = RGBColor(0xFD, 0xE6, 0x8A)

HEX_NAVY = "#0F172A"
HEX_BODY = "#334155"
HEX_MUTED = "#64748B"
HEX_GRID = "#E2E8F0"
HEX_BLUE = "#2563EB"
HEX_BLUE_LT = "#60A5FA"
HEX_RED = "#DC2626"
HEX_RED_LT = "#F87171"
HEX_GREEN = "#059669"
HEX_TEAL = "#0D9488"
HEX_AMBER = "#D97706"
HEX_AMBER_LT = "#F59E0B"

# ---------------------------------------------------------------------------
# 图片素材查找与预处理
# ---------------------------------------------------------------------------
def resolve_asset(candidates):
    for p in candidates:
        path = Path(p)
        try:
            if path.exists():
                return path
        except OSError:
            continue
    raise FileNotFoundError(f"找不到素材图片: {candidates}")


def prepare_photos():
    """读取只读实拍照片并生成裁剪干净、方向正确的展示版本。"""
    bottle_src = resolve_asset([
        CHART_DIR / "assets" / "user_bottle.jpg",
        r"C:\Users\user\.gemini\antigravity\brain\7bf7121c-fef8-422e-9ec9-0a0c938903f8\.user_uploaded\media_1798372063432_ce65a990.jpg",
    ])
    franka_src = resolve_asset([
        CHART_DIR / "assets" / "franka_hand.png",
        r"C:\Users\user\.gemini\antigravity\brain\7bf7121c-fef8-422e-9ec9-0a0c938903f8\franka_hand.png",
    ])
    inspire_src = resolve_asset([
        CHART_DIR / "assets" / "inspire_eg2_4c.jpg",
        r"C:\Users\user\.gemini\antigravity\brain\7bf7121c-fef8-422e-9ec9-0a0c938903f8\inspire_eg2_4c.jpg",
    ])

    # 1. 水瓶实拍图：纠正 EXIF 方向并适度压缩便于嵌入
    bottle_out = CLEAN_ASSET_DIR / "user_bottle_clean.jpg"
    with Image.open(bottle_src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1200, 1600), Image.Resampling.LANCZOS)
        im.save(bottle_out, quality=92)

    # 2. Franka 两指夹爪：裁掉过宽白边，留 8% 均匀留白让主体更清晰
    franka_out = CLEAN_ASSET_DIR / "franka_hand_clean.png"
    with Image.open(franka_src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        arr = np.array(im)
        mask = (arr < 245).any(axis=2)
        ys, xs = np.where(mask)
        if len(xs) > 0 and len(ys) > 0:
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            pad_x = int((x1 - x0) * 0.08)
            pad_y = int((y1 - y0) * 0.10)
            crop = im.crop((
                max(0, x0 - pad_x),
                max(0, y0 - pad_y),
                min(im.width, x1 + pad_x),
                min(im.height, y1 + pad_y),
            ))
        else:
            crop = im
        crop.save(franka_out)

    # 3. 因时两指平行电爪：方向校正并保持原图完整性
    inspire_out = CLEAN_ASSET_DIR / "inspire_eg2_4c_clean.jpg"
    with Image.open(inspire_src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1800, 900), Image.Resampling.LANCZOS)
        im.save(inspire_out, quality=92)

    return {
        "bottle": bottle_out,
        "franka": franka_out,
        "inspire": inspire_out,
    }


# ---------------------------------------------------------------------------
# Matplotlib 高清图表生成（280 DPI，中文无乱码，零重叠）
# ---------------------------------------------------------------------------
def build_chart1_tactile():
    """Slide 4 图表：3 组独立实证——缺少触觉/力反馈导致成功率雪崩。"""
    out = CHART_DIR / "chart1_tactile_ablation.png"
    fig, axes = plt.subplots(1, 3, figsize=(7.65, 4.95), dpi=280, gridspec_kw={"width_ratios": [1.05, 1.15, 0.95]})
    fig.patch.set_facecolor("white")

    panels = [
        {
            "title": "A. 接触点被手指遮挡\nEgo2Contact (2026) · 拔笔帽",
            "labels": ["无触觉", "看画面\n硬猜触觉", "有真实\n触觉"],
            "values": [0.0, 1.0, 95.0],
            "colors": [HEX_RED, HEX_AMBER, HEX_GREEN],
            "badge": "有触觉暴涨 +95%",
            "badge_color": HEX_GREEN,
            "note": "视线一挡，视觉全失效",
        },
        {
            "title": "B. 同款无触觉 Revo 2\nAgenticTactileVLA · 仅抓杯盖",
            "labels": ["纯看画面\n(大模型)", "硬夹到\n卡死", "加电机电流\n监测器"],
            "values": [46.7, 53.3, 66.7],
            "colors": [HEX_RED, HEX_AMBER, HEX_BLUE],
            "badge": "靠电流补救 +20%",
            "badge_color": HEX_BLUE,
            "note": "未做拧盖，仅静态抓起",
        },
        {
            "title": "C. 同样无腕镜无触觉\nFILIC (2025) · 拧紧瓶盖",
            "labels": ["只按位置\n硬拧", "每秒2000次\n柔顺力控"],
            "values": [26.6, 80.0],
            "colors": [HEX_RED, HEX_GREEN],
            "badge": "高频力控 +53.4%",
            "badge_color": HEX_GREEN,
            "note": "两指夹爪 + 30条数据",
        },
    ]

    for ax, p in zip(axes, panels):
        x = np.arange(len(p["labels"]))
        bars = ax.bar(x, p["values"], width=0.56, color=p["colors"], edgecolor="none", zorder=3)
        ax.set_ylim(0, 118)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.5, color=HEX_MUTED)
        ax.set_xticks(x)
        ax.set_xticklabels(p["labels"], fontsize=8.8, color=HEX_NAVY, fontweight="bold")
        ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color=HEX_GRID, zorder=0)
        ax.set_axisbelow(True)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#94A3B8")
        ax.tick_params(axis="x", length=0, pad=6)
        ax.tick_params(axis="y", length=3, color="#CBD5E1")

        ax.set_title(p["title"], fontsize=9.8, fontweight="bold", color=HEX_NAVY, pad=12, linespacing=1.35)

        for bar, v in zip(bars, p["values"]):
            lbl = f"{v:.0f}%" if abs(v - round(v)) < 0.05 else f"{v:.1f}%"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 2.6,
                lbl,
                ha="center",
                va="bottom",
                fontsize=10.5,
                fontweight="bold",
                color=HEX_NAVY,
            )

        # 顶部结论胶囊标签
        ax.text(
            0.5, 0.93, p["badge"],
            transform=ax.transAxes,
            ha="center", va="center",
            fontsize=8.5, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.32", facecolor=p["badge_color"], edgecolor="none"),
        )
        ax.set_xlabel(p["note"], fontsize=8.2, color=HEX_MUTED, labelpad=7)

    fig.suptitle(
        "三组独立真机/遮挡对照实验：没有触觉与力反馈，成功率集体断崖",
        fontsize=12.0, fontweight="bold", color=HEX_NAVY, y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.93], w_pad=1.5)
    fig.savefig(out, dpi=280, facecolor="white")
    plt.close(fig)
    return out


def build_chart2_dexterous():
    """Slide 7 图表：全网 Revo 2 与多指灵巧手真实成绩单（区分真拧盖 vs 仅取盖）。"""
    out = CHART_DIR / "chart2_dexterous_benchmark.png"
    fig, ax = plt.subplots(figsize=(8.6, 5.15), dpi=280)
    fig.patch.set_facecolor("white")

    # 从下到上排列（组二在下方，组一在上方，留足组标题独立行避免任何遮挡）
    items = [
        # --- 组二：仅拿起 / 取走瓶盖（不拧螺纹） y=0..5 ---
        ("TouchScale (2026)\nRevo 2+880点手套 · 无500h预训练", 40.0, HEX_AMBER_LT, "仅50条真机 · 测20次", "pick"),
        ("AgenticTactileVLA (2026)\n无触觉 Revo 2 · 纯视觉大模型", 46.7, "#EA580C", "7/15 · 仅静态抓杯盖", "pick"),
        ("Ego2Contact (2026)\nRevo 2+880点手套 · 无触觉标注", 50.0, HEX_AMBER_LT, "测10次 · 取盖不拧", "pick"),
        ("AgenticTactileVLA (2026)\n无触觉 Revo 2 · +电流监测", 66.7, HEX_AMBER, "10/15 · 抓瓶身可达93.3%", "pick"),
        ("TouchScale (2026)\nRevo 2+880点手套 · +500h触觉", 70.0, HEX_AMBER, "8.7万条预训练+50条真机", "pick"),
        ("Ego2Contact (2026)\nRevo 2+880点手套 · 有触觉标注", 70.0, HEX_AMBER, "12.3万帧视触觉 · 执行仍戴手套", "pick"),
        # 独立分组标签行 y=6（组二抬头）与分隔线 y=6.7
        ("", np.nan, "none", "", "gap_pick_hdr"),
        # --- 组一：真正拧瓶盖（需克服螺纹阻力） y=7..11 ---
        ("RoboTacDex (2026)\n双触觉版 Revo 2 · 扩散算法", 20.0, HEX_RED, "2/10 · 200条拧盖数据", "unscrew"),
        ("RoboTacDex (2026)\n双触觉版 Revo 2 · ACT算法", 30.0, HEX_RED, "3/10 · 200条拧盖数据", "unscrew"),
        ("DexCap (2024)\n16电机高配手 · 仅人类动捕", 30.0, HEX_BLUE_LT, "约30分钟人类动捕 · 无触觉", "unscrew"),
        ("RoboTacDex (2026)\n双触觉版 Revo 2 · 预训练大模型", 60.0, HEX_BLUE, "6/10 · 6000条底库+200条", "unscrew"),
        ("DexCap (2024)\n16电机高配手 · +30条人工纠偏", 65.0, HEX_BLUE, "仅开盖环节（端到端全程仅25%）", "unscrew"),
    ]

    for i, (label, val, color, note, kind) in enumerate(items):
        if kind.startswith("gap"):
            continue
        ax.barh(i, val, height=0.66, color=color, edgecolor="none", zorder=3)
        val_txt = f"{val:.1f}%" if abs(val - round(val)) > 0.05 else f"{val:.0f}%"
        ax.text(val + 1.4, i, val_txt, va="center", ha="left", fontsize=9.6, fontweight="bold", color=HEX_NAVY)
        note_gap = 13.8 if "." in val_txt else 10.6
        ax.text(val + note_gap, i, f"({note})", va="center", ha="left", fontsize=7.9, color=HEX_BODY)

    # 独立行放置组分隔线与组标题，绝不压到任何条形文字
    ax.axhline(6.48, color="#CBD5E1", linestyle="-", linewidth=1.1, zorder=2)
    ax.text(1.5, 11.98, "【真拧瓶盖（高难度 · 需转螺纹）】", ha="left", va="center",
            fontsize=8.9, fontweight="bold", color=HEX_BLUE,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#BFDBFE", linewidth=0.8))
    ax.text(1.5, 5.98, "【仅拿起 / 取走瓶盖（未拧螺纹，难度低一档）】", ha="left", va="center",
            fontsize=8.9, fontweight="bold", color=HEX_AMBER,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFBEB", edgecolor="#FDE68A", linewidth=0.8))

    # 50% 参考线与清爽顶部标签
    ax.axvline(50, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=1)
    ax.text(51.4, 11.98, "50% 及格线", fontsize=8.0, color=HEX_MUTED, va="center", ha="left")

    ax.set_yticks([i for i, it in enumerate(items) if not it[4].startswith("gap")])
    ax.set_yticklabels([it[0] for it in items if not it[4].startswith("gap")], fontsize=8.0, color=HEX_NAVY, linespacing=1.16)
    ax.set_xlim(0, 128)
    ax.set_ylim(-0.75, 12.65)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=8.5, color=HEX_MUTED)
    ax.xaxis.grid(True, linestyle=":", linewidth=0.7, color=HEX_GRID, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(axis="y", length=0, pad=5)

    # 图例色块
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=HEX_RED, label="触觉版 Revo 2 传统算法真拧盖（仅 20%~30%）"),
        Patch(facecolor=HEX_BLUE, label="大模型 / 高配手真拧盖"),
        Patch(facecolor=HEX_AMBER, label="仅静态抓盖 / 取走松盖（未拧螺纹）"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.48, 1.09),
              ncol=3, frameon=False, fontsize=8.0, handlelength=1.1, columnspacing=1.0)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out, dpi=280, facecolor="white")
    plt.close(fig)
    return out


def build_chart3_revo2_vs_gripper():
    """Slide 8 图表：顶配触觉 Revo 2 vs 两指平行夹爪（成功率与数据量对比）。"""
    out = CHART_DIR / "chart3_revo2_vs_gripper.png"
    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=280)
    fig.patch.set_facecolor("white")

    rows = [
        ("触觉版 Revo 2 · ACT\n(RoboTacDex 2026)", 30.0, HEX_RED, "需 200 条 + 双触觉手 + 4相机"),
        ("两指夹爪 · 纯视觉拧多圈\n(Hybrid IL 2025)", 38.0, HEX_AMBER, "8/21 · 纯看图分不清圈数"),
        ("两指夹爪 · ACT 拧水瓶盖\n(InterACT 2024)", 60.0, HEX_BLUE, "仅 50 条（数据少 4 倍！）"),
        ("两指夹爪 · InterACT 拧水瓶盖\n(InterACT 2024)", 62.0, HEX_BLUE, "仅 50 条（碰盖率达 88%）"),
        ("两指夹爪 · 对准+固定拧程序\n(Hybrid IL 2025)", 67.0, HEX_TEAL, "14/21 · 对准后拧开率 100%"),
        ("两指夹爪 · 2000次/秒力控\n(FILIC 2025 · 拧紧瓶盖)", 80.0, HEX_GREEN, "仅 30 条 · 同为无腕镜无触觉"),
        ("两指夹爪 · 开调料杯盖\n(ACT / ALOHA 2023)", 84.0, HEX_GREEN, "仅 50 条（采集仅 10 分钟）"),
    ]

    # 让最高成功率排在最下方还是最上方？把 Revo 2 放最上方作鲜明对比标杆！
    rows_plot = list(reversed(rows))
    y = np.arange(len(rows_plot))
    vals = [r[1] for r in rows_plot]
    cols = [r[2] for r in rows_plot]

    bars = ax.barh(y, vals, height=0.60, color=cols, edgecolor="none", zorder=3)
    for bar, (_, val, _, note) in zip(bars, rows_plot):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.0f}%",
                va="center", ha="left", fontsize=10.3, fontweight="bold", color=HEX_NAVY)
        ax.text(val + 11.2, bar.get_y() + bar.get_height() / 2, note,
                va="center", ha="left", fontsize=8.1, color=HEX_BODY)

    # 顶部的 Revo 2 标杆与两指夹爪之间的鲜明对比标注
    top_y = len(rows_plot) - 1
    ax.axhspan(top_y - 0.44, top_y + 0.44, color="#FEF2F2", alpha=0.65, zorder=1)
    ax.axhline(top_y - 0.50, color="#FCA5A5", linestyle="--", linewidth=1.1, zorder=2)

    # 标注框放到右上角大片留白区，箭头直指 60% 行右侧留白，彻底避免穿过任何文字
    ax.annotate(
        "同为 ACT 算法：\n两指夹爪数据少 4 倍\n成功率反而翻倍！",
        xy=(112.0, 4.22), xytext=(116.5, 5.58),
        fontsize=8.3, fontweight="bold", color=HEX_BLUE,
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=HEX_BLUE, lw=1.5, connectionstyle="arc3,rad=-0.12"),
        zorder=5,
    )

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows_plot], fontsize=8.5, color=HEX_NAVY, fontweight="bold", linespacing=1.2)
    ax.set_xlim(0, 144)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=8.8, color=HEX_MUTED)
    ax.xaxis.grid(True, linestyle=":", linewidth=0.7, color=HEX_GRID, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(axis="y", length=0, pad=6)

    ax.set_title(
        "顶配触觉 Revo 2（红条）vs 两指平行夹爪（蓝/绿条）：真实拧盖与开盖成功率",
        fontsize=10.8, fontweight="bold", color=HEX_NAVY, pad=12,
    )
    plt.tight_layout()
    fig.savefig(out, dpi=280, facecolor="white")
    plt.close(fig)
    return out


def build_chart4_body_vs_cap():
    """Slide 10 嵌入式微型柱状图：同款无触觉 Revo 2 抓瓶盖 vs 抓瓶身实证对比。"""
    out = CHART_DIR / "chart4_body_vs_cap.png"
    fig, ax = plt.subplots(figsize=(3.85, 2.15), dpi=280)
    fig.patch.set_facecolor("white")

    cats = ["静态抓杯盖\n(不拧螺纹)", "抓取整只\n酱油瓶身"]
    pure_vis = [46.7, 73.3]
    with_curr = [66.7, 93.3]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, pure_vis, width=w, color="#94A3B8", label="纯视觉大模型", zorder=3)
    b2 = ax.bar(x + w / 2, with_curr, width=w, color=HEX_GREEN, label="+电机电流监测", zorder=3)

    for bars in [b1, b2]:
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=HEX_NAVY)

    ax.set_ylim(0, 114)
    ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(["0%", "50%", "100%"], fontsize=7.8, color=HEX_MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5, fontweight="bold", color=HEX_NAVY)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color=HEX_GRID, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(axis="x", length=0, pad=4)

    ax.set_title("同款无触觉 Revo 2 实测 (AgenticTactileVLA)", fontsize=8.8, fontweight="bold", color=HEX_NAVY, pad=6)
    ax.legend(loc="upper left", frameon=False, fontsize=7.4, handlelength=1.0)

    plt.tight_layout(pad=0.5)
    fig.savefig(out, dpi=280, facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# python-pptx 排版工具集
# ---------------------------------------------------------------------------
def set_slide_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def set_cell_margins(cell, left=0.08, right=0.08, top=0.05, bottom=0.05):
    cell.margin_left = Inches(left)
    cell.margin_right = Inches(right)
    cell.margin_top = Inches(top)
    cell.margin_bottom = Inches(bottom)


def set_cell_borders(cell, color_hex="E2E8F0", width_pt=0.75):
    tcPr = cell._tc.get_or_add_tcPr()
    w_emu = str(int(width_pt * 12700))
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        existing = tcPr.find(qn(f"a:{edge}"))
        if existing is not None:
            tcPr.remove(existing)
        ln = parse_xml(
            f'<a:{edge} xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" w="{w_emu}" cap="flat" cmpd="sng" algn="ctr">'
            f'<a:solidFill><a:srgbClr val="{color_hex}"/></a:solidFill>'
            f'</a:{edge}>'
        )
        tcPr.append(ln)


def add_rect(slide, x, y, w, h, fill_color, border_color=None, border_pt=1.0, rounded=False, radius=0.04):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        try:
            shp.adjustments[0] = radius
        except Exception:
            pass
    if fill_color is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_color
    else:
        shp.fill.background()
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_textbox(slide, x, y, w, h, text="", font_size=13, bold=False, color=C_TEXT,
                align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.22):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = text
        r.font.name = FONT_CN
        r.font.size = Pt(font_size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def add_rich_paragraphs(tf, paragraphs_spec, default_size=12.5, default_color=C_BODY, line_spacing=1.24):
    """
    paragraphs_spec: list of dicts:
      {
        "runs": [(text, bold, color_or_None, size_or_None), ...],
        "space_after": 5,
        "align": PP_ALIGN.LEFT,
        "line_spacing": 1.24,
      }
    """
    tf.word_wrap = True
    for idx, spec in enumerate(paragraphs_spec):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = spec.get("align", PP_ALIGN.LEFT)
        p.line_spacing = spec.get("line_spacing", line_spacing)
        p.space_after = Pt(spec.get("space_after", 4))
        p.space_before = Pt(spec.get("space_before", 0))
        for run_tuple in spec["runs"]:
            txt = run_tuple[0]
            b = run_tuple[1] if len(run_tuple) > 1 else False
            col = run_tuple[2] if len(run_tuple) > 2 and run_tuple[2] is not None else default_color
            sz = run_tuple[3] if len(run_tuple) > 3 and run_tuple[3] is not None else default_size
            r = p.add_run()
            r.text = txt
            r.font.name = FONT_CN
            r.font.size = Pt(sz)
            r.font.bold = b
            r.font.color.rgb = col


def add_pill(slide, x, y, w, h, text, text_color, bg_color, border_color=None, font_size=9.5):
    shp = add_rect(slide, x, y, w, h, bg_color, border_color=border_color, border_pt=0.8, rounded=True, radius=0.45)
    tf = shp.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT_CN
    r.font.size = Pt(font_size)
    r.font.bold = True
    r.font.color.rgb = text_color
    return shp


def add_picture_fit(slide, img_path, box_x, box_y, box_w, box_h):
    """按原图真实宽高比等比缩放居中放入指定矩形框，绝不拉伸变形。"""
    with Image.open(img_path) as im:
        iw, ih = im.size
    img_ratio = iw / ih
    box_ratio = box_w / box_h
    if img_ratio > box_ratio:
        w = box_w
        h = box_w / img_ratio
        x = box_x
        y = box_y + (box_h - h) / 2
    else:
        h = box_h
        w = box_h * img_ratio
        x = box_x + (box_w - w) / 2
        y = box_y
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_header_footer(slide, page_num, total_pages, section_tag, title, takeaway,
                      accent_color=C_BLUE, tag_bg=C_BLUE_BG, tag_bd=C_BLUE_BD,
                      source_note="数据来源：8 篇国际前沿真机论文公开数据 + 本实验室 RM65/Revo 2 实测"):
    set_slide_bg(slide, C_BG)
    # 顶部细彩条
    add_rect(slide, 0, 0, 13.333, 0.07, accent_color)
    # 章节胶囊
    add_pill(slide, 0.55, 0.18, 2.05, 0.27, section_tag, accent_color, tag_bg, tag_bd, font_size=9.5)
    # 主标题
    add_textbox(slide, 0.55, 0.48, 12.23, 0.46, title, font_size=23, bold=True, color=C_NAVY)
    # 一句话核心结论条
    add_rect(slide, 0.55, 0.98, 12.23, 0.37, C_WHITE, border_color=C_BORDER, border_pt=0.8, rounded=True, radius=0.14)
    add_rect(slide, 0.55, 0.98, 0.08, 0.37, accent_color)
    add_textbox(slide, 0.72, 1.00, 11.98, 0.33, takeaway, font_size=12.0, bold=False, color=C_BODY, valign=MSO_ANCHOR.MIDDLE)

    # 页脚分割线与页码
    add_rect(slide, 0.55, 7.04, 12.23, 0.012, C_BORDER)
    add_textbox(slide, 0.55, 7.09, 10.6, 0.28, source_note, font_size=8.8, color=C_MUTED)
    add_textbox(slide, 11.78, 7.09, 1.00, 0.28, f"{page_num:02d} / {total_pages:02d}",
                font_size=9.5, bold=True, color=C_MUTED, align=PP_ALIGN.RIGHT)


# ---------------------------------------------------------------------------
# 11 页幻灯片逐页构建
# ---------------------------------------------------------------------------
def build_presentation():
    photos = prepare_photos()
    c1 = build_chart1_tactile()
    c2 = build_chart2_dexterous()
    c3 = build_chart3_revo2_vs_gripper()
    c4 = build_chart4_body_vs_cap()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]
    TOTAL = 11

    # =========================================================================
    # SLIDE 1: 封面 (深海藏青高质感执行摘要风格)
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, C_NAVY)
    # 装饰几何块（右侧深色侧栏与光带）
    add_rect(s1, 0, 0, 13.333, 0.09, C_BLUE)
    add_rect(s1, 9.25, 0.09, 4.083, 7.41, RGBColor(0x13, 0x1F, 0x38))
    add_rect(s1, 9.25, 0.09, 0.03, 7.41, C_NAVY_BORDER)

    # 左侧主内容区
    add_pill(s1, 0.72, 0.72, 4.65, 0.36, "技术可行性实证汇报 · RM65 + Revo 2 基础版（左手）",
             RGBColor(0x93, 0xC5, 0xFD), C_NAVY_CARD, RGBColor(0x1D, 0x4E, 0xD8), font_size=10.5)

    tb_title = add_textbox(s1, 0.72, 1.35, 8.20, 1.70)
    add_rich_paragraphs(tb_title.text_frame, [
        {"runs": [("为什么用当前的 Revo 2 灵巧手", True, C_WHITE, 33)], "space_after": 6, "line_spacing": 1.15},
        {"runs": [("“拧瓶盖”会非常困难？", True, RGBColor(0x60, 0xA5, 0xFA), 36)], "space_after": 0, "line_spacing": 1.15},
    ])

    add_textbox(
        s1, 0.72, 3.12, 8.15, 0.65,
        "基于 8 篇国际前沿真机论文实证数据与本实验室真机测试的通俗拆解",
        font_size=15.5, bold=False, color=RGBColor(0xCB, 0xD5, 0xE1),
    )

    # 核心一句话结论卡片
    add_rect(s1, 0.72, 3.98, 8.05, 1.92, C_NAVY_CARD, border_color=C_NAVY_BORDER, border_pt=1.0, rounded=True, radius=0.06)
    add_rect(s1, 0.72, 3.98, 0.11, 1.92, C_RED)
    tb_verdict = add_textbox(s1, 0.98, 4.12, 7.62, 1.66)
    add_rich_paragraphs(tb_verdict.text_frame, [
        {"runs": [("核心一句话结论", True, RGBColor(0xFC, 0xA5, 0xA5), 12.5)], "space_after": 6},
        {"runs": [
            ("拧瓶盖不是“多采点数据、多调调参数就能稳”的小问题。", True, C_WHITE, 13.5),
            ("哪怕给 Revo 2 装满触觉传感器、配齐 4 个镜头并采集 200 条数据，常用算法真机拧盖也只有 ", False, RGBColor(0xE2, 0xE8, 0xF0), 13.0),
            ("30%", True, RGBColor(0xF8, 0x71, 0x71), 14.5),
            (" 成功率；我们当前", False, RGBColor(0xE2, 0xE8, 0xF0), 13.0),
            ("「无触觉 + 无手腕镜头 + 光滑硬指尖 + 慢速传令」", True, RGBColor(0xFD, 0xE6, 0x8A), 13.0),
            ("的硬件组合，客观上触及了物理天花板。", False, RGBColor(0xE2, 0xE8, 0xF0), 13.0),
        ], "space_after": 0, "line_spacing": 1.35},
    ])

    # 右侧 3 张概要数字卡
    cover_cards = [
        ("8 篇", "国际前沿真机论文实证", "涵盖 Revo 2 触觉版/无触觉版、高配五指手与两指平行夹爪的真实测试成绩", C_BLUE),
        ("3 大", "硬件与物理核心难关", "缺“皮肤触觉”盲拧、硬指尖与大拇指结构短板、无腕镜遮挡且指令反应太慢", C_RED),
        ("3 条", "务实可落地的破局路线", "优先转向抓整只瓶身（同款手可达 93.3%），或低成本改造 / 对症换爪", C_GREEN),
    ]
    for idx, (num, head, desc, col) in enumerate(cover_cards):
        cy = 1.05 + idx * 1.90
        add_rect(s1, 9.62, cy, 3.22, 1.65, C_NAVY_CARD, border_color=C_NAVY_BORDER, border_pt=1.0, rounded=True, radius=0.07)
        add_rect(s1, 9.62, cy, 3.22, 0.08, col)
        add_textbox(s1, 9.82, cy + 0.16, 1.25, 0.55, num, font_size=26, bold=True, color=col)
        add_textbox(s1, 9.82, cy + 0.68, 2.85, 0.30, head, font_size=12.5, bold=True, color=C_WHITE)
        add_textbox(s1, 9.82, cy + 0.99, 2.85, 0.58, desc, font_size=10.2, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.22)

    # 封面页脚
    add_rect(s1, 0.72, 6.62, 8.05, 0.012, C_NAVY_BORDER)
    add_textbox(
        s1, 0.72, 6.74, 8.20, 0.42,
        "汇报配置基准：RM65 机械臂 + BrainCo Revo 2 基础版（无触觉左手）+ 双外置 Astra Pro 相机　｜　2026 年项目实证复盘",
        font_size=10.5, color=RGBColor(0x94, 0xA3, 0xB8),
    )

    # =========================================================================
    # SLIDE 2: 一页看懂：4 组最直观的铁证数据
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s2, 2, TOTAL,
        section_tag="01 · 核心结论",
        title="一页看懂：国际前沿论文给出的 4 组“大实话”数据",
        takeaway="拧瓶盖成功率低不是“代码没调好”——下面 4 组公开发表的真机实验数字，直接划清了当前硬件的物理上限。",
    )

    kpis = [
        (
            0.55, 1.52, C_RED, C_RED_BG, C_RED_BD,
            "30%", "顶配触觉 Revo 2 拧瓶盖，常用算法仅 3 成",
            "RoboTacDex (2026) · 真机拧矿泉水瓶盖（双臂协作）",
            [
                ("配齐 ", False, C_BODY),
                ("双只带触觉的 Revo 2 + 4 个深度镜头（含 2 腕镜）", True, C_NAVY),
                ("，单任务采 ", False, C_BODY),
                ("200 条", True, C_RED),
                (" 数据：ACT 仅 ", False, C_BODY),
                ("30% (3/10)", True, C_RED),
                ("、扩散算法仅 ", False, C_BODY),
                ("20% (2/10)", True, C_RED),
                ("；去掉触觉后高频出现", False, C_BODY),
                ("“悬空空转”", True, C_NAVY),
                ("（没捏住盖就在瞎转）。", False, C_BODY),
            ],
        ),
        (
            6.83, 1.52, C_AMBER, C_AMBER_BG, C_AMBER_BD,
            "46.7%", "同款无触觉 Revo 2，连静态抓个盖都不稳",
            "AgenticTactileVLA (2026) · 全网唯一无触觉 Revo 2 真机论文",
            [
                ("论文", False, C_BODY),
                ("完全没敢挑战拧瓶盖", True, C_NAVY),
                ("，只做桌面静态拿起保温杯盖：纯看画面配 30 亿大模型也只有 ", False, C_BODY),
                ("46.7% (7/15)", True, C_AMBER),
                ("；但同一只手改抓", False, C_BODY),
                ("整只酱油瓶身", True, C_GREEN),
                ("，成功率立刻冲上 ", False, C_BODY),
                ("73.3% → 93.3%", True, C_GREEN),
                ("！", False, C_BODY),
            ],
        ),
        (
            0.55, 4.24, C_BLUE, C_BLUE_BG, C_BLUE_BD,
            "0% → 95%", "视线一被手指挡住，没触觉直接归零",
            "Ego2Contact (2026) · 接触点遮挡对照实验（拔笔帽）",
            [
                ("当手把接触点遮住时：没有触觉成功率是 ", False, C_BODY),
                ("0%", True, C_RED),
                ("；让模型仅凭画面硬猜触觉也只有 ", False, C_BODY),
                ("1%", True, C_AMBER),
                ("；装上真实触觉后直接飙升至 ", False, C_BODY),
                ("95%", True, C_GREEN),
                ("！只要", False, C_BODY),
                ("看不见又摸不着", True, C_NAVY),
                ("，再聪明的算法也无从下手。", False, C_BODY),
            ],
        ),
        (
            6.83, 4.24, C_GREEN, C_GREEN_BG, C_GREEN_BD,
            "60%–84%", "换成两指平行夹爪，数据少 4 倍反而翻倍",
            "InterACT (2024) · FILIC (2025) · ACT/ALOHA (2023)",
            [
                ("两指平行夹爪只需 ", False, C_BODY),
                ("30～50 条数据", True, C_GREEN),
                ("：拧水瓶盖达 ", False, C_BODY),
                ("60%～62%", True, C_BLUE),
                ("，配高频力控拧紧达 ", False, C_BODY),
                ("80%", True, C_GREEN),
                ("，开调料杯盖达 ", False, C_BODY),
                ("84%", True, C_GREEN),
                ("。对比 Revo 2（200 条仅 30%），证明", False, C_BODY),
                ("手型与力反馈", True, C_NAVY),
                ("才是决定成败的根因。", False, C_BODY),
            ],
        ),
    ]

    for (x, y, col, bg_tint, bd_tint, big_num, headline, cite, body_runs) in kpis:
        w, h = 5.95, 2.52
        add_rect(s2, x, y, w, h, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True, radius=0.05)
        add_rect(s2, x, y, w, 0.08, col)
        # 左侧数字徽章区
        add_rect(s2, x + 0.20, y + 0.24, 1.92, 0.86, bg_tint, border_color=bd_tint, border_pt=0.9, rounded=True, radius=0.12)
        add_textbox(s2, x + 0.20, y + 0.26, 1.92, 0.82, big_num, font_size=26 if len(big_num) <= 5 else 22,
                    bold=True, color=col, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        # 右侧标题与论文名
        add_textbox(s2, x + 2.26, y + 0.20, 3.52, 0.54, headline, font_size=13.2, bold=True, color=C_NAVY, line_spacing=1.16)
        add_textbox(s2, x + 2.26, y + 0.76, 3.52, 0.42, cite, font_size=9.0, bold=False, color=C_MUTED, line_spacing=1.15)
        # 分割细线
        add_rect(s2, x + 0.20, y + 1.24, w - 0.40, 0.012, C_BORDER)
        # 通俗解读正文
        tb = add_textbox(s2, x + 0.20, y + 1.32, w - 0.40, 1.12)
        add_rich_paragraphs(tb.text_frame, [{"runs": body_runs, "space_after": 0, "line_spacing": 1.30}], default_size=11.5)

    # =========================================================================
    # SLIDE 3: 硬件实况对比：我们现在有什么 vs 论文顶配有什么
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s3, 3, TOTAL,
        section_tag="02 · 硬件差距",
        title="现实差距：我方当前硬件 vs 论文跑通任务时的“顶配装备”",
        takeaway="前沿论文用 Revo 2 做瓶盖任务，无一例外堆了昂贵触觉、手腕近景镜头与海量数据；我方硬件少了好几道关键感官。",
    )

    # 左侧：用户实拍矿泉水瓶展示卡片
    add_rect(s3, 0.55, 1.52, 3.55, 5.32, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True, radius=0.04)
    add_rect(s3, 0.55, 1.52, 3.55, 0.40, C_NAVY)
    add_textbox(s3, 0.70, 1.54, 3.25, 0.36, "我方实际要拧的矿泉水瓶（实拍）", font_size=12.0, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s3, 0.72, 2.02, 3.21, 3.28, C_SLATE_LT, border_color=C_BORDER, border_pt=0.6, rounded=True, radius=0.03)
    add_picture_fit(s3, photos["bottle"], 0.78, 2.08, 3.09, 3.16)

    tb_btl = add_textbox(s3, 0.72, 5.38, 3.21, 1.36)
    add_rich_paragraphs(tb_btl.text_frame, [
        {"runs": [("目标瓶盖实测特征：", True, C_NAVY, 11.2)], "space_after": 4},
        {"runs": [("• 直径仅 ", False, C_BODY, 10.6), ("31 mm 细圆盖", True, C_RED, 10.6), ("，外侧光滑偏硬", False, C_BODY, 10.6)], "space_after": 3},
        {"runs": [("• 需要先克服", False, C_BODY, 10.6), ("防盗环卡扣与多圈螺纹", True, C_NAVY, 10.6)], "space_after": 3},
        {"runs": [("• 瓶身偏轻偏软，单手拧必须锁死瓶身", False, C_BODY, 10.6)], "space_after": 0},
    ], line_spacing=1.22)

    # 右侧：5 维度硬件直观对照表
    tbl_shape = s3.shapes.add_table(6, 3, Inches(4.32), Inches(1.52), Inches(8.46), Inches(5.32))
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(1.56)
    tbl.columns[1].width = Inches(3.30)
    tbl.columns[2].width = Inches(3.60)

    headers_s3 = ["对比维度", "我方实验室当前配置（现实短板）", "国际论文用 Revo 2 时的典型配置"]
    rows_s3 = [
        (
            "皮肤触觉",
            "完全没有触觉（基础版 Revo 2）\n指尖光滑硬塑料，碰没碰到全靠猜",
            "Revo 2 触觉版（每指力度+接近觉）\n或全手 880 点触觉手套（执行时仍全程戴着）",
        ),
        (
            "相机视角",
            "仅 2 个外置固定镜头（无手腕镜头）\n手臂伸到瓶顶，正好自己挡住瓶盖",
            "外置镜头 + 1～2 个手腕近景镜头\n紧贴手腕直拍指尖与瓶盖接触缝隙",
        ),
        (
            "手臂配合",
            "单臂 RM65（左手）独立操作\n必须额外做夹具把瓶身死死卡住",
            "大多为双臂人形 / 双机械臂协作\n一只手动态稳扶瓶身，另一只手专心拧盖",
        ),
        (
            "发力与响应",
            "机械臂逐指透传指令，每秒仅 5~6 次\n位置控制一碰盖就自动卸力（电流掉回约 3 mA）",
            "外挂每秒 50 次电机电流/卡顿监测器\n或机械臂底层每秒 2000 次高精度柔顺力控",
        ),
        (
            "数据与模型",
            "希望小样本（几十条）快速落地\n无大规模触觉预训练底库",
            "单任务 200 条 + 6,000 条总库预训练大模型\n甚至堆满 500 小时（8.7 万条）人类触觉数据",
        ),
    ]

    for c_idx, h_txt in enumerate(headers_s3):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY if c_idx == 0 else (C_RED if c_idx == 1 else C_BLUE)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        set_cell_margins(cell, 0.10, 0.10, 0.08, 0.08)
        set_cell_borders(cell, "FFFFFF", 1.0)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if c_idx == 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h_txt
        r.font.name = FONT_CN
        r.font.size = Pt(11.5)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for r_idx, (dim, ours, theirs) in enumerate(rows_s3, start=1):
        vals = [dim, ours, theirs]
        bgs = [C_SLATE_LT, C_RED_BG if r_idx % 2 == 1 else RGBColor(0xFF, 0xF7, 0xF7), C_BLUE_BG if r_idx % 2 == 1 else C_WHITE]
        for c_idx, txt in enumerate(vals):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bgs[c_idx]
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            set_cell_margins(cell, 0.10, 0.10, 0.07, 0.07)
            set_cell_borders(cell, "E2E8F0", 0.8)
            tf = cell.text_frame
            tf.word_wrap = True
            lines = txt.split("\n")
            for li, line in enumerate(lines):
                p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
                p.alignment = PP_ALIGN.CENTER if c_idx == 0 else PP_ALIGN.LEFT
                p.line_spacing = 1.22
                p.space_after = Pt(2 if li == 0 and len(lines) > 1 else 0)
                r = p.add_run()
                r.text = line
                r.font.name = FONT_CN
                r.font.size = Pt(11.2 if c_idx == 0 else (10.8 if li == 0 else 10.2))
                r.font.bold = (c_idx == 0 or li == 0)
                r.font.color.rgb = C_NAVY if c_idx == 0 else (C_RED if (c_idx == 1 and li == 0) else (C_BLUE if (c_idx == 2 and li == 0) else C_BODY))

    # =========================================================================
    # SLIDE 4: 第一大难关：没有“皮肤触觉”，手在盲抓盲拧
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s4, 4, TOTAL,
        section_tag="03 · 难关一：无触觉",
        title="第一大难关：没有“皮肤触觉”，手指根本不知道捏没捏住",
        takeaway="人拧瓶盖主要靠指尖皮肤感觉“贴紧了、打滑了、拧松了”；没有触觉，机器人就像戴着厚木壳闭眼拧盖。",
        accent_color=C_RED, tag_bg=C_RED_BG, tag_bd=C_RED_BD,
    )

    # 左侧高清图表卡片
    add_rect(s4, 0.55, 1.50, 7.72, 5.36, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True, radius=0.03)
    add_picture_fit(s4, c1, 0.62, 1.58, 7.58, 5.20)

    # 右侧 3 张深度解读卡片
    s4_cards = [
        (
            1.50, 1.68, C_RED, "论文实证：去掉触觉就高频“悬空空转”",
            [
                ("RoboTacDex (2026) 发现：即使装着 4 个镜头，一旦去掉 Revo 2 触觉信号，手经常", False, C_BODY),
                ("隔空捏着空气原地空转", True, C_RED),
                ("——相机从外面根本看不出指尖是离盖 1 毫米，还是已经真正压紧。", False, C_BODY),
            ],
        ),
        (
            3.34, 1.72, C_AMBER, "本实验室实测：一碰瓶盖就“自动卸力”",
            [
                ("我方真机测试位置控制时，手指刚一碰到瓶盖，电机电流立刻掉回约 ", False, C_BODY),
                ("3 mA（近似空载）", True, C_AMBER),
                ("。肉眼看着指尖“挨上瓶盖了”，实际毫无抓紧力，手腕一转立刻打滑。", False, C_BODY),
            ],
        ),
        (
            5.22, 1.64, C_BLUE, "想弥补无触觉？行业代价极高",
            [
                ("TouchScale 堆了 ", False, C_BODY),
                ("500 小时", True, C_NAVY),
                (" 人类触觉预训练才把“取瓶盖”从 40% 拉到 70%；FILIC 靠机械臂", False, C_BODY),
                ("每秒 2000 次", True, C_BLUE),
                ("高频算外力才冲上 80%——这正是我们当前硬件最缺的能力。", False, C_BODY),
            ],
        ),
    ]
    for cy, ch, col, head, runs in s4_cards:
        add_rect(s4, 8.48, cy, 4.30, ch, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True, radius=0.05)
        add_rect(s4, 8.48, cy, 0.09, ch, col)
        add_textbox(s4, 8.70, cy + 0.14, 3.96, 0.34, head, font_size=12.5, bold=True, color=C_NAVY)
        tb = add_textbox(s4, 8.70, cy + 0.52, 3.96, ch - 0.62)
        add_rich_paragraphs(tb.text_frame, [{"runs": runs, "space_after": 0, "line_spacing": 1.28}], default_size=11.2)

    # =========================================================================
    # SLIDE 5: 第二大难关：灵巧手硬件结构与光滑硬指尖的物理天花板
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s5, 5, TOTAL,
        section_tag="04 · 难关二：手型与材质",
        title="第二大难关：硬指尖 + 6 电机结构，天生不擅长“指尖搓小盖”",
        takeaway="Revo 2 基础版是高性价比通用灵巧手，但面对 31 mm 光滑硬塑料小瓶盖，同时撞上了 3 道纯物理硬伤。",
        accent_color=C_RED, tag_bg=C_RED_BG, tag_bd=C_RED_BD,
    )

    phys_cards = [
        (
            0.55, C_RED, C_RED_BG, C_RED_BD,
            "物理硬伤 01", "光滑硬指尖碰硬瓶盖", "“两块玻璃对搓，一拧就滑”",
            [
                ("实测现象：", True, C_NAVY),
                ("Revo 2 基础版指尖是光滑硬质塑料外壳，矿泉水瓶盖（31 mm）也是光滑硬塑料，两者接触面积极小、摩擦力极低。", False, C_BODY),
            ],
            [
                ("对比人手：", True, C_GREEN),
                ("人的指腹有柔软脂肪垫和指纹，一捏就变形包住瓶盖纹路；硬塑料指尖一加旋转力，瓶盖立刻从指缝“滋溜”滑脱。", False, C_BODY),
            ],
        ),
        (
            4.71, C_AMBER, C_AMBER_BG, C_AMBER_BD,
            "物理硬伤 02", "只有 6 个电机，不能左右搓", "“四指只能前后弯，没法搓盖”",
            [
                ("机械局限：", True, C_NAVY),
                ("除大拇指外，食指、中指、无名指、小指每指仅 1 个电机——只能单纯前后弯曲伸直，无法像人手那样左右分开或横向搓动瓶盖。", False, C_BODY),
            ],
            [
                ("行业参照：", True, C_BLUE),
                ("DexCap 用到 16 电机高配手（每指可左右摆动），仅靠人类动捕开盖也才 30%，可见多指精细搓转本身极难。", False, C_BODY),
            ],
        ),
        (
            8.87, C_RED, C_RED_BG, C_RED_BD,
            "物理硬伤 03", "大拇指侧掰力量明显偏弱", "“仅四指约 1/4 力，一捏就被顶偏”",
            [
                ("真机发现：", True, C_NAVY),
                ("本实验室真机反复测试发现，大拇指根部侧向掰动的力量只有其余四指抓力的约 1/4，很难和四指形成势均力敌的对捏。", False, C_BODY),
            ],
            [
                ("直接后果：", True, C_RED),
                ("面对仅 31 mm 的细圆瓶盖，其余四指一合拢发力，经常直接把大拇指反向挤偏，抓型瞬间松垮。", False, C_BODY),
            ],
        ),
    ]

    for x, col, bg_t, bd_t, tag, title_c, quote, p1, p2 in phys_cards:
        w, h = 3.91, 4.30
        add_rect(s5, x, 1.52, w, h, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True, radius=0.05)
        add_rect(s5, x, 1.52, w, 0.08, col)
        add_pill(s5, x + 0.20, 1.74, 1.32, 0.28, tag, col, bg_t, bd_t, font_size=9.5)
        add_textbox(s5, x + 0.20, 2.12, w - 0.40, 0.38, title_c, font_size=15.0, bold=True, color=C_NAVY)
        # 通俗比喻高亮条
        add_rect(s5, x + 0.20, 2.58, w - 0.40, 0.44, bg_t, border_color=bd_t, border_pt=0.8, rounded=True, radius=0.14)
        add_textbox(s5, x + 0.26, 2.60, w - 0.52, 0.40, quote, font_size=11.5, bold=True, color=col,
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        # 两条对比说明
        tb = add_textbox(s5, x + 0.20, 3.16, w - 0.40, 2.50)
        add_rich_paragraphs(tb.text_frame, [
            {"runs": p1, "space_after": 10, "line_spacing": 1.30},
            {"runs": p2, "space_after": 0, "line_spacing": 1.30},
        ], default_size=11.3)

    # 底部通俗比喻总结横条
    add_rect(s5, 0.55, 6.02, 12.23, 0.84, C_NAVY, rounded=True, radius=0.10)
    add_rect(s5, 0.55, 6.02, 0.12, 0.84, C_AMBER)
    tb_s5_b = add_textbox(s5, 0.84, 6.10, 11.75, 0.68, valign=MSO_ANCHOR.MIDDLE)
    add_rich_paragraphs(tb_s5_b.text_frame, [
        {"runs": [
            ("打个最直观的比方：", True, RGBColor(0xFD, 0xE6, 0x8A), 12.5),
            ("这就像让人戴着硬塑料指套、用大拇指使不上劲的手，去拧一只 31 mm 的光滑小塑料盖——", False, C_WHITE, 12.2),
            ("物理上就是极容易滑脱和挤偏，软件算法再怎么调也变不出摩擦力！", True, RGBColor(0x93, 0xC5, 0xFD), 12.5),
        ], "space_after": 0, "line_spacing": 1.25},
    ])

    # =========================================================================
    # SLIDE 6: 第三大难关：没有手腕镜头会挡视线 + 看不出圈数 + 传令反应太慢
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s6, 6, TOTAL,
        section_tag="05 · 难关三：视线与速度",
        title="第三大难关：手臂遮挡视线 + 看不出拧几圈 + 控制慢半拍",
        takeaway="哪怕先不谈手指硬件，“眼睛看不清瓶盖状态”与“大脑发指令给手太慢”也足以把拧瓶盖推入死循环。",
        accent_color=C_AMBER, tag_bg=C_AMBER_BG, tag_bd=C_AMBER_BD,
    )

    rows_s6 = [
        (
            1.54, C_RED, C_RED_BG, C_RED_BD,
            "0% vs 95%", "遮挡对照实验\n(Ego2Contact 2026)",
            "① 没有手腕近景镜头：手臂一伸过去，自己把瓶盖挡得严严实实",
            [
                ("我方只有 ", False, C_BODY),
                ("2 个外置远景深度相机", True, C_NAVY),
                ("，缺少装在手腕上的近景镜头。当 RM65 带着五指盖到瓶盖上方时，手背和前臂正好把指尖与瓶盖的接触点全部遮住。", False, C_BODY),
                ("论文实测已证明：一旦接触点被手挡住，纯视觉任务成功率直接归零（0%），有触觉才到 95%。", True, C_RED),
            ],
        ),
        (
            3.36, C_AMBER, C_AMBER_BG, C_AMBER_BD,
            "仅 38%", "纯视觉拧多圈\n(Hybrid IL 2025)",
            "② 圆形瓶盖“拧 0 圈和拧 1 圈长得一样”，模型分不清该松手还是继续拧",
            [
                ("拧瓶盖不是一步到位，而是", False, C_BODY),
                ("“捏住→拧半圈→松手→转回→再捏”", True, C_NAVY),
                ("的多圈循环。因为圆盖转一圈后外观毫无变化，Hybrid IL (2025) 即使配了高清手腕镜头，", False, C_BODY),
                ("纯视觉学习多圈拧盖也只有 38% (8/21)", True, C_AMBER),
                ("；改用“视觉对准 + 固定拧转程序”后才提到 ", False, C_BODY),
                ("67%（对准后拧开率 100%）", True, C_GREEN),
                ("。", False, C_BODY),
            ],
        ),
        (
            5.18, C_BLUE, C_BLUE_BG, C_BLUE_BD,
            "5~6 次/秒", "对比 FILIC 高频力控\n2000 次/秒",
            "③ 机械臂透传给手指指令太慢，一旦开始打滑根本来不及补救",
            [
                ("我方真机实测：RM65 通过内部透传接口向 Revo 2 控制 6 根手指时，需要逐指排队发送，发完一轮耗时近 ", False, C_BODY),
                ("0.2 秒（每秒仅能调节 5～6 次）", True, C_RED),
                ("。对比无触觉却做到 80% 成功率的 FILIC（", False, C_BODY),
                ("每秒调力 2000 次", True, C_BLUE),
                ("），反应速度差了 ", False, C_BODY),
                ("300 多倍", True, C_RED),
                ("——瓶盖刚一打滑偏心，等下一轮指令发过去早已抓空。", False, C_BODY),
            ],
        ),
    ]

    for y, col, bg_t, bd_t, metric, sub_m, head, runs in rows_s6:
        h = 1.62
        add_rect(s6, 0.55, y, 12.23, h, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True, radius=0.05)
        add_rect(s6, 0.55, y, 0.10, h, col)
        # 左侧数字指标盒
        add_rect(s6, 0.80, y + 0.18, 2.38, h - 0.36, bg_t, border_color=bd_t, border_pt=0.9, rounded=True, radius=0.10)
        add_textbox(s6, 0.80, y + 0.24, 2.38, 0.62, metric, font_size=24 if len(metric) <= 6 else 21,
                    bold=True, color=col, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s6, 0.84, y + 0.88, 2.30, 0.48, sub_m, font_size=9.6, color=C_MUTED,
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.15)
        # 右侧标题与正文
        add_textbox(s6, 3.38, y + 0.16, 9.20, 0.36, head, font_size=13.5, bold=True, color=C_NAVY)
        tb = add_textbox(s6, 3.38, y + 0.56, 9.20, 0.96)
        add_rich_paragraphs(tb.text_frame, [{"runs": runs, "space_after": 0, "line_spacing": 1.30}], default_size=11.5)

    # =========================================================================
    # SLIDE 7: 全网 Revo 2 与多指灵巧手真实成绩单
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s7, 7, TOTAL,
        section_tag="06 · 灵巧手全景成绩",
        title="全网 Revo 2 与多指灵巧手成绩单：连顶配拧盖都仅 30%",
        takeaway="拆开任务细节就能看穿真相：标着 70% 的论文“只取不拧”且堆了 500 小时触觉；真正拧瓶盖时传统算法只有 20%～30%。",
    )

    # 左侧高清横向条形图
    add_rect(s7, 0.55, 1.50, 8.66, 5.38, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True, radius=0.03)
    add_picture_fit(s7, c2, 0.60, 1.55, 8.56, 5.28)

    # 右侧 3 张精炼洞察卡
    s7_notes = [
        (
            1.50, 1.70, C_AMBER, "真相 1：70% 是“拿走盖子”，不是拧",
            [
                ("TouchScale 和 Ego2Contact 的 ", False, C_BODY),
                ("70%", True, C_AMBER),
                (" 都只做“取下已松的瓶盖”，完全没有拧紧/拧松螺纹的硬阻力；而且执行时还穿着 ", False, C_BODY),
                ("880 点触觉手套", True, C_NAVY),
                ("、配了手腕镜头与海量预训练。", False, C_BODY),
            ],
        ),
        (
            3.35, 1.72, C_RED, "真相 2：真拧瓶盖，常用算法全线低迷",
            [
                ("全网唯一用 Revo 2 真拧水瓶盖的 ", False, C_BODY),
                ("RoboTacDex", True, C_NAVY),
                ("，即便双只触觉手 + 4 镜头 + 200 条数据，扩散算法仅 ", False, C_BODY),
                ("20%", True, C_RED),
                ("、ACT 仅 ", False, C_BODY),
                ("30%", True, C_RED),
                ("，靠 6000 条大底库预训练大模型才到 60%。", False, C_BODY),
            ],
        ),
        (
            5.22, 1.66, C_BLUE, "真相 3：无触觉 Revo 2 尚无拧盖先例",
            [
                ("唯一公开使用无触觉 Revo 2 的 ", False, C_BODY),
                ("AgenticTactileVLA", True, C_NAVY),
                (" 根本没做拧瓶盖，仅静态抓取保温杯盖（纯视觉 ", False, C_BODY),
                ("46.7%", True, C_RED),
                (" → 加电流监测 ", False, C_BODY),
                ("66.7%", True, C_BLUE),
                ("）。", False, C_BODY),
            ],
        ),
    ]
    for cy, ch, col, head, runs in s7_notes:
        add_rect(s7, 9.38, cy, 3.40, ch, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True, radius=0.05)
        add_rect(s7, 9.38, cy, 3.40, 0.07, col)
        add_textbox(s7, 9.54, cy + 0.14, 3.10, 0.34, head, font_size=11.6, bold=True, color=C_NAVY)
        tb = add_textbox(s7, 9.54, cy + 0.50, 3.10, ch - 0.58)
        add_rich_paragraphs(tb.text_frame, [{"runs": runs, "space_after": 0, "line_spacing": 1.25}], default_size=10.6)

    # =========================================================================
    # SLIDE 8: 为什么“两指平行夹爪”更容易？实物与数据直观对比
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s8, 8, TOTAL,
        section_tag="07 · 两指夹爪对照",
        title="为什么“两指平行夹爪”更容易拧瓶盖？实物与数据对比",
        takeaway="不是机器人干不了拧瓶盖——换成结构简单的两指平行夹爪，只需 30～50 条数据，成功率就能冲到 60%～84%。",
        accent_color=C_GREEN, tag_bg=C_GREEN_BG, tag_bd=C_GREEN_BD,
    )

    # 左侧高清对比图表
    add_rect(s8, 0.55, 1.50, 7.66, 5.38, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True, radius=0.03)
    add_picture_fit(s8, c3, 0.60, 1.56, 7.56, 5.26)

    # 右上：两张真实平行夹爪实物照
    photo_cards = [
        (8.38, 1.50, 2.13, 2.34, photos["franka"], "Franka 两指平行夹爪", "科研常用 · 对称直推"),
        (10.65, 1.50, 2.13, 2.34, photos["inspire"], "因时两指平行电爪", "工业常用 · 防滑平夹"),
    ]
    for px, py, pw, ph, ppath, ptitle, psub in photo_cards:
        add_rect(s8, px, py, pw, ph, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True, radius=0.05)
        add_rect(s8, px + 0.08, py + 0.08, pw - 0.16, 1.56, C_WHITE, border_color=C_SLATE_LT, border_pt=0.6, rounded=True, radius=0.03)
        add_picture_fit(s8, ppath, px + 0.12, py + 0.12, pw - 0.24, 1.48)
        add_textbox(s8, px + 0.08, py + 1.68, pw - 0.16, 0.30, ptitle, font_size=10.8, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)
        add_textbox(s8, px + 0.08, py + 1.98, pw - 0.16, 0.28, psub, font_size=9.2, color=C_MUTED, align=PP_ALIGN.CENTER)

    # 右下：大白话 3 大天然优势卡片
    add_rect(s8, 8.38, 3.98, 4.40, 2.90, C_WHITE, border_color=C_GREEN_BD, border_pt=1.2, rounded=True, radius=0.05)
    add_rect(s8, 8.38, 3.98, 4.40, 0.38, C_GREEN_BG)
    add_textbox(s8, 8.54, 4.00, 4.10, 0.34, "两指平行夹爪的 3 个天然优势", font_size=12.0, bold=True, color=C_GREEN, valign=MSO_ANCHOR.MIDDLE)

    tb_g = add_textbox(s8, 8.54, 4.44, 4.10, 2.38)
    add_rich_paragraphs(tb_g.text_frame, [
        {"runs": [
            ("1. 自动居中、绝不挤歪：", True, C_NAVY, 11.2),
            ("两片夹片对称靠拢，天生把圆瓶盖挤到中心，不会像五指手把大拇指顶偏。", False, C_BODY, 10.8),
        ], "space_after": 7, "line_spacing": 1.24},
        {"runs": [
            ("2. 宽橡胶垫、咬死不滑：", True, C_NAVY, 11.2),
            ("自带大面积软防滑胶垫，直线对夹稳稳咬住瓶盖，手腕旋转时力气不打折。", False, C_BODY, 10.8),
        ], "space_after": 7, "line_spacing": 1.24},
        {"runs": [
            ("3. 动作极简、数据少 4 倍：", True, C_NAVY, 11.2),
            ("只需学“张开/合拢”1 个量，不用协调 6 根手指防打架，50 条数据效果就翻倍。", False, C_BODY, 10.8),
        ], "space_after": 0, "line_spacing": 1.24},
    ])

    # =========================================================================
    # SLIDE 9: 8 篇核心论文完整数据对照表
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s9, 9, TOTAL,
        section_tag="08 · 文献全览表",
        title="8 篇国际前沿论文完整数据对照表（全部核验原文）",
        takeaway="所有硬件配置、数据规模与真实测试成功率一目了然，便于导师、管理层与研发团队直接核查决策。",
    )

    t9_shape = s9.shapes.add_table(9, 6, Inches(0.55), Inches(1.48), Inches(12.23), Inches(5.42))
    t9 = t9_shape.table
    col_widths = [1.98, 1.80, 2.48, 2.22, 1.65, 2.10]
    for ci, cw in enumerate(col_widths):
        t9.columns[ci].width = Inches(cw)

    t9_headers = ["论文与年份", "具体任务", "手部与触觉配置", "机械臂 / 相机 / 控制", "数据规模", "真实成功率"]
    t9_rows = [
        (
            "RoboTacDex (2026)\narXiv:2606.31836",
            "真机拧矿泉水瓶盖\n（双臂协作）",
            "双只 Revo 2 触觉版\n（每指力度+接近觉）",
            "Unitree G1 人形 +\n4 深度相机（含 2 腕镜）",
            "拧盖约 200 条\n（总库 6,000+ 条）",
            "扩散 20% · ACT 30%\n大模型 60%（测10次）",
            C_RED,
        ),
        (
            "TouchScale (2026)\narXiv:2610.10288",
            "取下瓶盖放托盘\n（不拧螺纹）",
            "Revo 2 +\n880 点全手触觉手套",
            "xArm6 + 1 外置 + 1 腕镜\n+ 37 亿参数大模型",
            "500 小时触觉预训练\n（8.7万条）+ 50 条",
            "无预训练 40%\n满预训练 70%（测20次）",
            C_AMBER,
        ),
        (
            "Ego2Contact (2026)\narXiv:2610.22932",
            "取盖（不拧）+\n遮挡拔笔帽对照",
            "双 Revo 2 + 880 点手套\n（执行时仍全程戴）",
            "双 xArm6 + 头部镜头\n+ 2 路手腕镜头",
            "约 12.3 万帧\n视触觉数据",
            "取盖 50%→70%\n遮挡拔帽 0%→1%→95%",
            C_AMBER,
        ),
        (
            "AgenticTactileVLA\n(2026) 2610.04391",
            "静态抓杯盖与酱油瓶\n（未做拧瓶盖）",
            "无触觉 Revo 2（同款）\n+ 外挂电机电流监测",
            "Unitree G1 + 30 亿大模型\n+ 50次/秒卡顿检测",
            "标定 40 次\n（大模型驱动）",
            "抓杯盖 46.7%→66.7%\n抓瓶身 73.3%→93.3%",
            C_BLUE,
        ),
        (
            "DexCap (2024)\narXiv:2403.07788",
            "双臂泡茶\n（含开瓶盖环节）",
            "双 16 电机高配手\n（LEAP Hand，无触觉）",
            "双 Franka + 3D 雷达点云\n+ 便携动捕手套",
            "约 30 分钟动捕 +\n30 条人工在线纠偏",
            "开盖 30% → 65%\n完整端到端仅 25%",
            C_BODY,
        ),
        (
            "FILIC (2025)\narXiv:2509.17053",
            "真机拧紧瓶盖\n（瓶身固定）",
            "两指平行夹爪\n（无触觉贴片）",
            "单臂 + 仅 2 外置相机\n+ 2000次/秒柔顺力控",
            "仅 30 条",
            "仅位置控制 26.6%\n柔顺力控 80.0%（测30次）",
            C_GREEN,
        ),
        (
            "InterACT (2024) &\nALOHA (2023)",
            "拧塑料水瓶盖 /\n开调料杯盖",
            "双臂两指平行夹爪\n（无触觉）",
            "4 路相机\n（含 2 个手腕近景镜头）",
            "仅 50 条\n（ALOHA 约 10 分钟）",
            "拧水瓶盖 60%～62%\n开调料杯盖 84%",
            C_GREEN,
        ),
        (
            "Hybrid IL (2025)\narXiv:2512.04960",
            "多圈拧开瓶盖\n（另一臂扶瓶）",
            "两指平行夹爪\n（无触觉）",
            "单臂 + 1 高清手腕镜头\n（对准+固定拧程序）",
            "视觉对准学习 +\n固定拧转程序",
            "纯视觉 38% (8/21)\n混合方案 67% (14/21)",
            C_GREEN,
        ),
    ]

    for ci, htxt in enumerate(t9_headers):
        cell = t9.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        set_cell_margins(cell, 0.08, 0.08, 0.06, 0.06)
        set_cell_borders(cell, "334155", 0.8)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT_CN
        r.font.size = Pt(10.8)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for ri, row in enumerate(t9_rows, start=1):
        *cols_txt, res_color = row
        # 前 5 行灵巧手轻微淡灰交替，后 3 行平行夹爪淡绿微提示
        if ri <= 5:
            row_bg = C_WHITE if ri % 2 == 1 else C_SLATE_LT
        else:
            row_bg = C_GREEN_BG if ri % 2 == 0 else RGBColor(0xF6, 0xFE, 0xFA)
        for ci, txt in enumerate(cols_txt):
            cell = t9.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            set_cell_margins(cell, 0.08, 0.08, 0.04, 0.04)
            set_cell_borders(cell, "E2E8F0", 0.7)
            tf = cell.text_frame
            tf.word_wrap = True
            lines = txt.split("\n")
            for li, line in enumerate(lines):
                p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
                p.line_spacing = 1.14
                p.space_after = Pt(1 if li == 0 and len(lines) > 1 else 0)
                r = p.add_run()
                r.text = line
                r.font.name = FONT_CN
                r.font.size = Pt(10.2 if ci == 0 and li == 1 else 10.5)
                r.font.bold = (ci == 0 and li == 0) or (ci == 5)
                if ci == 0 and li == 1:
                    r.font.color.rgb = C_MUTED
                elif ci == 5:
                    r.font.color.rgb = res_color
                else:
                    r.font.color.rgb = C_NAVY if (ci == 0 or (ci == 1 and li == 0)) else C_BODY

    # =========================================================================
    # SLIDE 10: 务实破局：下一步建议怎么选？3 条可执行方案
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s10, 10, TOTAL,
        section_tag="09 · 破局建议",
        title="务实破局：结合当前条件，给出 3 条可执行路线建议",
        takeaway="建议“扬长避短、先易后难”：先用现有硬件稳稳拿下高成功率的「抓水瓶机身」，再视项目指标决定是否硬改或换爪。",
        accent_color=C_GREEN, tag_bg=C_GREEN_BG, tag_bd=C_GREEN_BD,
    )

    # --- 方案 A（最推荐·立刻落地，带微型实证图） ---
    ax, aw, ah = 0.55, 4.18, 5.38
    add_rect(s10, ax, 1.50, aw, ah, C_WHITE, border_color=C_GREEN, border_pt=1.8, rounded=True, radius=0.04)
    add_rect(s10, ax, 1.50, aw, 0.48, C_GREEN)
    add_textbox(s10, ax + 0.16, 1.52, aw - 0.32, 0.44, "方案 A · 最推荐，立刻落地（0 新增成本）",
                font_size=12.2, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    add_textbox(s10, ax + 0.18, 2.08, aw - 0.36, 0.38, "转向「Revo 2 整掌抓取整只水瓶机身」",
                font_size=13.5, bold=True, color=C_NAVY)
    tb_a = add_textbox(s10, ax + 0.18, 2.48, aw - 0.36, 1.80)
    add_rich_paragraphs(tb_a.text_frame, [
        {"runs": [("• 扬长避短：", True, C_GREEN), ("大拇指预先掰到最大张开位，让五指大面积包夹瓶身中段，彻底绕开细小瓶盖与打滑痛点。", False, C_BODY)], "space_after": 5},
        {"runs": [("• 论文铁证：", True, C_NAVY), ("同款无触觉 Revo 2 抓酱油瓶身可达 ", False, C_BODY), ("73.3% → 93.3%", True, C_GREEN), ("，远高于抓杯盖的 46.7%。", False, C_BODY)], "space_after": 5},
        {"runs": [("• 极速见效：", True, C_NAVY), ("不换硬件、不买触觉，", False, C_BODY), ("50 条左右数据即可跑通", True, C_GREEN), ("，直接产出稳定演示成果。", False, C_BODY)], "space_after": 0},
    ], default_size=10.6, line_spacing=1.22)
    # 嵌入微型实证柱状图
    add_rect(s10, ax + 0.16, 4.38, aw - 0.32, 2.34, C_WHITE, border_color=C_BORDER, border_pt=0.7, rounded=True, radius=0.03)
    add_picture_fit(s10, c4, ax + 0.20, 4.42, aw - 0.40, 2.26)

    # --- 方案 B（几十元低成本硬改） ---
    bx, bw = 4.92, 3.84
    add_rect(s10, bx, 1.50, bw, ah, C_WHITE, border_color=C_AMBER_BD, border_pt=1.3, rounded=True, radius=0.04)
    add_rect(s10, bx, 1.50, bw, 0.48, C_AMBER)
    add_textbox(s10, bx + 0.16, 1.52, bw - 0.32, 0.44, "方案 B · 几十元低成本硬改尝试",
                font_size=12.2, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    add_textbox(s10, bx + 0.18, 2.08, bw - 0.36, 0.38, "物理增摩 + 换好拧瓶 + 固定拧程序",
                font_size=13.0, bold=True, color=C_NAVY)
    b_items = [
        ("1. 贴高摩擦硅胶指套（约 20 元）", "给光滑硬指尖套上防滑软胶垫，先把“两块玻璃互搓”的打滑硬伤压下去。"),
        ("2. 改用 38 mm 宽口硬质瓶", "如脉动、东方树叶等带深防滑纹的大瓶盖，增大受力面积，减少大拇指被挤偏。"),
        ("3. 拆解任务：视觉对准 + 固定拧转", "借鉴 Hybrid IL（38%→67%）经验：模型只负责对准瓶盖，捏紧与旋转交给固定程序完成。"),
    ]
    for bi, (bh, bd) in enumerate(b_items):
        by = 2.58 + bi * 1.18
        add_rect(s10, bx + 0.18, by, bw - 0.36, 1.04, C_AMBER_BG, border_color=C_AMBER_BD, border_pt=0.7, rounded=True, radius=0.08)
        add_textbox(s10, bx + 0.30, by + 0.08, bw - 0.60, 0.28, bh, font_size=11.0, bold=True, color=C_NAVY)
        add_textbox(s10, bx + 0.30, by + 0.38, bw - 0.60, 0.60, bd, font_size=10.2, color=C_BODY, line_spacing=1.20)

    add_rect(s10, bx + 0.18, 6.16, bw - 0.36, 0.54, C_SLATE_LT, rounded=True, radius=0.10)
    add_textbox(s10, bx + 0.28, 6.20, bw - 0.56, 0.46, "适用场景：预算极紧、只想针对特定大口瓶做阶段性拧盖验证。",
                font_size=10.0, bold=True, color=C_MUTED, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.18)

    # --- 方案 C（硬性攻克拧瓶盖的硬件升级） ---
    cx, cw = 8.95, 3.83
    add_rect(s10, cx, 1.50, cw, ah, C_WHITE, border_color=C_BLUE_BD, border_pt=1.3, rounded=True, radius=0.04)
    add_rect(s10, cx, 1.50, cw, 0.48, C_BLUE)
    add_textbox(s10, cx + 0.16, 1.52, cw - 0.32, 0.44, "方案 C · 若必须攻克拧瓶盖（硬件升级）",
                font_size=12.0, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    add_textbox(s10, cx + 0.18, 2.08, cw - 0.36, 0.38, "对症补齐“爪型 / 触觉 / 手腕镜头”",
                font_size=13.0, bold=True, color=C_NAVY)
    c_items = [
        ("路径 C1 · 换装两指平行防滑电爪（推荐）", "性价比最高！参照 InterACT / ALOHA，补 1 个手腕近景镜头，50 条数据即可把拧盖冲到 60%～84%。"),
        ("路径 C2 · 升级触觉版 Revo 2 + 手腕镜头", "若必须保留五指灵巧手形态，需补齐指尖触觉反馈与手腕视角，并改用直连高速通信口告别每秒 5~6 次延迟。"),
    ]
    for ci, (ch, cd) in enumerate(c_items):
        cy = 2.58 + ci * 1.66
        add_rect(s10, cx + 0.18, cy, cw - 0.36, 1.50, C_BLUE_BG, border_color=C_BLUE_BD, border_pt=0.7, rounded=True, radius=0.08)
        add_textbox(s10, cx + 0.30, cy + 0.12, cw - 0.60, 0.34, ch, font_size=11.0, bold=True, color=C_BLUE)
        add_textbox(s10, cx + 0.30, cy + 0.48, cw - 0.60, 0.94, cd, font_size=10.5, color=C_BODY, line_spacing=1.26)

    add_rect(s10, cx + 0.18, 6.16, cw - 0.36, 0.54, C_SLATE_LT, rounded=True, radius=0.10)
    add_textbox(s10, cx + 0.28, 6.20, cw - 0.56, 0.46, "适用场景：拧瓶盖为项目不可替换的硬性考核指标且具备采购预算。",
                font_size=10.0, bold=True, color=C_MUTED, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.18)

    # =========================================================================
    # SLIDE 11: 核心结论与汇报总结 (深色闭幕页)
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s11, C_NAVY)
    add_rect(s11, 0, 0, 13.333, 0.09, C_GREEN)

    add_pill(s11, 0.65, 0.42, 2.25, 0.32, "10 · 核心结论与进展",
             RGBColor(0x6E, 0xE7, 0xB7), C_NAVY_CARD, C_GREEN, font_size=10.0)
    add_textbox(s11, 0.65, 0.84, 12.0, 0.54, "总结：尊重物理规律，把算力与精力用在最稳的突破口",
                font_size=26, bold=True, color=C_WHITE)

    summary_cards = [
        (
            0.65, C_RED, "01", "当前硬件拧盖难，是行业公认天花板",
            "即便顶配触觉版 Revo 2 + 4 相机 + 200 条数据，常用算法真拧盖也才 30%。我方无触觉、无腕镜、硬指尖打滑且发指令慢，强行硬攻投入产出比极低。",
        ),
        (
            4.79, C_BLUE, "02", "结构选对，拧瓶盖才能事半功倍",
            "拧盖最依赖防滑对中与实时力反馈：两指平行夹爪仅需 30～50 条数据就能做到 60%～84%；无触觉五指手真正的优势在于整掌包夹，而非指尖搓小盖。",
        ),
        (
            8.93, C_GREEN, "03", "先稳拿“抓水瓶机身”，再按需升级",
            "同款无触觉 Revo 2 抓瓶身可达 73.3%～93.3%。先跑通高成功率抓取链路交付成果；后续若确需拧盖，再针对性加防滑套、换夹爪或补触觉与腕镜。",
        ),
    ]

    for sx, col, num, head, body in summary_cards:
        sw, sh = 3.84, 3.05
        add_rect(s11, sx, 1.62, sw, sh, C_NAVY_CARD, border_color=C_NAVY_BORDER, border_pt=1.0, rounded=True, radius=0.06)
        add_rect(s11, sx, 1.62, sw, 0.09, col)
        add_textbox(s11, sx + 0.24, 1.84, 0.90, 0.56, num, font_size=28, bold=True, color=col)
        add_textbox(s11, sx + 0.24, 2.42, sw - 0.48, 0.46, head, font_size=13.5, bold=True, color=C_WHITE, line_spacing=1.18)
        add_textbox(s11, sx + 0.24, 2.98, sw - 0.48, 1.54, body, font_size=11.4, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.34)

    # 实验室当前已落地的新路线进展横幅
    add_rect(s11, 0.65, 4.98, 12.12, 1.72, C_GREEN_DK, border_color=C_GREEN, border_pt=1.3, rounded=True, radius=0.06)
    add_pill(s11, 0.92, 5.18, 2.55, 0.30, "实验室当前已落地的新路线",
             C_NAVY, RGBColor(0x6E, 0xE7, 0xB7), None, font_size=10.0)
    tb_prog = add_textbox(s11, 0.92, 5.56, 11.58, 1.02)
    add_rich_paragraphs(tb_prog.text_frame, [
        {"runs": [
            ("已针对现有 RM65 + Revo 2 基础版左手 + 双外置深度相机，建成完整的 ", False, C_WHITE, 12.5),
            ("「抓取整只水瓶机身」仿真训练环境", True, RGBColor(0x6E, 0xE7, 0xB7), 13.0),
            (" 与 ", False, C_WHITE, 12.5),
            ("网页可视化遥操作 + 独立发力控制系统", True, RGBColor(0x6E, 0xE7, 0xB7), 13.0),
            ("：支持先在仿真中低成本验证大拇指张开包夹姿态与小样本采集，再直接衔接真机发力抓取落地！", False, RGBColor(0xE2, 0xE8, 0xF0), 12.5),
        ], "space_after": 0, "line_spacing": 1.32},
    ])

    # 闭幕页脚
    add_rect(s11, 0.65, 6.94, 12.12, 0.012, C_NAVY_BORDER)
    add_textbox(s11, 0.65, 7.02, 10.2, 0.30,
                "感谢各位老师与同事聆听 · 欢迎进一步探讨路线选择与下一步测试安排",
                font_size=10.2, color=RGBColor(0x94, 0xA3, 0xB8))
    add_textbox(s11, 11.77, 7.02, 1.00, 0.30, f"{TOTAL:02d} / {TOTAL:02d}",
                font_size=10.0, bold=True, color=RGBColor(0x94, 0xA3, 0xB8), align=PP_ALIGN.RIGHT)

    prs.save(str(OUT_PPTX))
    return OUT_PPTX, [c1, c2, c3, c4]


def verify_deck(pptx_path, chart_paths):
    """回读生成的 PPTX 与图表，验证完整性、尺寸、分辨率与零溢出安全边界。"""
    print("=" * 64)
    print("VERIFICATION REPORT")
    print("=" * 64)
    for cp in chart_paths:
        assert cp.exists(), f"Missing chart: {cp}"
        with Image.open(cp) as im:
            dpi = im.info.get("dpi", (0, 0))
            print(f"[CHART OK] {cp.name}: {im.size[0]}x{im.size[1]} px, dpi={dpi}, {cp.stat().st_size/1024:.1f} KB")

    assert pptx_path.exists(), f"Missing PPTX: {pptx_path}"
    size_kb = pptx_path.stat().st_size / 1024.0
    prs = Presentation(str(pptx_path))
    print(f"[PPTX OK]  {pptx_path.name}: {len(prs.slides)} slides, {size_kb:.1f} KB, "
          f"canvas={prs.slide_width.inches:.3f}x{prs.slide_height.inches:.3f} in")

    assert len(prs.slides) == 11, f"Expected 11 slides, got {len(prs.slides)}"

    w_emu = prs.slide_width
    h_emu = prs.slide_height
    warnings = []

    for idx, slide in enumerate(prs.slides, start=1):
        n_shapes = len(slide.shapes)
        n_pics = sum(1 for sh in slide.shapes if sh.shape_type == 13)
        n_tbls = sum(1 for sh in slide.shapes if sh.has_table)
        total_chars = 0
        for sh in slide.shapes:
            # 越界检查
            if sh.left < -10000 or sh.top < -10000 or (sh.left + sh.width) > w_emu + 15000 or (sh.top + sh.height) > h_emu + 15000:
                warnings.append(f"Slide {idx} shape out-of-bounds: ({sh.left.inches:.2f},{sh.top.inches:.2f})+{sh.width.inches:.2f}x{sh.height.inches:.2f}")
            if sh.has_text_frame:
                txt = sh.text_frame.text.strip()
                total_chars += len(txt)
            if sh.has_table:
                for row in sh.table.rows:
                    for cell in row.cells:
                        total_chars += len(cell.text.strip())
        print(f"  Slide {idx:02d}: shapes={n_shapes:2d}, pics={n_pics}, tables={n_tbls}, chars={total_chars:3d}")

    if warnings:
        print("WARNINGS:")
        for w in warnings:
            print("  !", w)
    else:
        print("[BOUNDS OK] All shapes on all 11 slides are strictly inside 13.333x7.5 in canvas.")

    # 专业术语禁用词检查
    forbidden = ["SE(3)", "RS485", "Modbus", "1010..1021", "DoF", "abduction", "adduction", "covariate shift", "MIT impedance", "VLA mid-training"]
    found_jargon = []
    for idx, slide in enumerate(prs.slides, start=1):
        slide_txt = []
        for sh in slide.shapes:
            if sh.has_text_frame:
                slide_txt.append(sh.text_frame.text)
            if sh.has_table:
                for row in sh.table.rows:
                    for cell in row.cells:
                        slide_txt.append(cell.text)
        joined = "\n".join(slide_txt)
        for term in forbidden:
            if term.lower() in joined.lower():
                found_jargon.append((idx, term))
    assert not found_jargon, f"Forbidden jargon found: {found_jargon}"
    print("[JARGON CHECK OK] Zero raw technical jargon terms detected.")


if __name__ == "__main__":
    out_path, charts = build_presentation()
    verify_deck(out_path, charts)
