# -*- coding: utf-8 -*-
"""Generate the stage-3 final-seminar PPT for the Mandol constrained-retrieval task.

Run:
    ./.venv/Scripts/python.exe generate_stage3_ppt.py

Output:
    大作业相关文件/阶段3/OOP结题汇报-谢瓯阳.pptx  (16:9, 21 content + 5 backup)
"""

from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

# ---------------------------------------------------------------- config

FONT = "Microsoft YaHei"
MONO = "Consolas"

NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2E, 0x75, 0xB6)
SKY = RGBColor(0x9D, 0xC3, 0xE6)
LIGHT = RGBColor(0xDE, 0xEB, 0xF7)
ICE = RGBColor(0xF2, 0xF7, 0xFC)
ACCENT = RGBColor(0xC5, 0x5A, 0x11)
GREEN = RGBColor(0x3E, 0x7A, 0x35)
GRAY = RGBColor(0x3F, 0x3F, 0x3F)
MIDGRAY = RGBColor(0x80, 0x80, 0x80)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

NAME = "谢瓯阳"
DATE = "2026-12-05"
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "大作业相关文件" / "阶段3" / "OOP结题汇报-谢瓯阳.pptx"
ASSETS = ROOT / "大作业相关文件" / "阶段3" / "assets"

TOTAL = 26  # 21 content + 5 backup

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

X0 = 0.6          # left margin
FULL = 12.13      # full content width
TOTAL_W = 13.333


# ---------------------------------------------------------------- helpers

def _apply_font(run, size, bold, color, italic=False, font=FONT):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = font
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        rPr.append(ea)
    ea.set("typeface", font)


def add_box(slide, x, y, w, h):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    return box, tf


def para(tf, first, text, size=14, bold=False, color=GRAY,
         align=PP_ALIGN.LEFT, space_after=6, space_before=0,
         level=0, line_spacing=1.15, font=FONT):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    p.space_before = Pt(space_before)
    p.line_spacing = line_spacing
    p.level = level
    run = p.add_run()
    run.text = text
    _apply_font(run, size, bold, color, font=font)
    return p


def para_runs(tf, first, parts, size=14, align=PP_ALIGN.LEFT, space_after=6,
              space_before=0, level=0, line_spacing=1.15):
    """parts: [(text, bold, color), ...]"""
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    p.space_before = Pt(space_before)
    p.line_spacing = line_spacing
    p.level = level
    for text, bold, color in parts:
        run = p.add_run()
        run.text = text
        _apply_font(run, size, bold, color)
    return p


def add_shape(slide, shape_type, x, y, w, h, fill, line=None, radius=None):
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(0.75)
    shp.shadow.inherit = False
    if radius is not None and shape_type == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = radius
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    return shp


def chip(slide, x, y, w, h, text, sub=None, fill=LIGHT, color=NAVY,
         size=12.5, sub_size=10, radius=0.22, line=None):
    shp = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h,
                    fill, line=line, radius=radius)
    tf = shp.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    para(tf, True, text, size=size, bold=True, color=color,
         align=PP_ALIGN.CENTER, space_after=0)
    if sub:
        para(tf, False, sub, size=sub_size, bold=False, color=color,
             align=PP_ALIGN.CENTER, space_after=0, space_before=1)
    return shp


def arrow(slide, x, y, w, h, color=BLUE):
    return add_shape(slide, MSO_SHAPE.RIGHT_ARROW, x, y, w, h, color)


def band(slide, x, y, w, h, text, fill=NAVY, color=WHITE, size=13.5, bold=True):
    shp = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill,
                    radius=0.14)
    tf = shp.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    para(tf, True, text, size=size, bold=bold, color=color,
         align=PP_ALIGN.CENTER, space_after=0)
    return shp


def header(slide, title, page, subtitle=None, backup=False):
    add_shape(slide, MSO_SHAPE.RECTANGLE, Inches(X0 - 0.05), Inches(0.44),
              Inches(0.1), Inches(0.5), ACCENT if backup else BLUE)
    box, tf = add_box(slide, X0 + 0.18, 0.34, FULL - 2.0, 0.72)
    para(tf, True, title, size=22, bold=True, color=NAVY, space_after=0)
    if subtitle:
        para(tf, False, subtitle, size=10.5, color=MIDGRAY, space_after=0, space_before=1)
    add_shape(slide, MSO_SHAPE.RECTANGLE, Inches(X0), Inches(1.2),
              Inches(FULL), Pt(1.2), LIGHT)
    box, tf = add_box(slide, X0, 7.08, 9.0, 0.3)
    para(tf, True, "Mandol 融合索引增强 ｜ 阶段 3 结题研讨" + (" ｜ 备用页" if backup else ""),
         size=9, bold=False, color=MIDGRAY, space_after=0)
    box, tf = add_box(slide, TOTAL_W - 1.4, 7.08, 0.85, 0.3)
    para(tf, True, f"{page} / {TOTAL}", size=9, bold=False, color=MIDGRAY,
         align=PP_ALIGN.RIGHT, space_after=0)


def add_table(slide, x, y, w, data, col_widths, font_size=11, header_size=None,
              row_height=0.42, first_col_bold=False, highlight_rows=(),
              highlight_fill=LIGHT):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y),
                                   Inches(w), Inches(row_height * rows))
    table = shape.table
    table.first_row = False
    table.horz_banding = False
    for c, cw in enumerate(col_widths):
        table.columns[c].width = Inches(cw)
    for r in range(rows):
        table.rows[r].height = Inches(row_height)
        for c in range(cols):
            cell = table.cell(r, c)
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.07)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.space_after = Pt(0)
            p.line_spacing = 1.0
            run = p.add_run()
            run.text = str(data[r][c])
            if r == 0:
                _apply_font(run, header_size or font_size, True, WHITE)
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY
            else:
                is_hl = r in highlight_rows
                bold = (first_col_bold and c == 0) or is_hl
                _apply_font(run, font_size, bold, NAVY if bold else GRAY)
                cell.fill.solid()
                if is_hl:
                    cell.fill.fore_color.rgb = highlight_fill
                else:
                    cell.fill.fore_color.rgb = WHITE if r % 2 == 1 else ICE
    return table


def chips_row(slide, y, items, h=0.62, fill=LIGHT, color=NAVY, size=12.5,
              margin=X0, full=FULL, gap=0.2, radius=0.22, sub_size=10):
    n = len(items)
    w = (full - gap * (n - 1)) / n
    for i, item in enumerate(items):
        x = margin + i * (w + gap)
        if isinstance(item, tuple):
            chip(slide, x, y, w, h, item[0], sub=item[1], fill=fill,
                 color=color, size=size, radius=radius, sub_size=sub_size)
        else:
            chip(slide, x, y, w, h, item, fill=fill, color=color,
                 size=size, radius=radius)


def flow_row(slide, y, h, items, margin=X0, full=FULL, arrow_w=0.3,
             fill=LIGHT, color=NAVY, size=12.5, sub_size=10):
    """items: list of (text, sub). Draws chip -> chip -> ... horizontally."""
    n = len(items)
    chip_w = (full - arrow_w * (n - 1)) / n
    x = margin
    for i, (text, sub) in enumerate(items):
        chip(slide, x, y, chip_w, h, text, sub=sub, fill=fill, color=color,
             size=size, sub_size=sub_size)
        x += chip_w
        if i < n - 1:
            arrow(slide, x + 0.04, y + h / 2 - 0.11, arrow_w - 0.08, 0.22)
            x += arrow_w


def new_slide():
    return prs.slides.add_slide(BLANK)


def picture(slide, name, x, y, w):
    return slide.shapes.add_picture(str(ASSETS / name), Inches(x), Inches(y),
                                    width=Inches(w))


def card(slide, x, y, w, h, title, lines, fill=ICE, title_color=NAVY,
         size=12, line_size=11, gap=6):
    box = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill, radius=0.07)
    tf = box.text_frame
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_top = Inches(0.12)
    para(tf, True, title, size=size, bold=True, color=title_color, space_after=gap)
    for i, line in enumerate(lines):
        para(tf, False, line, size=line_size, color=GRAY, space_after=gap - 1,
             line_spacing=1.12)
    return box


# ================================================================ 1 cover

s = new_slide()
add_shape(s, MSO_SHAPE.RECTANGLE, 0, 0, TOTAL_W, 7.5, NAVY)
add_shape(s, MSO_SHAPE.RECTANGLE, 0, 4.72, TOTAL_W, 0.03, BLUE)
box, tf = add_box(s, 0.95, 1.6, 11.6, 2.0)
para(tf, True, "Mandol 融合索引增强", size=40, bold=True, color=WHITE, space_after=8)
para(tf, False, "结题研讨：系统理解、设计、实现与验证", size=24, color=SKY, space_after=0)
box, tf = add_box(s, 0.95, 3.8, 11.6, 0.5)
para(tf, True, "约束下推式组合检索（Constrained Hybrid Retrieval）",
     size=16, bold=False, color=RGBColor(0x8E, 0xA9, 0xDB), space_after=0)
box, tf = add_box(s, 0.95, 5.15, 11.6, 1.3)
para(tf, True, "《大模型辅助的面向对象软件分析、设计与开发》课程大作业 ｜ 阶段 3 结题研讨",
     size=13, bold=False, color=LIGHT, space_after=6)
para(tf, False, f"汇报人：{NAME}      {DATE}", size=12,
     color=RGBColor(0x8E, 0xA9, 0xDB), space_after=0)


# ================================================================ 2 at a glance

s = new_slide()
header(s, "一页看懂：做了什么、结果如何", 2)
kpis = [
    ("203 / 211", "测试通过（tests/ ｜ 含示例工程）"),
    ("15", "新增实现模块，只改 4 个既有文件"),
    ("0.3506 → 0.4537", "LoCoMo10 recall@10（同栈对照）"),
    ("73 / 73", "宽约束查询合规（阶段 3 兜底）"),
]
for i, (big, sub) in enumerate(kpis):
    x = X0 + i * (2.97 + 0.18)
    box = add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.45, 2.97, 1.18, ICE, radius=0.08)
    tf = box.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    para(tf, True, big, size=20, bold=True, color=NAVY, align=PP_ALIGN.CENTER, space_after=2)
    para(tf, False, sub, size=9.5, color=MIDGRAY, align=PP_ALIGN.CENTER, space_after=0)

band(s, X0, 2.95, FULL, 0.95,
     "问题：约束信号来得太晚   →   方案：路由前推断 + 约束，召回前下推 candidate_uids   →   收口：宽约束兜底 · 统一入口默认 · OR/NOT 表达式层",
     size=12.5)
box, tf = add_box(s, X0, 4.15, FULL, 1.0)
para_runs(tf, True, [("三个阶段回答三个问题：", True, NAVY),
                     ("阶段 1“能不能表达”，阶段 2“能不能接入主线”，阶段 3“边界是否闭合”。", False, GRAY)],
          size=13, space_after=0)
flow_row(s, 5.25, 0.95, [
    ("系统理解", "四个对象 · S1–S9"),
    ("问题与设计", "五组新增对象"),
    ("实现", "P0–P4 · M0–M6 · 三项收口"),
    ("验证与结论", "三类证据 · 边界与遗留"),
], sub_size=9.5)
box, tf = add_box(s, X0, 6.55, FULL, 0.45)
para(tf, True, "所有数字来自仓库内测试与评测输出；合成语料只证明执行策略，真实幅度只引用 LoCoMo10 同栈对照",
     size=10.5, color=MIDGRAY, align=PP_ALIGN.CENTER, space_after=0)


# ================================================================ 3 core objects

s = new_slide()
header(s, "系统理解（一）：四个核心对象", 3)
add_table(s, X0, 1.45, FULL, [
    ["对象", "职责", "对本工作的含义"],
    ["MemoryUnit", "记忆最小单元：uid + raw_data，并提供检索文本派生视图",
     "created_time 默认空，时间实际在 raw_data[\"timestamp\"]"],
    ["SemanticMap", "唯一真相源：记忆字典、uid ↔ int_id、FAISS、空间成员、稀疏检索器",
     "典型上帝类；filter_memory_units 是 10 操作符的线性后置扫描"],
    ["MemorySpace", "只记录成员归属（哪些 uid、哪些子空间），不持有数据",
     "空间谓词的天然候选集来源"],
    ["SemanticGraph", "用 rustworkx 有向图维护记忆间关系（时序、引用、状态更新）",
     "add_relationship 是关系维护唯一入口；对外以门面包裹 SemanticMap"],
], col_widths=[2.0, 5.6, 4.53], font_size=10.5, header_size=11.5, row_height=0.62)
band(s, X0, 4.74, FULL, 0.8,
     "复用缝：BM25 / SPLADE / Cosine 均已显式支持 search(query, top_k, candidate_uids=None, space_names=None)",
     size=12.5)
box, tf = add_box(s, X0, 5.68, FULL, 1.3)
para_runs(tf, True, [("为什么这很重要：", True, ACCENT),
                     ("候选集下推不需要修改任何检索后端 —— 整个方案只沿既有签名接入，", False, GRAY),
                     ("这是唯一一条零修改缝。", True, NAVY)], size=12.5, space_after=6)
para(tf, False, "抽象基类以 **kwargs 透传，具体实现显式声明参数；下推时只多传一个 UID 集合。",
     size=11.5, color=MIDGRAY, space_after=0)


# ================================================================ 4 pipeline

s = new_slide()
header(s, "系统理解（二）：S1–S9 与三塔", 4)
flow_row(s, 1.45, 0.92, [
    ("S1 路由", "规则表 → 塔开关 + 预算"),
    ("S2–S3 召回", "三塔 × 三路后端"),
    ("S4 合并", "全池 min-max 写 ce_score"),
    ("S5–S7 裁剪", "MAD → 跨塔仲裁 → MMR"),
    ("S8–S9 输出", "统一重排 → 量化"),
], sub_size=9, size=12)
for i, (t, sub) in enumerate([
    ("分层塔", "L0 观察 → L1 摘要 → L2 洞见，三层各召回再融合"),
    ("实体关系塔", "实体空间 + 关系空间；回答“谁和谁有关”"),
    ("情景塔", "带时间戳的事件单元；回答“何时、先后”"),
]):
    x = X0 + i * (3.95 + 0.14)
    chip(s, x, 2.72, 3.95, 0.85, t, sub=sub, fill=ICE, size=12, sub_size=9)
box, tf = add_box(s, X0, 3.9, FULL, 1.9)
para_runs(tf, True, [("两个位置判断：", True, NAVY)], size=13, space_after=6)
para_runs(tf, False, [("① ", False, BLUE), ("路由只控开关与预算，不参与打分；", False, GRAY),
                      ("② ", False, BLUE), ("S4 用全池 min-max 归一化，ce_score 是池相对的 —— 池一变窄，分数就被重新拉伸。", False, GRAY)],
          size=12.5, space_after=6)
para_runs(tf, False, [("因此：", True, ACCENT),
                      ("约束若加在 S4 之后必然失效 —— 候选已被 top_k 截断，符合约束但排序靠后的记忆永远进不来。约束必须进入召回之前。", False, GRAY)],
          size=12.5, space_after=0)
band(s, X0, 6.0, FULL, 0.75,
     "约束不是“又一个过滤器”，而是塔链的召回前置条件", size=13)


# ================================================================ 5 gaps and requirements

s = new_slide()
header(s, "问题：四类能力缺口 + 一处结构缺口", 5)
add_table(s, X0, 1.42, FULL, [
    ["访问形态", "原版能力", "缺口"],
    ["语义相似", "三路召回 + RRF / 加权 / MMR + 重排", "—"],
    ["精确标识 / 空间", "uid 存取、空间成员过滤（candidate_uids 已支持子集）", "—"],
    ["属性", "filter_memory_units：10 操作符，线性扫描", "游离多态体系外；无索引、无分页"],
    ["时间", "时间戳随 payload 存储", "字符串、格式异构；无规范化、无有序索引"],
    ["关系", "GraphRetriever + 图上 BFS 能力", "与语义检索平行，不能作为附加约束"],
    ["组合查询", "无", "没有“交集 + 谓词下推”的表达与调度"],
    ["统一入口", "三塔链与 search_constrained 并行、互不调用", "约束结果不进 S4–S9（阶段 2 发现）"],
], col_widths=[2.1, 5.9, 4.13], font_size=9.8, header_size=10.5, row_height=0.5,
    highlight_rows={6, 7})
box, tf = add_box(s, X0, 5.65, FULL, 0.95)
para_runs(tf, True, [("前三条是能力问题，后两条是结构问题。", True, ACCENT),
                     ("共同指向一件事：约束信号来得太晚。", False, GRAY)], size=12.5, space_after=4)
para(tf, False, "需求：R1 表达能力 ｜ R2 正确性 ｜ R3 效率 ｜ R4 衔接与成本 ｜ R5 单入口",
     size=11.5, color=MIDGRAY, space_after=0)


# ================================================================ 6 architecture

s = new_slide()
header(s, "方案总览：约束层在路由之前，S4–S9 原样执行", 6)
picture(s, "fig-03-architecture.png", 0.45, 1.5, 8.55)
box, tf = add_box(s, 9.25, 1.55, 3.55, 4.9)
para(tf, True, "读图提示", size=12.5, bold=True, color=NAVY, space_after=8)
for i, (t, body) in enumerate([
    ("上层", "推断或显式声明 → QueryConstraints"),
    ("中层", "四类 Resolver × 三类索引，交集为 CandidateSet"),
    ("下层", "candidate_uids 与本塔空间求交后进入塔链"),
    ("不变", "没有新增召回源，三路后端零修改"),
]):
    para_runs(tf, False, [("· ", False, BLUE), (t + "：", True, NAVY), (body, False, GRAY)],
              size=11, space_after=8, line_spacing=1.15)
para(tf, False, "双轨多态：Resolver 与 Index 都只产出 CandidateSet，Planner 只消费它。",
     size=10.5, color=MIDGRAY, space_after=0)
band(s, 0.45, 6.55, 8.55, 0.5, "候选集在召回前进入，之后完整走 S4–S9", size=11.5, fill=BLUE)


# ================================================================ 7 new objects 1

s = new_slide()
header(s, "新增对象（一）：值对象与解析策略族", 7)
add_table(s, X0, 1.4, FULL, [
    ["对象", "位置", "职责"],
    ["TimeRange", "query_constraints.py:15", "闭区间时间窗 + 字段名；is_unbounded 表示两侧不限"],
    ["RelationConstraint", "query_constraints.py:46", "图上邻域：seed_uids + 方向 + 深度 + 关系类型"],
    ["QueryConstraints", "query_constraints.py:87", "属性 + 时间 + 关系 + 空间 + 可选 expression；is_empty() 是唯一判据"],
    ["CandidateSet", "candidate_set.py:10", "frozenset[uid] + 来源 + 总量；intersect / union / difference + selectivity"],
    ["ConstraintExecutionPlan", "planner.py:63", "candidate_set / mode / retrieval_top_k / mode_reason / dropped"],
    ["BaseConstraintResolver", "resolvers.py:91", "统一接口 resolve() → CandidateSet"],
    ["MetadataConstraintResolver", "resolvers.py:132", "属性等值/包含 → MetadataIndex；未注册字段回退线性扫描"],
    ["TimeRangeConstraintResolver", "resolvers.py:202", "时间区间 → SortedIndex 二分 + 归一化"],
    ["SpaceConstraintResolver", "resolvers.py:269", "适配器：包装既有空间成员逻辑"],
    ["RelationConstraintResolver", "resolvers.py:302", "限深 BFS，支持方向 / 深度 / 类型过滤"],
], col_widths=[2.95, 2.3, 6.88], font_size=9.8, header_size=10.5, row_height=0.44)
box, tf = add_box(s, X0, 6.35, FULL, 0.5)
para(tf, True, "四个 Resolver 实现同一契约；新增约束类型 = 新增子类，Planner 与检索层不变",
     size=10.5, color=MIDGRAY, space_after=0)


# ================================================================ 8 new objects 2

s = new_slide()
header(s, "新增对象（二）：索引族、调度与推断", 8)
add_table(s, X0, 1.38, FULL, [
    ["对象", "位置", "职责"],
    ["BaseIndex", "base_index.py:18", "add / remove / lookup → CandidateSet；estimate_selectivity、can_serve"],
    ["MetadataIndex", "metadata_index.py:57", "门面 + 工厂：按字段选策略；版本号 + 查询缓存"],
    ["HashIndex", "hash_index.py:86", "等值倒排；eq / ne / in / nin；容器值递归投影"],
    ["SortedIndex", "sorted_index.py:26", "排序数组 + bisect；gt / gte / lt / lte；区间计数即选择率"],
    ["TimestampNormalizer", "timestamp_normalizer.py:38", "多格式时间 → epoch float；索引与扫描共用"],
    ["RelationTypeIndex", "relation_type_index.py:39", "type → [edge]；随关系增删与图载入同步"],
    ["ConstraintAwarePlanner", "planner.py:86", "求交、按选择率前后置、有界扩池、回退与审计"],
    ["FallbackPolicy", "fallback.py:22", "return_empty（默认）/ drop_constraint（显式开启）"],
    ["InferenceSchema", "inference.py:82", "字段词表 + 算子白名单 + 观察值样本 + 版本令牌"],
    ["InferredConstraints", "inference.py:111", "推断结果 + confidence / source / dropped / evidence"],
    ["ConstraintInferrer", "inference.py:126", "规则抽取 → 字段绑定 → 两道闸门；纯规则、无模型调用"],
], col_widths=[2.95, 2.5, 6.68], font_size=9.4, header_size=10.3, row_height=0.39)
box, tf = add_box(s, X0, 6.2, FULL, 0.5)
para(tf, True, "索引只回答“哪些 UID 满足谓词”，不参与排序；HashIndex 与 SortedIndex 可互换",
     size=10.5, color=MIDGRAY, space_after=0)


# ================================================================ 9 expression layer

s = new_slide()
header(s, "新增对象（三）：阶段 3 表达式层", 9)
picture(s, "fig-04-expression.png", 2.35, 1.4, 8.6)
box, tf = add_box(s, X0, 5.06, FULL, 1.95)
para_runs(tf, True, [("AST：", True, NAVY),
                     ("Expression（基类）/ MetadataPredicate / TimePredicate / SpacePredicate / And / Or / Not；ExpressionSyntaxError 对非法文法显式报错",
                      False, GRAY)], size=11.5, space_after=6)
para_runs(tf, False, [("求值：", True, NAVY),
                      ("resolve_expression 把整棵树变成 CandidateSet —— And 求交、Or 求并、Not 取“可解析语料 − 操作数”",
                       False, GRAY)], size=11.5, space_after=6)
para_runs(tf, False, [("接入：", True, NAVY),
                      ("ExpressionConstraintResolver 实现既有 resolve() 契约；parse_expression 只接受固定文法", False, GRAY)],
          size=11.5, space_after=6)
para_runs(tf, False, [("边界：", True, ACCENT),
                      ("QueryConstraints.expression 默认 None，“auto” 从不写入 → 默认路径逐字节不变；Not 的补集只会落入 too_broad，由后置兜底保证生效",
                       False, GRAY)], size=11.5, space_after=0)


# ================================================================ 10 double polymorphism

s = new_slide()
header(s, "对象结构：双轨多态，以 CandidateSet 解耦", 10)
bw, gap = 3.75, 0.44
y, h = 1.55, 3.2
x1 = X0
x2 = X0 + bw + gap
x3 = X0 + 2 * (bw + gap)

box = add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x1, y, bw, h, ICE, radius=0.06)
tf = box.text_frame
tf.margin_top = Inches(0.12)
tf.vertical_anchor = MSO_ANCHOR.TOP
para(tf, True, "约束解析多态", size=14.5, bold=True, color=NAVY, space_after=2)
para(tf, False, "BaseConstraintResolver（ABC）", size=10.5, color=MIDGRAY, space_after=8)
for t in ["MetadataConstraintResolver：属性",
          "TimeRangeConstraintResolver：时间二分",
          "RelationConstraintResolver：图 BFS",
          "SpaceConstraintResolver：空间成员"]:
    para(tf, False, "· " + t, size=11, color=GRAY, space_after=8)

box = add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x2, y + 0.6, bw, h - 1.2, LIGHT, radius=0.08)
tf = box.text_frame
tf.vertical_anchor = MSO_ANCHOR.MIDDLE
para(tf, True, "CandidateSet", size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER, space_after=2)
para(tf, False, "frozenset[uid] + 来源 + 总量", size=10.5, color=GRAY, align=PP_ALIGN.CENTER, space_after=8)
para(tf, False, "intersect / union / difference", size=10.5, color=GRAY, align=PP_ALIGN.CENTER, space_after=8)
para(tf, False, "selectivity = |S| / N", size=10.5, color=GRAY, align=PP_ALIGN.CENTER, space_after=8)
para(tf, False, "两轨解耦媒介", size=11, bold=True, color=ACCENT, align=PP_ALIGN.CENTER, space_after=0)

box = add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x3, y, bw, h, ICE, radius=0.06)
tf = box.text_frame
tf.margin_top = Inches(0.12)
tf.vertical_anchor = MSO_ANCHOR.TOP
para(tf, True, "索引实现多态", size=14.5, bold=True, color=NAVY, space_after=2)
para(tf, False, "BaseIndex（ABC）", size=10.5, color=MIDGRAY, space_after=8)
for t in ["HashIndex：等值倒排",
          "SortedIndex：epoch + bisect 区间",
          "MetadataIndex：注册 / 路由 / 缓存",
          "TimestampNormalizer：多格式 → epoch",
          "RelationTypeIndex：类型 → 边"]:
    para(tf, False, "· " + t, size=11, color=GRAY, space_after=6)

arrow(s, x1 + bw + 0.05, y + h / 2 - 0.11, gap - 0.1, 0.22, color=MIDGRAY)
arrow(s, x2 + bw + 0.05, y + h / 2 - 0.11, gap - 0.1, 0.22, color=MIDGRAY)
chips_row(s, 5.18, ["值对象隔离", "策略多态", "组合优于继承", "三路后端零修改"], h=0.6, size=12)
box, tf = add_box(s, X0, 6.05, FULL, 0.5)
para(tf, True, "新增一种约束类型不需要改索引；新增一种索引不需要改调度 —— 两条多态轴彼此独立",
     size=10.5, color=MIDGRAY, space_after=0)


# ================================================================ 11 branches and gates

s = new_slide()
header(s, "执行：五分支、两道闸门与预算", 11)
add_table(s, X0, 1.4, FULL, [
    ["分支", "条件", "行为"],
    ["none", "constraints is None、is_empty()、或闸门 A 不过", "原路由原样，与改造前逐字节等价"],
    ["space_only", "只有 space_names 且空间可寻址", "由空间反推塔并覆盖路由；不物化 UID"],
    ["filtered", "其余", "Planner 求交，按选择率 s 判闸门 B"],
    ["empty", "解析为空，或空间未挂载", "派发前短路，返回完整载荷"],
    ["too_broad", "s > 0.8", "不下推，保留候选集做后置校验（阶段 3 起真正生效）"],
], col_widths=[1.7, 4.9, 5.53], font_size=10.5, header_size=11.5, row_height=0.55,
    highlight_rows={5})
chips_row(s, 4.85, [
    ("闸门 A", "置信度 < 0.7 → 视为无约束"),
    ("闸门 B", "s > 0.8 → 不下推"),
    ("预算", "max(1, min(⌈topk/s⌉, 4·topk))"),
], h=0.72, size=12, sub_size=9.5)
box, tf = add_box(s, X0, 5.85, FULL, 0.95)
para(tf, False, "· 三塔公开入口默认 constraints=\"auto\"；空集在派发前短路，返回与正常路径一致的完整载荷。",
     size=11.5, color=GRAY, space_after=4)
para(tf, False, "· 预算只放大每塔召回，final_top_k 不放大 —— 避免“约束越紧、输出越多”。",
     size=11.5, color=GRAY, space_after=0)


# ================================================================ 12 too_broad

s = new_slide()
header(s, "阶段 3 收口（一）：宽约束的后置兜底", 12)
card(s, X0, 1.42, 5.75, 1.35, "① 盲区", [
    "阶段 2 的 too_broad 分支只记录候选集，结果校验也被跳过；",
    "73 条复核中有 10 个结果违反约束。",
], size=12, line_size=10.5)
card(s, X0, 2.9, 5.75, 1.5, "② 做法", [
    "裁剪之后、final_top_k 与重排之前，_apply_post_filter 按候选集过滤；",
    "回写 considered / kept / dropped，可审计。",
], size=12, line_size=10.5)
card(s, X0, 4.53, 5.75, 1.5, "③ 为什么不改下推", [
    "覆盖 ≥80% 语料，下推省不下检索量；",
    "还会让 BM25 IDF 与向量归一化在窄池畸变。后置只付一次集合判定。",
], size=12, line_size=10.5)
add_table(s, 6.55, 1.45, 5.58, [
    ["指标", "关闭", "默认开启"],
    ["约束命中率", "98.63%", "100%"],
    ["recall@10", "0.1507", "0.1507"],
    ["nDCG@10", "0.0697", "0.0697"],
    ["P50", "70.44 ms", "71.09 ms"],
], col_widths=[2.0, 1.7, 1.88], font_size=10.5, header_size=11, row_height=0.5,
    highlight_rows={1})
box, tf = add_box(s, 6.55, 4.15, 5.58, 1.85)
para(tf, True, "73 条选择性 >0.8 的查询", size=12, bold=True, color=NAVY, space_after=6)
para(tf, False, "17 条实际发生丢弃；平均每查询 considered 26.92 / kept 26.34 / dropped 0.58。",
     size=10.5, color=GRAY, space_after=5)
para(tf, False, "被丢的单元本就不在证据集内，因此 recall / nDCG 完全不变；P50 +0.65 ms 与一次集合判定的预期一致。",
     size=10.5, color=GRAY, space_after=0)
band(s, X0, 6.3, FULL, 0.6,
     "回滚开关：TripleTowerConfig.constraint_post_filter=False —— 关闭后恢复旧行为",
     size=11.5, fill=BLUE)


# ================================================================ 13 unified entry

s = new_slide()
header(s, "阶段 3 收口（二）：统一入口默认打开", 13)
flow_row(s, 1.5, 0.95, [
    ("调用方", "search_constrained(use_unified=True)"),
    ("三条件检查", "显式约束 · 未覆盖 Planner 参数 · 有塔布局"),
    ("塔链", "tri_tower_search_quantification"),
], size=12, sub_size=9.5)
for i, (t, sub) in enumerate([
    ("显式约束", "调用方传入 QueryConstraints，而不是 None"),
    ("参数未覆盖", "未传 prefilter_selectivity_threshold / fallback_policy"),
    ("图有塔布局", "_has_tower_layout() 为真"),
]):
    x = X0 + i * (3.95 + 0.14)
    chip(s, x, 2.8, 3.95, 0.95, t, sub=sub, fill=ICE, size=12, sub_size=9)
box, tf = add_box(s, X0, 4.0, FULL, 1.55)
para_runs(tf, True, [("为什么需要第三条：", True, ACCENT),
                     ("53 项 Planner 测试把单元放在自定义空间；无条件委托会让它们全部返回空。", False, GRAY)],
          size=12.5, space_after=6)
para_runs(tf, False, [("结果：", True, NAVY),
                      ("塔布局门让这类图自动留在 Planner 路径，", False, GRAY),
                      ("53 项测试一行未改", True, NAVY),
                      ("；正常三塔图则走统一入口，约束在召回前进入。", False, GRAY)], size=12.5, space_after=6)
para(tf, False, "回滚：use_unified=False 即恢复旧路径；无塔布局时自动回退，无需配置。",
     size=11, color=MIDGRAY, space_after=0)
band(s, X0, 5.95, FULL, 0.7,
     "入口收敛不是“翻一个默认值”，而是一次带兼容门控的行为切换", size=12.5)


# ================================================================ 14 implementation

s = new_slide()
header(s, "实现路线：三个阶段与用例增长", 14)
picture(s, "fig-01-stages.png", 1.55, 1.4, 10.2)
for i, (t, body) in enumerate([
    ("阶段 1 ｜ P0–P4", "约束层：骨架 → 索引 → 关系 BFS → 调度 → 一致性评审；34 → 103 项"),
    ("阶段 2 ｜ M0–M6", "统一入口：规则抽取 → 五分支 → 塔内下推 → 分塔 MAD → gold 评测；144 → 162 项"),
    ("阶段 3 ｜ 三项收口", "宽约束兜底 · 默认委托 · 表达式层；新增 41 项，tests/ 203 项"),
]):
    x = X0 + i * (3.95 + 0.14)
    card(s, x, 5.05, 3.95, 1.55, t, [body], size=11.5, line_size=10, gap=4)
box, tf = add_box(s, X0, 6.7, FULL, 0.35)
para(tf, True, "用例数对应被固化的契约数量，不是目标本身；原版 tests/ 只有一个分层缓存文件。",
     size=9.5, color=MIDGRAY, space_after=0)


# ================================================================ 15 verification method

s = new_slide()
header(s, "验证方法：三类证据各回答一个问题", 15)
for i, (t, lines, color) in enumerate([
    ("测试（203 项）", ["回答：行为契约有没有被破坏", "全离线：确定性假嵌入 + 真实 FAISS / BM25", "不能证明效果"], NAVY),
    ("合成语料", ["回答：执行策略是否按设计生效", "确定性假编码器，10 条合成查询", "数字不外推到真实语义"], BLUE),
    ("LoCoMo10", ["回答：真实数据上的幅度是多少", "1,476 条同栈查询，共用 S4–S9", "不把 0.4537 当作系统上限"], ACCENT),
]):
    x = X0 + i * (3.95 + 0.14)
    box = add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.45, 3.95, 2.6, ICE, radius=0.07)
    tf = box.text_frame
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_top = Inches(0.16)
    para(tf, True, t, size=13.5, bold=True, color=color, space_after=10)
    for line in lines:
        para(tf, False, "· " + line, size=11, color=GRAY, space_after=8, line_spacing=1.15)
band(s, X0, 4.35, FULL, 0.8,
     "三类不能互相替代：测试通过 ≠ 效果得到证明；合成提升 ≠ 真实语义质量", size=13)
box, tf = add_box(s, X0, 5.45, FULL, 1.0)
para_runs(tf, True, [("口径：", True, NAVY),
                     ("合成语料数字用确定性假编码器，只证明执行策略；真实语义结论只引用 LoCoMo10 同栈对照；LongMemEval 未运行，绝对召回与语义质量不外推。",
                      False, GRAY)], size=11.5, space_after=0)


# ================================================================ 16 tests + synthetic

s = new_slide()
header(s, "验证（一）：测试结果与合成基准", 16)
add_table(s, X0, 1.42, 6.55, [
    ["验证项", "结果"],
    ["全量测试", "203 passed, 4 warnings"],
    ["含示例工程", "211 passed"],
    ["表达式层", "27 passed"],
    ["跨路径等价性", "11 passed"],
    ["受约束检索（未改）", "53 passed"],
], col_widths=[2.55, 4.0], font_size=10.2, header_size=11, row_height=0.42)
add_table(s, 7.4, 1.42, 5.33, [
    ["段", "场景", "加速"],
    ["A", "元数据等值（1/40）", "81–85×"],
    ["B", "时间区间（30/366 天）", "85–87×"],
    ["C", "关系一跳（E=2000）", "41–65×"],
    ["D", "按关系类型取边", "3.8–5.9×"],
], col_widths=[0.6, 3.1, 1.63], font_size=10.2, header_size=11, row_height=0.42)
box, tf = add_box(s, X0, 4.02, FULL, 1.8)
para_runs(tf, True, [("解析层：", True, NAVY),
                     ("2000 单元 / 40 说话人 / 10 空间 / 2000 边，不含编码与向量检索；亚毫秒级计时抖动大，只看数量级。", False, GRAY)],
          size=11.5, space_after=8)
para_runs(tf, False, [("端到端（cosine 后端，10 条合成查询）：", True, NAVY)], size=11.5, space_after=4)
para(tf, False, "高选择画像 recall@10 16.7% → 100%（P50 持平 8.07 → 8.09 ms）；宽约束 51.0% → 100%（P50 +1.5 ms）。",
     size=11.5, color=GRAY, space_after=0)
band(s, X0, 5.45, FULL, 0.75,
     "这组数字说明收益在召回，不在时延；“约束下推一定又快又准”只在强选择性下成立", size=12.5, fill=BLUE)


# ================================================================ 17 locomo

s = new_slide()
header(s, "验证（二）：LoCoMo10 同栈对照", 17)
for i, (name, sub, fill, color) in enumerate([
    ("(a) 纯语义", "recall 0.3506 ｜ nDCG 0.2236 ｜ P50 75.1 ms", ICE, NAVY),
    ("(b) 语义 + 线性后置", "recall 0.4181 ｜ nDCG 0.2777 ｜ P50 96.9 ms", ICE, NAVY),
    ("(c) 本方案（下推 + 兜底）", "recall 0.4537 ｜ nDCG 0.2963 ｜ P50 67.5 ms", LIGHT, NAVY),
]):
    x = X0 + i * (3.95 + 0.14)
    chip(s, x, 1.42, 3.95, 0.85, name, sub=sub, fill=fill, color=color, size=11.5, sub_size=9)
picture(s, "fig-02-locomo.png", 1.1, 2.5, 11.1)
box, tf = add_box(s, X0, 6.35, FULL, 0.65)
para_runs(tf, True, [("相对 (b)：", True, ACCENT),
                     ("recall +8.5%，nDCG +6.7%，P50 −30.3%；相对 (a)：recall +29.4%，nDCG +32.5%，P50 −10.1%。", False, GRAY)],
          size=11.5, space_after=0)
para(tf, False, "三组查询共用同一流水线，只做同条件横向比较；逐对话 10/10 下推不低于后置，9/10 严格更高。",
     size=10, color=MIDGRAY, space_after=0)


# ================================================================ 18 too_broad eval

s = new_slide()
header(s, "验证（三）：宽约束兜底与阈值标定", 18)
add_table(s, X0, 1.45, 6.3, [
    ["指标", "关闭", "开启（默认）"],
    ["约束命中率", "98.63%", "100%"],
    ["recall@10", "0.1507", "0.1507"],
    ["nDCG@10", "0.0697", "0.0697"],
    ["空结果率", "0", "0"],
    ["平均返回条数", "10.0", "10.0"],
    ["P50", "70.44 ms", "71.09 ms"],
], col_widths=[2.1, 1.9, 2.3], font_size=10, header_size=10.8, row_height=0.5,
    highlight_rows={1})
box, tf = add_box(s, 7.15, 1.5, 5.6, 3.9)
para(tf, True, "阈值标定（16,236 个样本）", size=12.5, bold=True, color=NAVY, space_after=8)
for t in [
    "候选集内检索在每个选择性桶都不慢于“全库 top-100 + 线性过滤”（s≈0.48：27.6 vs 29.9 ms）。",
    "填充率交叉点精确落在 s ≈ 1/pool_factor = 0.1。",
    "保留 0.2 阈值，但它只作用于遗留 search_constrained 路径。",
    "统一入口真正生效的是 0.8 的 too_broad 门。",
]:
    para(tf, False, "· " + t, size=11, color=GRAY, space_after=9, line_spacing=1.15)
band(s, X0, 5.4, FULL, 0.72,
     "口径：73 条时间约束只覆盖一种约束类型，不能外推为所有约束类型", size=12)


# ================================================================ 19 corrections

s = new_slide()
header(s, "判断修正：设计期假设 vs 实际结果", 19)
add_table(s, X0, 1.4, FULL, [
    ["#", "原判断 / 设计期假设", "实际结果", "修正后的判断"],
    ["1", "系统有两条互不调用的入口", "共用同一 MultiRetriever，差别只是入参", "入口不闭合，不是两套检索"],
    ["2", "约束下推既提召回又降时延", "高选择 P50 持平；宽约束 +1.5 ms", "收益在召回；时延只在避免无效比对的画像上成立"],
    ["4", "TripleTowerRetriever 接上即可", "原版零调用方；六处白名单丢弃 candidate_uids", "这是主线改造，不是接线"],
    ["9", "入口收敛翻默认即可", "53 项 Planner 测试锁定顺序与回退语义", "塔布局门控翻转，测试一行未改"],
    ["11", "宽约束视作无约束可接受", "73 条复核，10 个结果违反约束", "裁剪后按候选集兜底；73/73 合规"],
    ["12", "OR/NOT 并入扁平 AND", "改默认语义会改写既有断言", "独立表达式层，默认关闭"],
    ["13", "use_unified=True 委托所有图", "自定义空间图会返回空集", "_has_tower_layout() 门控"],
], col_widths=[0.55, 3.6, 4.6, 3.38], font_size=9.2, header_size=10, row_height=0.6)
box, tf = add_box(s, X0, 6.15, FULL, 0.55)
para(tf, True, "三个阶段累计记录 37 条判断，最终只有“复用 candidate_uids”一条以原样采纳；其余被修正或驳回。",
     size=10.5, color=MIDGRAY, space_after=0)


# ================================================================ 20 boundaries

s = new_slide()
header(s, "边界与遗留：哪些结论不成立", 20)
box, tf = add_box(s, X0, 1.45, 5.9, 3.2)
para(tf, True, "不可外推的边界", size=13.5, bold=True, color=NAVY, space_after=8)
for t in [
    "跨数据集：LongMemEval 未运行；LoCoMo10 结论不外推。",
    "绝对召回：无重排 / SPLADE，0.45 不代表系统上限。",
    "规模：语料 ≤1,019 单元，固定开销占主导；倍数不可外推。",
    "推断覆盖：gold 未覆盖长尾措辞、OR/NOT 与关系约束。",
    "too_broad 补测：只覆盖 73 条时间约束。",
]:
    para(tf, False, "· " + t, size=11, color=GRAY, space_after=9, line_spacing=1.15)
box, tf = add_box(s, 6.75, 1.45, 6.0, 3.2)
para(tf, True, "遗留工作", size=13.5, bold=True, color=ACCENT, space_after=8)
for t in [
    "LongMemEval：单用户、日期集中，不产生有效对照。",
    "冷层索引持久化：重启补建为 O(冷数据量)。",
    "表达式覆盖率：关系叶子仍走扁平 AND；长尾错误率未估计。",
    "断链 API：edge_bfs_search / get_relevant_nodes 保持未实现。",
    "窄池裁剪：分塔 MAD 默认关闭，保留率未做 A/B。",
]:
    para(tf, False, "· " + t, size=11, color=GRAY, space_after=9, line_spacing=1.15)
band(s, X0, 4.3, FULL, 0.8,
     "证据范围：LoCoMo10 ｜ 10 段对话 ｜ 1,476 条同栈查询；未覆盖 LongMemEval、SPLADE 与跨数据集标定",
     size=11.5, fill=ICE, color=NAVY)
band(s, X0, 5.55, FULL, 0.6,
     "可以主张的是“同栈下约束位置带来的差值”，不是系统上限", size=11.5, fill=BLUE)


# ================================================================ 21 conclusion

s = new_slide()
header(s, "结论", 21)
items = [
    ("系统理解", "九段串联的三塔检索链；路由只控开关与预算，合并用全池 min-max，三级裁剪只做减法。约束加在 S4 之后必然失效。"),
    ("问题", "并集语义、裁剪不可逆、塔优先级碾压，共同指向“约束信号来得太晚”；约束层落地后又暴露入口不闭合。"),
    ("设计", "路由之前加“推断 + 约束”；新增对象按值对象、Resolver、索引、调度、表达式五组组织；既有类只做组合式改造。"),
    ("实现", "三个阶段，P0–P4 / M0–M6 共 12 项里程碑 + 三项收口；tests/ 203 项、含示例工程 211 项；新增 15 个模块，只改 4 个文件。"),
    ("验证", "合成语料证明执行策略，LoCoMo10 给出真实幅度；宽约束兜底把 73 条查询命中率提到 100%，代价是 P50 +0.65 ms。"),
]
box, tf = add_box(s, X0, 1.4, FULL, 3.6)
for i, (t, body) in enumerate(items):
    para_runs(tf, i == 0, [(f"{i+1}. ", True, ACCENT), (t + "：", True, NAVY), (body, False, GRAY)],
              size=12.5, space_after=13, line_spacing=1.2)
chips_row(s, 4.55, [
    ("可组合", "交集 + 谓词下推"),
    ("可调度", "选择率闸门 + 回退策略"),
    ("可审计", "plan.mode_reason + 计数"),
], h=0.82, size=12.5, sub_size=10)
band(s, X0, 5.75, FULL, 0.95,
     "把分散的属性、时间与图能力统一为可组合、可调度、可审计的约束层；让约束成为塔链的召回前置条件，并让“约束为空”的路径保持逐字节不变",
     size=12)
box, tf = add_box(s, X0, 6.85, FULL, 0.4)
para(tf, True, "谢谢 —— 欢迎提问", size=12, bold=True, color=MIDGRAY, align=PP_ALIGN.CENTER, space_after=0)


# ================================================================ B1 modules

s = new_slide()
header(s, "备用页 B1：新增模块清单（15 个）", 22, backup=True)
add_table(s, X0, 1.32, FULL, [
    ["模块", "职责"],
    ["constraints/__init__.py", "公开导出值对象、Resolver 族、Planner、回退与表达式层"],
    ["query_constraints.py", "TimeRange / RelationConstraint / QueryConstraints 值对象"],
    ["candidate_set.py", "候选集代数与选择性估计"],
    ["resolvers.py", "BaseConstraintResolver 与四个子类"],
    ["planner.py", "ConstraintAwarePlanner 与 ConstraintExecutionPlan"],
    ["fallback.py", "FallbackPolicy 与 return_empty / drop_constraint 常量"],
    ["inference.py", "InferenceSchema / InferredConstraints / ConstraintInferrer"],
    ["expression.py", "AST 六节点、求值、适配器与保守解析器"],
    ["indexes/__init__.py", "索引族公开导出"],
    ["base_index.py", "BaseIndex 契约"],
    ["hash_index.py", "等值倒排与容器值投影"],
    ["sorted_index.py", "排序区间索引"],
    ["metadata_index.py", "字段注册、策略路由与查询缓存"],
    ["timestamp_normalizer.py", "异质时间戳归一化"],
    ["core/relation_type_index.py", "关系类型倒排与图同步"],
], col_widths=[3.6, 8.53], font_size=9.4, header_size=10.2, row_height=0.345)


# ================================================================ B2 test matrix

s = new_slide()
header(s, "备用页 B2：测试矩阵（11 个文件）", 23, backup=True)
add_table(s, X0, 1.32, FULL, [
    ["文件", "项数", "覆盖内容"],
    ["test_constrained_retrieval.py", "53", "约束层主链路、四类 Resolver、Planner 前后置、回退、下推与等价性"],
    ["test_metadata_index.py", "22", "时间归一化、Hash 等值与容器投影、Sorted 区间、注册与工厂路由、缓存失效"],
    ["test_constraint_inference.py", "22", "规则抽取：时间、锚点、空间、属性观察值、uid；未注册与未观察值被丢弃"],
    ["test_rocksdb_tiered_cache.py", "20", "原版分层缓存回归 + 冷层约束索引"],
    ["test_constrained_towers.py", "17", "五分支、空集短路、空间不物化、逐塔下推、过宽后置；预算与白名单"],
    ["test_constraint_expression.py", "27", "OR/NOT 解析优先级、括号、算子映射、非法输入、集合语义、补集与兜底"],
    ["test_unified_equivalence.py", "11", "两条路径满足同一约束、不可满足都为空、无约束忽略开关、无塔布局回退"],
    ["test_unified_entry_delegation.py", "10", "委托默认值、auto 透传、显式约束与 None 分流、检索器复用"],
    ["test_constraint_evaluation.py", "9", "谓词规范化、分类型 P/R/F1、空结果率、recall@k、50 条 gold 完整性"],
    ["test_relation_type_index.py", "8", "按类型查询、重复类型去重、边增删、从图重建"],
    ["test_cascade_per_tower_mad.py", "4", "S5 分塔 MAD：跨池判定稳定、全局模式翻转、按塔量纲取阈值"],
], col_widths=[3.9, 0.75, 7.48], font_size=9, header_size=10, row_height=0.4)


# ================================================================ B3 code

s = new_slide()
header(s, "备用页 B3：三项收口的关键代码", 24, backup=True)
code = [
    "# 1) too_broad: keep the candidate set, do not push it into tower kwargs",
    "if selectivity > max_selectivity:",
    "    context.branch = \"too_broad\"",
    "    context.post_filter_uids = frozenset(candidate_set.uids)",
    "    info[\"post_filter\"] = {\"enabled\": False,",
    "                           \"candidate_pool\": len(candidate_set.uids)}",
    "    return context",
    "",
    "# 2) after pruning, before final_top_k / rerank",
    "selected = self._apply_post_filter(selected, constraint_ctx)",
    "final_top_k = top_k or route.final_top_k or cfg.final_top_k",
    "reranked = self._unified_rerank(selected, top_k=final_top_k, ...)",
    "",
    "# 3) gate the unified delegation on a real tower layout",
    "if (use_unified and constraints is not None",
    "        and prefilter_selectivity_threshold is None",
    "        and fallback_policy is None",
    "        and self._has_tower_layout()):",
    "    return self._get_unified_tower_retriever().tri_tower_search_quantification(...)",
]
box = add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, X0, 1.35, FULL, 3.85, ICE, radius=0.04)
tf = box.text_frame
tf.word_wrap = True
tf.vertical_anchor = MSO_ANCHOR.TOP
tf.margin_left = Inches(0.22)
tf.margin_top = Inches(0.16)
for i, line in enumerate(code):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.alignment = PP_ALIGN.LEFT
    p.space_after = Pt(0)
    p.space_before = Pt(0)
    p.line_spacing = 1.0
    run = p.add_run()
    run.text = line if line else " "
    _apply_font(run, 9.8, False, NAVY if line.startswith("#") else GRAY, font=MONO)
box, tf = add_box(s, X0, 5.3, FULL, 0.4)
para(tf, True, "片段摘自 triple_tower_retriever.py（_resolve_constraints / 主管线）与 semantic_graph.py（search_constrained）",
     size=9.5, color=MIDGRAY, space_after=0)
band(s, X0, 5.8, FULL, 0.7,
     "三处改动都带开关或前置条件：constraint_post_filter=False、expression=None 或 use_unified=False 即回到改造前路径",
     size=11, fill=ICE, color=NAVY)


# ================================================================ B4 reproduce

s = new_slide()
header(s, "备用页 B4：复现方式", 25, backup=True)
cmds = [
    "# tests/ 203 项；含 chat 共 211 项（离线，无需模型下载）",
    "./.venv/Scripts/python.exe -m pytest tests -q",
    "./.venv/Scripts/python.exe -m pytest tests examples/mandol_chat/tests -q",
    "",
    "# 约束解析 / 执行模式 / 端到端 / 维护成本（A–I 九段）",
    "./.venv/Scripts/python.exe examples/bench_constrained_retrieval.py",
    "",
    "# 统一入口三模式对比",
    "./.venv/Scripts/python.exe examples/eval_unified_entry.py --mode auto --top-k 10",
    "",
    "# LoCoMo10 三组对照（需本地 locomo10.json 与 MiniLM 权重）",
    "./.venv/Scripts/python.exe examples/eval_locomo_constraints.py \\",
    "    --top-k 10 --pool-factor 10 --out evaluation/locomo_compare.json",
    "",
    "# 宽约束兜底（73 条选择性 > 0.8 的查询）",
    "./.venv/Scripts/python.exe examples/eval_locomo_constraints.py --experiment too-broad",
]
box = add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, X0, 1.35, FULL, 4.0, ICE, radius=0.04)
tf = box.text_frame
tf.word_wrap = True
tf.vertical_anchor = MSO_ANCHOR.TOP
tf.margin_left = Inches(0.22)
tf.margin_top = Inches(0.16)
for i, line in enumerate(cmds):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.alignment = PP_ALIGN.LEFT
    p.space_after = Pt(0)
    p.line_spacing = 1.0
    run = p.add_run()
    run.text = line if line else " "
    _apply_font(run, 10, False, BLUE if line.startswith("#") else GRAY, font=MONO)
box, tf = add_box(s, X0, 5.55, FULL, 0.4)
para(tf, True, "evaluation/ 为生成物（已 gitignore）；examples/data/constraint_gold.jsonl 是测试夹具，必须入库",
     size=9.5, color=MIDGRAY, space_after=0)
band(s, X0, 6.0, FULL, 0.7,
     "前两条命令覆盖全部离线回归；其余四条分别对应解析基准、入口对比与两组 LoCoMo 实验",
     size=11, fill=ICE, color=NAVY)


# ================================================================ B5 llm usage

s = new_slide()
header(s, "备用页 B5：大模型使用说明（12 条判断）", 26, backup=True)
add_table(s, X0, 1.28, FULL, [
    ["#", "判断（摘要）", "来源", "核验方式", "判定"],
    ["1", "后置过滤复用 filter_memory_units", "模型建议", "排序遇缺字段抛错；ms_names 分支 AttributeError", "修正：改候选集成员判断"],
    ["2", "candidate_uids 三路后端已支持", "模型建议", "逐处签名核对（BM25 / SPLADE / SemanticMap）", "采纳：主复用缝"],
    ["3", "约束候选直接下推即可", "本人推断", "post 模式调用方 candidate_uids 未参与终检", "修正：两模式统一求交"],
    ["4", "HashIndex 接收标量键即可", "模型建议", "注册容器字段后不可哈希", "修正：容器递归投影"],
    ["5", "索引只需覆盖 L1 内存数据", "模型建议", "冷层换出后约束检索静默漏数据", "修正：换出保留 + 冷层补建"],
    ["6", "字段词表取注册字段即可", "模型建议", "基准数据从不注册字段，推断整体失效", "修正：注册 ∪ payload 键 ∪ uid"],
    ["7", "图遍历可作第 4 路召回", "模型建议", "入口显式剔除 GRAPH_TRAVERSAL", "驳回：只作约束源"],
    ["8", "LLM 兜底能提升抽取召回", "模型建议", "gold 集规则已 1.000；同步客户端不可取消", "移除"],
    ["9", "宽约束视作无约束可接受", "本人推断", "73 条复核，10 个结果违反约束", "修正：裁剪后兜底"],
    ["10", "use_unified=True 直接委托所有图", "模型建议", "53 项测试使用自定义空间，返回空", "修正：塔布局门"],
    ["11", "OR/NOT 并入扁平 AND", "模型建议", "改默认语义会改写既有断言", "修正：独立表达式层"],
    ["12", "Not 对全库取补即可", "模型建议", "扫描型 Resolver 产不出冷层 UID", "修正：只对 L1 取补"],
], col_widths=[0.5, 3.55, 1.25, 5.0, 1.83], font_size=8.4, header_size=9.2, row_height=0.4)
box, tf = add_box(s, X0, 6.55, FULL, 0.45)
para(tf, True, "三个阶段累计 37 条判断，最终只有“复用 candidate_uids”一条原样采纳；模型输出只作待验证假设。",
     size=9, color=MIDGRAY, space_after=0)


# ---------------------------------------------------------------- save

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(OUTPUT))
print(f"Saved: {OUTPUT} | slides: {len(prs.slides)}")
