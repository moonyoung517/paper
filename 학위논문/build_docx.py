"""
build_docx.py — 마크다운 원고를 연세대 학위논문 서식의 .docx로 변환

생성 대상: 감사의 글 → 차례 → 그림 차례 → 표 차례 → 국문요약 → 제1~7장 → 참고문헌 → ABSTRACT
표지·제출서·인준서는 양식 파일에서 직접 작성해야 하므로 포함하지 않는다.

수식은 Word 수식 편집기로 옮기기 쉽도록 그리스 문자와 연산자를 유니코드로 바꾸고,
아래첨자·위첨자는 실제 Word 서식으로 적용한다. 블록 수식은 가운데 정렬 문단으로 둔다.

실행: python3 build_docx.py
출력: 학위논문_본문.docx
"""
from __future__ import annotations

import os
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))

# 본문 조립 순서
ORDER = [
    ("_감사의글.md", True),
    ("_차례.md", True),
    ("_그림차례.md", True),
    ("_표차례.md", True),
    ("00_국문요약.md", True),
    ("01_서론.md", True),
    ("02_관련연구.md", True),
    ("03_문제정의.md", True),
    ("04_방법론.md", True),
    ("05_실험.md", True),
    ("06_고찰.md", True),
    ("07_결론.md", True),
    ("08_참고문헌.md", True),
    ("10_부록A_외부모델비교.md", True),
    ("09_영문요약.md", True),
]

BODY_FONT = "바탕"          # 국문 본문
LATIN_FONT = "Times New Roman"
BODY_PT = 11
# 줄간격 160%는 글자 크기의 1.6배(= 17.6pt)를 뜻한다.
# Word의 "배수 1.6"은 한 줄 높이(≈글자 크기의 1.2배)의 1.6배라 20% 더 벌어지므로
# "고정 값 17.6pt"로 지정한다.
LINE_SPACING = Pt(BODY_PT * 1.6)

# ── LaTeX → 유니코드 ──────────────────────────────────────────────────────
GREEK = {
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ", r"\Delta": "Δ",
    r"\epsilon": "ε", r"\varepsilon": "ε", r"\eta": "η", r"\theta": "θ",
    r"\Theta": "Θ", r"\lambda": "λ", r"\mu": "μ", r"\nu": "ν", r"\pi": "π",
    r"\rho": "ρ", r"\sigma": "σ", r"\Sigma": "Σ", r"\tau": "τ", r"\phi": "φ",
    r"\omega": "ω", r"\Omega": "Ω", r"\psi": "ψ", r"\chi": "χ", r"\zeta": "ζ",
}
OPS = {
    r"\leq": "≤", r"\le": "≤", r"\geq": "≥", r"\ge": "≥", r"\neq": "≠",
    r"\approx": "≈", r"\times": "×", r"\cdot": "·", r"\pm": "±",
    r"\in": "∈", r"\notin": "∉", r"\subset": "⊂", r"\cup": "∪", r"\cap": "∩",
    r"\to": "→", r"\rightarrow": "→", r"\leftarrow": "←", r"\propto": "∝",
    r"\infty": "∞", r"\nabla": "∇", r"\partial": "∂", r"\sum": "Σ",
    r"\prod": "Π", r"\sqrt": "√", r"\ll": "≪", r"\gg": "≫", r"\ldots": "…",
    r"\dots": "…", r"\lVert": "‖", r"\rVert": "‖", r"\|": "‖",
    r"\mathbb{R}": "ℝ", r"\mathbb{E}": "E", r"\blacksquare": "∎",
}


def strip_math(s: str) -> str:
    """수식 안의 LaTeX 명령을 유니코드로 바꾼다. 첨자 마커는 남겨 둔다."""
    for k, v in sorted({**GREEK, **OPS}.items(), key=lambda x: -len(x[0])):
        s = s.replace(k, v)
    s = re.sub(r"\\underbrace\{(.*?)\}_\{([^{}]*)\}", r"\1  [\2]", s)
    # 그룹이 뒤따르는 \명령까지 삼키지 않도록 역슬래시에서 끊고, 변화가 없을 때까지 반복
    _cmd = re.compile(r"\\(mathcal|mathbf|mathrm|text|texttt|emph|operatorname|bigl|bigr|Bigl|Bigr)\s*\{?([^{}\\]*)\}?")
    while True:
        t = _cmd.sub(r"\2", s)
        if t == s:
            break
        s = t
    s = re.sub(r"\\tag\{([^}]*)\}", r"", s)
    s = re.sub(r"\\begin\{[a-z]*\}|\\end\{[a-z]*\}", "", s)
    s = s.replace("&=", "=").replace("\\\\", " ")
    s = re.sub(r"\\(left|right|,|;|!|quad|qquad)", "", s)
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = s.replace("\\", "").replace("$", "")
    return s


#  첨자 해석은 수식($...$) 안에서만 한다. 밖에서 하면 no_3stage 같은
#  식별자의 _3 이 아래첨자로 찍힌다.
TOKEN = re.compile(r"(\*\*.+?\*\*|\$[^$]+\$|_\{[^}]*\}|\^\{[^}]*\})")
#  z^+ / z^- 처럼 부호가 윗첨자인 경우가 있어 \w 외에 +, - 도 받는다.
TOKEN_MATH = re.compile(r"(_\{[^}]*\}|\^\{[^}]*\}|[_^][\w+\-])")


def _flatten(s: str) -> str:
    """첨자 안의 첨자는 docx로 표현할 수 없으므로 표시 기호만 제거하고 붙여 쓴다."""
    s = strip_math(s)
    return re.sub(r"[_^]\{?([^{}\s]*)\}?", r"\1", s)


def add_runs(par, text: str, base_bold=False, in_math=False):
    """굵게/수식/첨자를 해석해 run 단위로 추가한다."""
    text = re.sub(r"`([^`]*)`", r"\1", text)
    pos = 0
    for m in (TOKEN_MATH if in_math else TOKEN).finditer(text):
        if m.start() > pos:
            _run(par, text[pos:m.start()], bold=base_bold)
        tok = m.group(0)
        if tok.startswith("**"):
            #  굵은 글씨 안의 $수식$과 첨자도 해석해야 하므로 재귀한다.
            add_runs(par, tok[2:-2], base_bold=True, in_math=in_math)
        elif tok.startswith("$"):
            add_runs(par, strip_math(tok[1:-1]), base_bold=base_bold, in_math=True)
        elif tok.startswith("_"):
            _run(par, _flatten(tok[2:-1] if "{" in tok else tok[1:]),
                 bold=base_bold, sub=True)
        elif tok.startswith("^"):
            _run(par, _flatten(tok[2:-1] if "{" in tok else tok[1:]),
                 bold=base_bold, sup=True)
        pos = m.end()
    if pos < len(text):
        _run(par, text[pos:], bold=base_bold)


def _run(par, txt, bold=False, sub=False, sup=False, size=None):
    if not txt:
        return
    r = par.add_run(txt)
    r.bold = bold
    r.font.name = LATIN_FONT
    r.font.size = Pt(size or BODY_PT)
    r._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    if sub:
        r.font.subscript = True
    if sup:
        r.font.superscript = True
    return r


def para(doc, text="", align=None, space_after=6, first_indent=True, bold=False,
         in_math=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = LINE_SPACING
    pf.space_after = Pt(space_after)
    if first_indent and text:
        pf.first_line_indent = Pt(BODY_PT)
    if align is not None:
        p.alignment = align
    if text:
        add_runs(p, text, base_bold=bold, in_math=in_math)
    return p


TEXT_W_CM = 14.0          # A4 21.0 - 좌우 여백 3.5 x 2


def eq_para(doc, body, num, indent_cm=0.0):
    """블록 수식 한 줄. 번호가 있으면 수식은 가운데, 번호는 오른쪽 끝에 둔다."""
    if not num:
        p = para(doc, body, align=WD_ALIGN_PARAGRAPH.CENTER,
                 space_after=6, first_indent=False, in_math=True)
        if indent_cm:
            p.paragraph_format.left_indent = Cm(indent_cm)
        return p
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = LINE_SPACING
    pf.space_after = Pt(6)
    if indent_cm:
        pf.left_indent = Cm(indent_cm)
    w = TEXT_W_CM - indent_cm
    pf.tab_stops.add_tab_stop(Cm(w / 2), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Cm(w), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run().add_tab()
    add_runs(p, body, in_math=True)
    p.add_run().add_tab()
    _run(p, "(%s)" % num)
    return p


def heading(doc, text, level):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(18 if level == 0 else 12)
    pf.space_after = Pt(10 if level == 0 else 6)
    pf.line_spacing = 1.3
    if level == 0:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    size = {0: 16, 1: 13, 2: 12}[level]
    _run(p, strip_math(re.sub(r"[*`]", "", text)), bold=True, size=size)
    return p


def add_table(doc, rows):
    cols = len(rows[0])
    t = doc.add_table(rows=len(rows), cols=cols)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, cell in enumerate(row[:cols]):
            c = t.cell(i, j)
            c.text = ""
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            txt = re.sub(r"^\*\*(.*)\*\*$", r"\1", cell.strip())
            add_runs(p, txt, base_bold=(i == 0 or cell.strip().startswith("**")))
            for r in p.runs:
                r.font.size = Pt(9.5)
    return t


# ── 마크다운 → docx ───────────────────────────────────────────────────────
def render(doc, path):
    lines = open(os.path.join(HERE, path), encoding="utf-8").read().split("\n")
    i, in_quote = 0, False
    while i < len(lines):
        s = lines[i].rstrip()

        # 표
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            rows = []
            for cells in [s] + lines[i + 2:]:
                if not cells.strip().startswith("|"):
                    break
                rows.append([c.strip() for c in cells.strip().strip("|").split("|")])
                i += 1
            i += 1
            add_table(doc, rows)
            para(doc, "", space_after=8, first_indent=False)
            continue

        # 그림
        m = re.match(r"^!\[[^\]]*\]\(([^)]+)\)", s)
        if m:
            img = os.path.join(HERE, m.group(1))
            if os.path.exists(img):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(10)
                p.paragraph_format.space_after = Pt(4)
                p.add_run().add_picture(img, width=Cm(13.0))
            i += 1
            continue

        if not s.strip():
            in_quote = False
            i += 1
            continue

        if s.startswith("# "):
            heading(doc, s[2:], 0)
        elif s.startswith("## "):
            heading(doc, s[3:], 1)
        elif s.startswith("### "):
            heading(doc, s[4:], 2)
        elif s.startswith("---"):
            pass
        elif s.startswith(">"):
            inner = s.lstrip("> ").strip()
            if "$$" in inner:                     # 인용 블록 안의 블록 수식
                chunks, j = inner, i
                while not chunks.rstrip().endswith("$$") and j + 1 < len(lines):
                    j += 1
                    chunks += " " + lines[j].lstrip("> ").strip()
                i = j
                for part in [c for c in re.split(r"\\\\", chunks.strip().strip("$")) if c.strip()]:
                    m = re.search(r"\\tag\{([^}]*)\}", part)
                    eq_para(doc, strip_math(part), m.group(1) if m else None, indent_cm=0.8)
                in_quote = True
                i += 1
                continue
            p = para(doc, inner, space_after=4, first_indent=False)
            p.paragraph_format.left_indent = Cm(0.8)
            for r in p.runs:
                r.font.size = Pt(10)
            in_quote = True
        elif re.match(r"^[-*] ", s):
            p = para(doc, s[2:], space_after=3, first_indent=False)
            p.paragraph_format.left_indent = Cm(0.7)
        elif re.match(r"^\d+\. ", s):
            p = para(doc, re.sub(r"^\d+\.\s*", "", s), space_after=3, first_indent=False)
            p.paragraph_format.left_indent = Cm(0.7)
        elif s.lstrip().startswith("$$"):
            raw = s.strip()
            if raw == "$$":                              # 여는 줄만 있는 형태
                buf, j = [], i + 1
                while j < len(lines) and lines[j].strip() != "$$":
                    buf.append(lines[j].strip()); j += 1
                i = j
                chunks = " ".join(buf)
            else:                                        # 한 줄 또는 여러 줄에 걸친 형태
                chunks, j = raw, i
                while not chunks.rstrip().endswith("$$") and j + 1 < len(lines):
                    j += 1
                    chunks += " " + lines[j].strip()
                i = j
                chunks = chunks.strip().strip("$")
            # aligned 안의 줄바꿈(\\\\)은 별도 행으로 분리
            for part in [c for c in re.split(r"\\\\\\\\", chunks) if c.strip()]:
                m = re.search(r"\\tag\{([^}]*)\}", part)
                eq_para(doc, strip_math(part), m.group(1) if m else None)
        elif re.match(r"^\*\*(표|그림) \d", s):          # 캡션
            p = para(doc, s, space_after=8, first_indent=False)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.size = Pt(10)
        elif "···" in s:                                  # 차례·표차례의 점선 항목
            p = para(doc, s, space_after=2, first_indent=False)
        else:
            # 하드랩된 여러 줄은 하나의 문단이다. 빈 줄이나 특수 블록이 나올 때까지 이어 붙인다.
            buf = [s]
            j = i + 1
            while j < len(lines):
                nxt = lines[j].rstrip()
                if not nxt.strip():
                    break
                if re.match(r"^(#{1,3} |\||>|!\[|---|\$\$|[-*] |\d+\. |\*\*(표|그림) \d)", nxt.lstrip()):
                    break
                if "···" in nxt:
                    break
                buf.append(nxt.strip())
                j += 1
            para(doc, " ".join(buf), first_indent=not in_quote)
            i = j
            continue
        i += 1


def main():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)      # A4
    sec.top_margin = sec.bottom_margin = Cm(5.3)
    sec.left_margin = sec.right_margin = Cm(3.5)

    st = doc.styles["Normal"]
    st.font.name = LATIN_FONT
    st.font.size = Pt(BODY_PT)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)

    for k, (fn, page_break) in enumerate(ORDER):
        if not os.path.exists(os.path.join(HERE, fn)):
            print(f"  [건너뜀] {fn} 없음")
            continue
        if k > 0 and page_break:
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        render(doc, fn)
        print(f"  추가: {fn}")

    out = os.path.join(HERE, "학위논문_본문.docx")
    doc.save(out)
    print(f"\n저장: {os.path.basename(out)}")


if __name__ == "__main__":
    main()
