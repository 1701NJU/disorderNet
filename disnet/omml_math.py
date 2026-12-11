#!/usr/bin/env python3
"""
Pure-Python Native Microsoft Word OMML (<m:oMath> / <m:oMathPara>) Converter
from standard LaTeX math strings (`disnet/omml_math.py`).

Produces genuine editable Word equations (zero visible `$...$`, `\mathrm`, `\frac`, etc.!)
compatible with Microsoft Word on Windows/macOS and MathType's `Convert Equations`.
"""

import re
from lxml import etree

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
NSMAP = {"w": W_NS, "m": M_NS}


def _m(tag, **attrib):
    el = etree.Element(f"{{{M_NS}}}{tag}", nsmap=NSMAP)
    for k, v in attrib.items():
        el.set(f"{{{M_NS}}}{k}", v)
    return el


def _w(tag, **attrib):
    el = etree.Element(f"{{{W_NS}}}{tag}", nsmap=NSMAP)
    for k, v in attrib.items():
        el.set(f"{{{W_NS}}}{k}", v)
    return el


# Comprehensive symbol table (Greek, operators, relations, arrows, bold/calligraphic)
SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "iota": "ι", "kappa": "κ", "lambda": "λ",
    "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ",
    "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "times": "×", "cdot": "·", "pm": "±", "mp": "∓", "div": "÷",
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "neq": "≠", "ne": "≠",
    "approx": "≈", "equiv": "≡", "sim": "∼", "simeq": "≃", "propto": "∝",
    "succeq": "⪰", "preceq": "⪯", "in": "∈", "notin": "∉", "subset": "⊂", "subseteq": "⊆",
    "infty": "∞", "partial": "∂", "nabla": "∇", "top": "⊤", "perp": "⊥",
    "to": "→", "rightarrow": "→", "leftarrow": "←", "leftrightarrow": "↔", "Rightarrow": "⇒",
    "ell": "ℓ", "circ": "∘", "degree": "°", "AA": "Å", "ldots": "…", "cdots": "⋯",
    "quad": "\u2001", "qquad": "\u2001\u2001", ",": "\u2009", " ": " ", ";": "\u2005",
    "|": "‖", "{": "{", "}": "}", "%": "%", "_": "_", "&": "&",
}

UPRIGHT_FUNCS = {
    "ln", "log", "exp", "sin", "cos", "tan", "min", "max", "arg", "det", "tr", "diag",
    "softplus", "sigmoid", "logit", "tanh", "mean", "std", "var", "sign", "EF", "MAE",
    "RMSE", "AUROC", "ECE", "FPR", "RMSD", "SMD", "KS", "IQR",
}

MATHBB = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "E": "𝔼", "P": "ℙ", "I": "𝕀"}
MATHCAL = {"G": "𝒢", "P": "𝒫", "D": "𝒟", "L": "ℒ", "N": "𝒩", "O": "𝒪", "S": "𝒮", "X": "𝒳", "Y": "𝒴"}


def _make_run(text: str, style: str = None, font_pt: float = None):
    """Build an <m:r> math run with Cambria Math font and optional style (p=plain, b=bold, bi=bold-italic)."""
    r = _m("r")
    if style is not None:
        rPr = _m("rPr")
        sty = _m("sty", val=style)
        rPr.append(sty)
        r.append(rPr)
    wrPr = _w("rPr")
    rFonts = _w("rFonts")
    rFonts.set(f"{{{W_NS}}}ascii", "Cambria Math")
    rFonts.set(f"{{{W_NS}}}hAnsi", "Cambria Math")
    wrPr.append(rFonts)
    if font_pt is not None:
        sz = _w("sz")
        sz.set(f"{{{W_NS}}}val", str(int(round(font_pt * 2))))
        wrPr.append(sz)
    r.append(wrPr)
    t = _m("t")
    if text.startswith(" ") or text.endswith(" "):
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    r.append(t)
    return r


def _tokenize(s: str):
    tokens = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            if i + 1 < n and s[i + 1].isalpha():
                j = i + 1
                while j < n and s[j].isalpha():
                    j += 1
                tokens.append(("CMD", s[i + 1 : j]))
                i = j
            elif i + 1 < n:
                tokens.append(("CMD", s[i + 1]))
                i += 2
            else:
                i += 1
        elif c in "{}^_":
            tokens.append((c, c))
            i += 1
        elif c.isspace():
            i += 1
        else:
            tokens.append(("CHAR", c))
            i += 1
    return tokens


class _OMMLParser:
    def __init__(self, tokens, font_pt=None):
        self.toks = tokens
        self.pos = 0
        self.font_pt = font_pt

    def peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def next(self):
        t = self.toks[self.pos]
        self.pos += 1
        return t

    def parse_seq(self, stop_set=None):
        nodes = []
        while self.pos < len(self.toks):
            tt, tv = self.peek()
            if stop_set and (tt, tv) in stop_set:
                break
            if tt == "}":
                break
            if tt == "CMD" and tv == "right":
                break
            node = self.parse_atom_with_scripts()
            if node is not None:
                if isinstance(node, list):
                    nodes.extend(node)
                else:
                    nodes.append(node)
        return nodes

    def parse_group(self):
        t = self.peek()
        if t is None:
            return []
        if t[0] == "{":
            self.next()
            nodes = self.parse_seq()
            if self.peek() and self.peek()[0] == "}":
                self.next()
            return nodes
        node = self.parse_atom()
        if node is None:
            return []
        return node if isinstance(node, list) else [node]

    def parse_group_text(self):
        """Extract raw text inside a { ... } styling macro like \\mathrm{...} or \\mathbf{...}."""
        t = self.peek()
        if t is None:
            return ""
        if t[0] == "{":
            self.next()
            out = []
            depth = 1
            while self.pos < len(self.toks) and depth > 0:
                tt, tv = self.next()
                if tt == "{":
                    depth += 1
                elif tt == "}":
                    depth -= 1
                elif tt == "CMD":
                    out.append(SYMBOLS.get(tv, tv))
                else:
                    out.append(tv)
            return "".join(out)
        tt, tv = self.next()
        return SYMBOLS.get(tv, tv) if tt == "CMD" else tv

    def parse_atom_with_scripts(self):
        base = self.parse_atom()
        if base is None:
            return None
        # Handle nary operator (\sum, \prod, \int) which consumes sub/sup directly!
        if isinstance(base, tuple) and base[0] == "NARY":
            chr_val = base[1]
            sub_nodes, sup_nodes = None, None
            while self.peek() and self.peek()[0] in ("_", "^"):
                st = self.next()[0]
                g = self.parse_group()
                if st == "_":
                    sub_nodes = g
                else:
                    sup_nodes = g
            nary = _m("nary")
            nPr = _m("naryPr")
            nPr.append(_m("chr", val=chr_val))
            if sub_nodes is None:
                nPr.append(_m("subHide", val="1"))
            if sup_nodes is None:
                nPr.append(_m("supHide", val="1"))
            nary.append(nPr)
            sub_el = _m("sub")
            for x in (sub_nodes or []):
                sub_el.append(x)
            nary.append(sub_el)
            sup_el = _m("sup")
            for x in (sup_nodes or []):
                sup_el.append(x)
            nary.append(sup_el)
            e_el = _m("e")
            # Attach next single term or leave empty body if followed by delimiter/end
            if self.peek() and self.peek()[0] != "}" and not (self.peek()[0] == "CMD" and self.peek()[1] == "right"):
                nxt = self.parse_atom_with_scripts()
                if nxt is not None:
                    for x in (nxt if isinstance(nxt, list) else [nxt]):
                        e_el.append(x)
            nary.append(e_el)
            return nary

        sub_nodes, sup_nodes = None, None
        while self.peek() and self.peek()[0] in ("_", "^"):
            st = self.next()[0]
            g = self.parse_group()
            if st == "_":
                sub_nodes = g
            else:
                sup_nodes = g

        if sub_nodes is None and sup_nodes is None:
            return base

        base_list = base if isinstance(base, list) else [base]
        if sub_nodes is not None and sup_nodes is not None:
            el = _m("sSubSup")
            e_el = _m("e"); [e_el.append(x) for x in base_list]; el.append(e_el)
            s1 = _m("sub"); [s1.append(x) for x in sub_nodes]; el.append(s1)
            s2 = _m("sup"); [s2.append(x) for x in sup_nodes]; el.append(s2)
            return el
        elif sub_nodes is not None:
            el = _m("sSub")
            e_el = _m("e"); [e_el.append(x) for x in base_list]; el.append(e_el)
            s1 = _m("sub"); [s1.append(x) for x in sub_nodes]; el.append(s1)
            return el
        else:
            el = _m("sSup")
            e_el = _m("e"); [e_el.append(x) for x in base_list]; el.append(e_el)
            s2 = _m("sup"); [s2.append(x) for x in sup_nodes]; el.append(s2)
            return el

    def parse_atom(self):
        t = self.peek()
        if t is None:
            return None
        tt, tv = self.next()

        if tt == "{":
            nodes = self.parse_seq()
            if self.peek() and self.peek()[0] == "}":
                self.next()
            return nodes

        if tt == "CHAR":
            # Map ASCII hyphen-minus to proper mathematical minus sign
            ch = "−" if tv == "-" else tv
            sty = "p" if (ch.isdigit() or ch in "+−=<>()[]|,.;:/!*%") else None
            return _make_run(ch, style=sty, font_pt=self.font_pt)

        if tt == "CMD":
            if tv == "frac":
                num = self.parse_group()
                den = self.parse_group()
                f = _m("f")
                n_el = _m("num"); [n_el.append(x) for x in num]; f.append(n_el)
                d_el = _m("den"); [d_el.append(x) for x in den]; f.append(d_el)
                return f
            if tv == "sqrt":
                body = self.parse_group()
                rad = _m("rad")
                rPr = _m("radPr"); rPr.append(_m("degHide", val="1")); rad.append(rPr)
                rad.append(_m("deg"))
                e_el = _m("e"); [e_el.append(x) for x in body]; rad.append(e_el)
                return rad
            if tv in ("sum", "prod", "int"):
                cmap = {"sum": "∑", "prod": "∏", "int": "∫"}
                return ("NARY", cmap[tv])
            if tv == "left":
                # Consume opening delimiter token
                dt, dv = self.next()
                beg = SYMBOLS.get(dv, dv) if dt == "CMD" else dv
                if beg == ".":
                    beg = ""
                inner = self.parse_seq()
                end = ""
                if self.peek() and self.peek() == ("CMD", "right"):
                    self.next()
                    et, ev = self.next()
                    end = SYMBOLS.get(ev, ev) if et == "CMD" else ev
                    if end == ".":
                        end = ""
                d = _m("d")
                dPr = _m("dPr")
                dPr.append(_m("begChr", val=beg))
                dPr.append(_m("endChr", val=end))
                d.append(dPr)
                e_el = _m("e"); [e_el.append(x) for x in inner]; d.append(e_el)
                return d
            if tv in ("mathrm", "text", "operatorname"):
                txt = self.parse_group_text().replace("-", "−")
                return _make_run(txt, style="p", font_pt=self.font_pt)
            if tv in ("mathbf", "bm", "boldsymbol"):
                txt = self.parse_group_text()
                return _make_run(txt, style="b", font_pt=self.font_pt)
            if tv == "mathbb":
                txt = self.parse_group_text()
                mapped = "".join(MATHBB.get(ch, ch) for ch in txt)
                return _make_run(mapped, style="p", font_pt=self.font_pt)
            if tv == "mathcal":
                txt = self.parse_group_text()
                mapped = "".join(MATHCAL.get(ch, ch) for ch in txt)
                return _make_run(mapped, style="p", font_pt=self.font_pt)
            if tv in ("hat", "tilde", "bar", "vec"):
                acc_chr = {"hat": "\u0302", "tilde": "\u0303", "bar": "\u0304", "vec": "\u20D7"}[tv]
                body = self.parse_group()
                acc = _m("acc")
                aPr = _m("accPr"); aPr.append(_m("chr", val=acc_chr)); acc.append(aPr)
                e_el = _m("e"); [e_el.append(x) for x in body]; acc.append(e_el)
                return acc
            if tv in UPRIGHT_FUNCS:
                return _make_run(tv, style="p", font_pt=self.font_pt)
            if tv in SYMBOLS:
                sym = SYMBOLS[tv]
                sty = "p" if not sym.isalpha() or sym.isupper() else None
                return _make_run(sym, style=sty, font_pt=self.font_pt)
            # Fallback upright
            return _make_run(tv, style="p", font_pt=self.font_pt)
        return None


def latex_to_omml(tex: str, display: bool = False, font_pt: float = None):
    """Convert a LaTeX math string (without outer $ delimiters) into an <m:oMath> or <m:oMathPara> lxml element."""
    toks = _tokenize(tex.strip())
    parser = _OMMLParser(toks, font_pt=font_pt)
    nodes = parser.parse_seq()
    omath = _m("oMath")
    for n in nodes:
        omath.append(n)
    if display:
        para = _m("oMathPara")
        para.append(omath)
        return para
    return omath


def add_rich_text_with_omml(paragraph, text: str, font_name="Arial", font_pt=9.8,
                            bold=False, italic=False, color_rgb=None):
    """
    Append text containing inline `$...$` LaTeX and `**...**` bold spans into a python-docx Paragraph,
    converting every `$...$` span into a genuine native Microsoft Word OMML `<m:oMath>` equation!
    """
    from docx.shared import Pt

    # Split first by **bold** spans (which may contain inline $...$ math!), then by inline $...$ math
    for bpart in re.split(r"(\*\*[^*]+\*\*)", text):
        if not bpart:
            continue
        is_b = bold or (bpart.startswith("**") and bpart.endswith("**"))
        clean = bpart[2:-2] if (bpart.startswith("**") and bpart.endswith("**")) else bpart
        for part in re.split(r"(\$[^$]+?\$)", clean):
            if not part:
                continue
            if part.startswith("$") and part.endswith("$") and len(part) >= 2:
                om = latex_to_omml(part[1:-1], display=False, font_pt=font_pt)
                paragraph._p.append(om)
            else:
                r = paragraph.add_run(part)
                r.font.name = font_name
                r.font.size = Pt(font_pt)
                r.font.bold = is_b
                r.font.italic = italic
                if color_rgb is not None:
                    r.font.color.rgb = color_rgb


def add_display_omml_eq(paragraph, tex: str, font_pt=10.5):
    """Append a centered display equation (<m:oMathPara>) to a python-docx Paragraph."""
    om_para = latex_to_omml(tex, display=True, font_pt=font_pt)
    paragraph._p.append(om_para)
