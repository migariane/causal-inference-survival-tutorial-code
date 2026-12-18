#!/usr/bin/env python3
"""Build qmd/manuscript.qmd from the Overleaf source main.tex.

The LaTeX source is the single source of truth. This script:

1. copies references.bib and the figures next to the .qmd file;
2. turns every code box (rcode / pycode) into a Quarto code chunk, and
   keeps the recorded output of boxes that are not run during rendering;
3. turns figures and tables into Markdown with Quarto cross-references;
4. converts the remaining prose with Pandoc (LaTeX to Markdown).

Run it from anywhere:  python3 qmd/build_qmd.py
"""
import pathlib
import re
import shutil
import subprocess

HERE = pathlib.Path(__file__).resolve().parent     # .../qmd
ROOT = HERE.parent                                 # repository root
SRC = ROOT / "main.tex"
OUT = HERE / "manuscript.qmd"

# Boxes that are shown but not executed while rendering:
#   17 = 200-cohort replication (about 30 minutes), 18 = figures from its output.
NOT_RUN = {"18", "19", "20"}


def balanced(s, i):
    """Return (content, index_after_close) for the brace group starting at s[i]."""
    assert s[i] == "{", s[i:i + 40]
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces")


def pandoc(latex):
    """LaTeX fragment to Markdown with Pandoc."""
    result = subprocess.run(
        ["pandoc", "-f", "latex-auto_identifiers", "-t",
         "markdown-auto_identifiers-header_attributes-raw_attribute",
         "--wrap=none"],
        input=latex, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def strip_minipage(text):
    """Table headers use minipage wrappers only to set line breaks; unwrap them."""
    pattern = re.compile(
        r"\\begin\{minipage\}\[[a-z]\]\{\\linewidth\}(?:\\raggedright)?\s*"
        r"(.*?)\s*\\end\{minipage\}", re.S)
    return pattern.sub(lambda m: m.group(1).replace("\n", " "), text)


def simple_tabular(tab):
    """Replace a complicated column specification by plain 'l' columns."""
    start = tab.index(r"\begin{tabular}") + len(r"\begin{tabular}")
    _, after_spec = balanced(tab, start)               # skip the old spec
    body = tab[after_spec:tab.rindex(r"\end{tabular}")]
    first_row = re.split(r"\\\\", body.split(r"\midrule")[0].split(r"\toprule")[-1])[0]
    ncols = first_row.count("&") + 1
    if "\\midrule" in body:
        header = body.split(r"\midrule")[0].split(r"\toprule")[-1]
        ncols = max(ncols, header.count("&") + 1)
    return (r"\begin{tabular}{" + "l" * ncols + "}" + body + r"\end{tabular}")


TABLE_COUNT = [0]


def convert_table(block):
    """A table* environment to a Pipe or Grid Markdown table with a caption."""
    tab = block[block.index(r"\begin{tabular}"):block.rindex(r"\end{tabular}") + len(r"\end{tabular}")]
    md = pandoc(simple_tabular(strip_minipage(tab)))
    if r"\caption{" not in block:          # unnumbered table, as in the source
        return md
    cap_start = block.index(r"\caption{") + len(r"\caption")
    caption, _ = balanced(block, cap_start)
    TABLE_COUNT[0] += 1
    return md + "\n\n: " + pandoc(caption).replace("\n", " ") + " {#tbl-%d}" % TABLE_COUNT[0]


def convert_figure(block, number):
    """A figure environment to a Markdown image with a caption."""
    cap_start = block.index(r"\caption{") + len(r"\caption")
    caption, _ = balanced(block, cap_start)
    path = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", block).group(1)
    path = path.replace("causal_survival/", "figures/")
    return "![%s](%s){#fig-%d}" % (pandoc(caption).replace("\n", " "), path, number)


def chunk(lang, n, title, body, evaluate):
    """A Quarto code chunk for box n. Boxes not run are shown with their output."""
    head = "```{%s}\n#| label: box-%s\n#| eval: %s\n" % (
        lang, n, "true" if evaluate else "false")
    return "**Box %s. %s**\n\n%s%s\n```\n" % (n, title, head, body.rstrip())


def output_block(n, caption, text):
    """Recorded output of a box that is not executed during rendering."""
    return ("**Output %s. %s**\n\n```text\n%s\n```\n" % (n, caption, text.rstrip()))


def main():
    tex = SRC.read_text(encoding="utf-8")
    # ---- Front matter --------------------------------------------------------
    title = balanced(tex, tex.index(r"\title{") + len(r"\title"))[0]
    abs_start = tex.index(r"\abstract[ABSTRACT]{") + len(r"\abstract[ABSTRACT]")
    abstract = pandoc(balanced(tex, abs_start)[0])
    kw_start = tex.index(r"\keywords{") + len(r"\keywords")
    keywords = balanced(tex, kw_start)[0]

    body_start = tex.index(r"\section{Introduction}")
    body_end = tex.index(r"\bibliography{references}")
    body = tex[body_start:body_end]

    # ---- Blocks that need their own handling ---------------------------------
    blocks = {}          # placeholder index -> Markdown

    def store(markdown):
        key = len(blocks)
        blocks[key] = markdown
        return "\n\nQBLOCK%d\n\n" % key

    # Outputs are attached to the preceding code box (routputcaption is set first).
    out_pat = re.compile(
        r"\\routputcaption\{\}\{([^}]*)\}\s*\\begin\{routputrefB?\}\[label=\{out:(\d+[a-z]?|B\.?\d+)\}\]\n"
        r"(.*?)\n\\end\{routputrefB?\}", re.S)
    out_text = {m.group(2): (m.group(1), m.group(3)) for m in out_pat.finditer(body)}

    code_pat = re.compile(
        r"\\begin\{(rcode|pycode)\}\[label=\{box:(\d+[a-z]?|B\.?\d+)\}\]\{([^}]*)\}\n(.*?)\n\\end\{\1\}",
        re.S)
    # Replace each code box with a placeholder; the matching output block is
    # removed from the flow and used only if the box is not executed.
    pieces = []
    pos = 0
    token_pat = re.compile(
        r"\\begin\{(?:rcode|pycode)\}.*?\\end\{(?:rcode|pycode)\}"
        r"|\\routputcaption\{\}\{[^}]*\}\s*\\begin\{routputrefB?\}.*?\\end\{routputrefB?\}"
        r"|\\begin\{figure\*?\}.*?\\end\{figure\*?\}"
        r"|\\begin\{table\*?\}.*?\\end\{table\*?\}", re.S)
    figure_count = 0
    for m in token_pat.finditer(body):
        pieces.append(body[pos:m.start()])
        text = m.group(0)
        if text.startswith(r"\begin{rcode}") or text.startswith(r"\begin{pycode}"):
            cm = code_pat.match(text)
            kind, n, title_text, code = cm.group(1), cm.group(2), cm.group(3), cm.group(4)
            lang = "r" if kind == "rcode" else "python"
            evaluate = n not in NOT_RUN
            markdown = chunk(lang, n, title_text, code, evaluate)
            if not evaluate and n in out_text:
                caption, recorded = out_text[n]
                markdown += "\n" + output_block(n, caption, recorded)
            pieces.append(store(markdown))
        elif text.startswith(r"\routputcaption"):
            pieces.append("")               # output is emitted with its code box
        elif text.startswith(r"\begin{figure"):
            figure_count += 1
            pieces.append(store(convert_figure(text, figure_count)))
        else:
            pieces.append(store(convert_table(text)))
        pos = m.end()
    pieces.append(body[pos:])
    prose = "".join(pieces)

    # Appendix headings are not numbered; \appendix is a LaTeX-only command.
    prose = prose.replace(r"\appendix", "")
    prose = re.sub(r"\\label\{[^}]*\}", "", prose)
    prose = prose.replace(r"\raggedbottom", "")

    markdown = pandoc(prose)
    for key, block in blocks.items():
        markdown = markdown.replace("QBLOCK%d" % key, block, 1)
    markdown = re.sub(r"(?m)^(#{1,2} (?:Complete reproducible R|Python\b).*?)\s*$",
                      r"\1 {.unnumbered}", markdown)
    markdown = re.sub(r"\n{3,}", "\n\n", markdown)

    # ---- Quarto header -------------------------------------------------------
    header = """---
title: "%s"
subtitle: "A tutorial with reproducible R and Python code"
author:
  - name: "Miguel Angel Luque-Fernandez"
    orcid: 0000-0001-6683-5164
    affiliations:
      - name: "Department of Statistics and Operations Research, University of Granada, Granada, Spain"
    email: "mluquefe@ugr.es"
abstract: |
  %s
keywords: [%s]
bibliography: references.bib
number-sections: true
execute:
  echo: true
  warning: false
  message: false
format:
  html:
    toc: true
    toc-depth: 2
    embed-resources: true
    code-fold: false
  pdf:
    pdf-engine: xelatex
    documentclass: article
    toc: false
    number-sections: true
    geometry: margin=2.2cm
    fontsize: 10pt
---

""" % (title.replace('"', "'"), abstract.replace("\n", "\n  "),
       ", ".join(k.strip().rstrip(".") for k in keywords.split(";")))

    OUT.write_text(header + markdown + "\n", encoding="utf-8")

    # ---- Inputs next to the .qmd file ----------------------------------------
    shutil.copy(ROOT / "references.bib", HERE / "references.bib")
    (HERE / "figures").mkdir(exist_ok=True)
    for png in (ROOT / "causal_survival").glob("*.png"):
        shutil.copy(png, HERE / "figures" / png.name)
    print("wrote", OUT, "with", len(blocks), "blocks")


if __name__ == "__main__":
    main()
