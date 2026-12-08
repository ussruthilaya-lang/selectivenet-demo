"""Builds a printable review packet: report/review_printable.html and .pdf (the review report plus a written-feedback form).

Written for: another team who reads a printed copy and returns written feedback.
Run:  python tools/make_review_report.py   (refresh numbers)   then   python tools/make_review_pdf.py
Needs Google Chrome (used headless to print the PDF).
"""
import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHROME = [r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"]


def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", t)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    return t


def md_to_html(md):
    out, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("<!--") or not ln.strip():
            i += 1; continue
        m = re.match(r"(#{1,3}) (.*)", ln)
        if m:
            n = len(m.group(1)); out.append(f"<h{n}>{inline(m.group(2))}</h{n}>"); i += 1; continue
        m = re.match(r"!\[(.*?)\]\((.*?)\)", ln)
        if m:
            src = (ROOT / "report" / m.group(2)).resolve().as_uri(); out.append(f'<figure><img src="{src}" alt="{html.escape(m.group(1))}">'); i += 1; continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1
            rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]
            head, body = rows[0], rows[1:]
            numeric = re.compile(r"^[\s\[\]\-+–.,0-9%]*(lower|higher)?$")
            al = ["left" if j == 0 or not all(numeric.match(r[j]) for r in body) else "right" for j in range(len(head))]
            out.append("<table><thead><tr>" + "".join(f'<th style="text-align:{al[j]}">{inline(c)}</th>' for j, c in enumerate(head)) + "</tr></thead><tbody>" +
                       "".join("<tr>" + "".join(f'<td style="text-align:{al[j]}">{inline(c)}</td>' for j, c in enumerate(r)) + "</tr>" for r in body) + "</tbody></table>")
            continue
        if ln.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(lines[i][2:]); i += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>"); continue
        para = [ln]; i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"(#|\||- |!\[|<!--)", lines[i]):
            para.append(lines[i]); i += 1
        txt = " ".join(para)
        if txt.startswith("**Figure"):
            out.append(f"<figcaption>{inline(txt)}</figcaption></figure>")
        elif txt.startswith("**Table"):
            out.append(f'<p class="cap">{inline(txt)}</p>')
        else:
            out.append(f"<p>{inline(txt)}</p>")
    return "\n".join(out)


RATINGS = ["Our question is clear.", "The tables and figure are easy to read.", "Our conclusion follows from the evidence shown.", "We are honest about the limits of our setup."]
QUESTIONS = [
    ("What worked well?", "1.2in"),
    ("What was unclear or confusing (a table, a figure, a term)?", "1.2in"),
    ("What would you change or add?", "1.6in"),
]

CSS = """
@page { size: Letter; margin: 0.55in 0.65in; }
* { box-sizing: border-box; }
body { font: 9.8pt/1.4 "Segoe UI", Arial, sans-serif; color: #1b1b1b; }
h1 { font-size: 20pt; line-height: 1.2; margin: 0 0 6pt; color: #14304f; }
h2 { font-size: 12.5pt; margin: 8pt 0 3pt; color: #14304f; padding-bottom: 2pt; border-bottom: 0.8pt solid #b8c2cc; break-after: avoid; }
p { margin: 4pt 0; } p:has(+ table), p:has(+ .cap) { break-after: avoid; } ul { margin: 4pt 0 6pt 16pt; padding: 0; } li { margin: 3pt 0; }
code { font: 9pt Consolas, monospace; background: #f0f2f4; padding: 0 2pt; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 9pt; font-size: 9pt; break-inside: avoid; }
th, td { border-bottom: 0.5pt solid #c9d0d6; padding: 2pt 6pt; text-align: right; } td { white-space: nowrap; } th { background: #e8edf2; font-weight: 600; color: #14304f; border-bottom: 0.9pt solid #8795a3; }
td:first-child, th:first-child { text-align: left; } tbody tr:nth-child(even) td { background: #f6f8fa; }
figure { margin: 6pt 0; text-align: center; break-inside: avoid; } figure img { max-width: 46%; } figcaption { font-size: 8.8pt; color: #444; text-align: left; margin-top: 2pt; }
.cap { break-after: avoid; margin-bottom: 1pt; font-size: 9.3pt; }
.ctx { border-left: 3.5pt solid #14304f; background: #f2f5f8; padding: 6pt 11pt 7pt; margin: 8pt 0 6pt; font-size: 9.4pt; break-inside: avoid; }
.ctx h3 { margin: 0 0 2pt; font-size: 10.5pt; color: #14304f; }
.arch { display: flex; align-items: center; gap: 6pt; margin: 6pt 0 2pt; flex-wrap: nowrap; }
.arch .bx { border: 0.9pt solid #14304f; background: #fff; border-radius: 4pt; padding: 3pt 7pt; font-size: 8.6pt; font-weight: 600; text-align: center; line-height: 1.2; }
.arch .bx small { display: block; font-weight: 400; font-size: 7.4pt; color: #555; } .arch .ar { color: #14304f; font-size: 11pt; }
.arch .body { background: #e8edf2; } .arch .heads { display: flex; flex-direction: column; gap: 3pt; } .arch .heads .bx { text-align: left; }
.arch .f { border-left: 3pt solid #2a6fb0; } .arch .g { border-left: 3pt solid #14304f; } .arch .h { border-left: 3pt dashed #777; color: #444; }
.archnote { font-size: 8.4pt; color: #444; margin-top: 3pt; }
.byline { color: #555; font-size: 9.3pt; margin: 2pt 0 4pt; }
.form { break-before: page; } .form h1 { font-size: 17pt; margin-bottom: 3pt; } .form .lead { margin: 2pt 0 7pt; color: #444; font-size: 9.5pt; }
.meta { display: grid; grid-template-columns: 1fr 1fr; gap: 14pt; margin: 4pt 0 6pt; } .meta div { border-bottom: 0.8pt solid #555; padding-top: 12pt; font-size: 8.5pt; color: #444; }
.rate { width: 100%; border-collapse: collapse; margin: 3pt 0 2pt; } .rate th, .rate td { border: 0.6pt solid #aab3bb; background: #fff !important; text-align: center; padding: 2pt; font-size: 8.8pt; color: #1b1b1b; }
.rate td:first-child, .rate th:first-child { text-align: left; width: 58%; padding-left: 6pt; } .rate td { height: 17pt; } .rate .o { display: inline-block; width: 10.5pt; height: 10.5pt; border: 1pt solid #444; border-radius: 50%; background: #fff; }
.scale { font-size: 8.5pt; color: #555; margin: 1pt 0 0; }
.q { margin: 8pt 0 2pt; font-weight: 600; font-size: 9.6pt; break-after: avoid; }
.box { border: 1pt solid #555; background: #fff; height: var(--h); margin-bottom: 2pt; }
.foot { font-size: 8.3pt; color: #666; margin-top: 7pt; }
"""


def build():
    md = (ROOT / "report" / "review_report.md").read_text(encoding="utf-8")
    body = md_to_html(md)
    context = ('<div class="ctx"><h3>Context</h3>An image classifier normally answers every image. A <em>selective</em> classifier may say &ldquo;I don&rsquo;t know&rdquo;. '
               '<b>Coverage</b> is the share of images it answers. <b>Selective risk</b> is how often it is wrong among the images it did answer (lower is better). '
               '<b>Baseline</b>: train an ordinary classifier and refuse the images it is least confident about. <b>SelectiveNet</b>: one shared network body feeds three outputs: <em>f</em> predicts the class, <em>g</em> gives a 0&ndash;1 score for &ldquo;should I answer this image?&rdquo;, and a helper head is used only during training. It is trained with a loss that rewards few mistakes on the answered images and penalises answering fewer images than a chosen target. '
               'We compare the two at the <em>same</em> coverage.'
               '<div class="arch"><span class="bx">image</span><span class="ar">&rarr;</span><span class="bx body">shared body<small>convolutions &rarr; 512 numbers</small></span><span class="ar">&rarr;</span>'
               '<span class="heads"><span class="bx f"><b>f</b> predict<small>which class</small></span><span class="bx g"><b>g</b> select<small>answer this one? 0&ndash;1</small></span><span class="bx h"><b>h</b> helper<small>training only</small></span></span></div>'
               '<div class="archnote">The baseline has the same body and <em>f</em>, but no <em>g</em> and no helper.</div></div>')
    body = body.replace("</h1>", "</h1>" + context, 1)
    body = re.sub(r"(</div>)\s*<p>(CS7150 Team 11[^<]*)</p>", r'<p class="byline"></p>', body, count=1)
    rate_rows = "".join(f'<tr><td>{r}</td>' + "".join('<td><span class="o"></span></td>' for _ in range(5)) + "</tr>" for r in RATINGS)
    qs = "".join(f'<div class="q">{i}. {q}</div><div class="box" style="--h:{h}"></div>' for i, (q, h) in enumerate(QUESTIONS, 1))
    form = f"""
<section class="form">
<h1>Feedback for Team 11</h1>
<p class="lead">Thank you for reading. A few minutes is plenty: short answers are fine, and &ldquo;I did not understand this&rdquo; is a useful answer. Please hand this page back to us.</p>
<div class="meta"><div>Your name (optional)</div><div>Your team</div></div>
<table class="rate"><tr><th></th><th>1</th><th>2</th><th>3</th><th>4</th><th>5</th></tr>{rate_rows}</table>
<p class="scale">Circle one per row: 1 = strongly disagree, 5 = strongly agree.</p>
{qs}
<p class="foot">Team 11 &middot; CS7150 &middot; Sruthilaya, Reina, Divya &middot; Thank you.</p>
</section>"""
    doc = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Project review: Team 11</title><style>{CSS}</style></head><body>{body}{form}</body></html>'
    out_html = ROOT / "report" / "review_printable.html"
    out_html.write_text(doc, encoding="utf-8")
    pdf = ROOT / "report" / "review_printable.pdf"
    chrome = next((c for c in CHROME if Path(c).exists()), None)
    if not chrome:
        print("Chrome not found; open", out_html, "in a browser and print to PDF."); return
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", out_html.resolve().as_uri()],
                   check=True, capture_output=True)
    print("wrote", out_html, "and", pdf)


if __name__ == "__main__":
    sys.exit(build())
