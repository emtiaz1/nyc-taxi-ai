"""PDF / Word report export: data, filters, KPIs, story, charts.
PDF uses the bundled Hind Siliguri font, which has both English and Bangla
letters. Word uses Noto Sans Bengali, or a system Bangla font if missing."""
import os
HEADINGS = {
 "en": {"title": "NYC Taxi AI Analytics Platform", "kpis": "Key numbers", "quality": "Data quality",
        "daily": "Daily trips and average fare", "narrative": "Narrative", "ai": "AI Assistant answer",
        "question": "Question", "by": "Answered by", "sql": "SQL",
        "scan": "Scan to open the live app"},
 "bn": {"title": "NYC ট্যাক্সি AI অ্যানালিটিক্স প্ল্যাটফর্ম", "kpis": "মূল সংখ্যা", "quality": "ডেটার মান",
        "daily": "দৈনিক ট্রিপ ও গড় ভাড়া", "narrative": "বিবরণ", "ai": "AI সহকারীর উত্তর",
        "question": "প্রশ্ন", "by": "উত্তর দিয়েছে", "sql": "SQL",
        "scan": "Live app খুলতে scan করুন"}}
_FONT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "fonts")

def _pdf_font():
    """Register Hind Siliguri once. reportlab + uharfbuzz then join Bangla
    letters and put vowel signs where they belong."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    if "Hind" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("Hind", os.path.join(_FONT_DIR, "HindSiliguri-Regular.ttf")))
        pdfmetrics.registerFont(TTFont("Hind-Bold", os.path.join(_FONT_DIR, "HindSiliguri-Bold.ttf")))
        pdfmetrics.registerFontFamily("Hind", normal="Hind", bold="Hind-Bold", italic="Hind", boldItalic="Hind-Bold")
    return "Hind"
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _chart_png(daily):
    fig, ax1 = plt.subplots(figsize=(8,3.2))
    ax1.plot(daily["pickup_date"], daily["trips"], color="#2563eb", label="Trips")
    ax1.set_ylabel("Trips"); ax1.tick_params(axis="x", rotation=45)
    ax2 = ax1.twinx(); ax2.plot(daily["pickup_date"], daily["avg_fare"], color="#dc2626", label="Avg fare")
    ax2.set_ylabel("Avg fare (USD)"); fig.legend(loc="upper center", ncol=2, frameon=False); fig.tight_layout(rect=(0, 0, 1, 0.93))
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=200); plt.close(fig); buf.seek(0)
    return buf

def result_chart(df, x, y, kind, fmt="png", by=None):
    """AI result chart via matplotlib, PNG or SVG. No browser needed."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    d = df.head(25) if kind == "bar" else df.head(1000)   # a month has 31 days, do not cut a line at 25
    if by and kind in ("line", "bar"):       # two keys: one color for each group
        keep = list(dict.fromkeys(df[x]))[:20 if kind == "bar" else 400]
        wide = df[df[x].isin(keep)].pivot_table(index=x, columns=by, values=y, sort=False).reindex(keep)
        wide.index = wide.index.astype(str); wide.plot(kind=kind, ax=ax, width=0.8) if kind == "bar" else wide.plot(kind=kind, ax=ax, marker="o")
        ax.legend(title=by, bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    elif kind == "line": ax.plot(d[x] if len(d) else [], d[y], marker="o", color="#2563eb")
    elif kind == "scatter": ax.scatter(d[x], d[y], color="#2563eb")
    else: ax.bar(d[x].astype(str), d[y], color="#2563eb")
    ax.set_xlabel(x); ax.set_ylabel(y); ax.set_title(f"{y} by {x}"); ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); buf = io.BytesIO(); fig.savefig(buf, format=fmt, dpi=200); plt.close(fig)
    return buf.getvalue()

def make_xlsx(sheets):
    """{sheet name: DataFrame} -> Excel bytes, bold header, readable widths."""
    import pandas as pd
    from openpyxl.styles import Font
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
            ws = w.sheets[name[:31]]; ws.freeze_panes = "A2"
            for cell, col in zip(ws[1], df.columns):
                cell.font = Font(bold=True)
                ws.column_dimensions[cell.column_letter].width = min(40, max(12, len(str(col)) + 2))
    return buf.getvalue()

def _plain(md):
    """Strip markdown marks, keep (is_bullet, text) lines."""
    out = []
    for line in str(md).splitlines():
        t = line.strip()
        if t: out.append((t[:2] in ("- ", "* "), t.lstrip("#-* ").replace("**", "").replace("`", "")))
    return out

def _cells(df, rows=15, cols=6):
    """First few result rows as short strings, for the report table."""
    d = df.iloc[:rows, :cols]
    return [list(map(str, d.columns))] + [[f"{v:,.2f}" if isinstance(v, float) else str(v) for v in r] for r in d.itertuples(index=False)]


APP_URL = "https://nyc-taxi-ai.streamlit.app/"

def qr_png(url=APP_URL):
    """QR code for the live app, as PNG bytes. Scan it, app opens."""
    import qrcode
    buf = io.BytesIO()
    qrcode.make(url, box_size=8, border=2).save(buf, format="PNG")
    return buf.getvalue()

LABELS_BN = {"Trips": "ট্রিপ", "Revenue (USD)": "আয় (USD)", "Average duration (min)": "গড় সময় (মিনিট)",
    "Average fare (USD)": "গড় ভাড়া (USD)", "Average distance (miles)": "গড় দূরত্ব (মাইল)",
    "Raw rows": "মোট সারি (শুরুতে)", "Outside October": "অক্টোবরের বাইরে", "Duration not between 1 and 180 min": "সময় ১ থেকে ১৮০ মিনিটের বাইরে",
    "Negative fare or total": "ঋণাত্মক ভাড়া বা মোট", "Distance under 0.1 mile": "দূরত্ব ০.১ মাইলের কম",
    "Missing passenger count (filled with 1)": "যাত্রীসংখ্যা নেই (১ ধরা হয়েছে)", "Rows after cleaning": "পরিষ্কারের পর সারি",
    "Rows removed": "বাদ দেওয়া সারি", "Exact duplicate rows": "হুবহু একই সারি", "Fare outliers (IQR)": "অস্বাভাবিক ভাড়া (IQR)",
    "Distance outliers (IQR)": "অস্বাভাবিক দূরত্ব (IQR)", "Duration outliers (IQR)": "অস্বাভাবিক সময় (IQR)"}

def _rich(text):
    """Text safe for a PDF paragraph. The font has no arrow sign."""
    from xml.sax.saxutils import escape
    return escape(str(text).replace("\u2192", "->"))

def _pdf_styles():
    """Default styles in our font, with letter joining on and taller lines."""
    from reportlab.lib.styles import getSampleStyleSheet
    styles = getSampleStyleSheet(); font = _pdf_font()
    for s in styles.byName.values():
        if hasattr(s, "fontName"): s.fontName, s.shaping = (font + "-Bold" if "Bold" in s.fontName else font), 1
    for name in ("Normal", "Italic"): styles[name].leading, styles[name].alignment = 15, 4      # 4 = justified
    styles.add(styles["Normal"].clone("Code left", alignment=0))      # SQL stays left aligned
    return styles

def _pdf_table(rows, styles, widths=None, header=True, size=8.5):
    """Grid table whose cells wrap, for English and Bangla."""
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Table
    cell = styles["Normal"].clone("cell", fontSize=size, leading=size + 4, alignment=0)
    t = Table([[Paragraph(f"<b>{_rich(c)}</b>" if header and i == 0 else _rich(c), cell) for c in row] for i, row in enumerate(rows)],
              colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    t.setStyle([("GRID", (0,0), (-1,-1), 0.4, colors.grey), ("VALIGN", (0,0), (-1,-1), "TOP")]
               + ([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#dbeafe"))] if header else []))
    return t

def make_pdf(meta, kpis, quality, daily, narrative, ai=None, lang='en'):
    """Build the PDF. Pass ai={...} to include the AI answer too."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, KeepTogether
    H = HEADINGS.get(lang, HEADINGS["en"])
    name = lambda k: LABELS_BN.get(k, k) if lang == "bn" else k
    num = lambda v: f"{v:,.2f}" if isinstance(v, float) else f"{v:,}"
    buf = io.BytesIO(); styles = _pdf_styles()
    P = lambda text, style="Normal": Paragraph(text, styles[style])
    two = [95*mm, 45*mm]
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=15*mm, bottomMargin=15*mm, title="NYC Taxi AI report")
    story = [P(_rich(H["title"]), "Title"), P(_rich(meta)), Spacer(1,4*mm),
             P(_rich(H["kpis"]), "Heading2"), _pdf_table([[name(k), num(v)] for k, v in kpis.items()], styles, two, header=False),
             Spacer(1,4*mm), P(_rich(H["quality"]), "Heading2"),
             _pdf_table([[name(k), num(v)] for k, v in quality.items() if isinstance(v, int)], styles, two, header=False),
             Spacer(1,4*mm), KeepTogether([P(_rich(H["daily"]), "Heading2"), Image(_chart_png(daily), width=160*mm, height=64*mm)]),
             Spacer(1,4*mm), P(_rich(H["narrative"]), "Heading2"), P(_rich(narrative).replace("\n", "<br/>"))]
    if ai:
        story += [Spacer(1,4*mm), P(_rich(H["ai"]), "Heading2"),
                  P(f"<b>{_rich(H['question'])}:</b> {_rich(ai['question'])}"),
                  P(f"<b>{_rich(H['by'])}:</b> {_rich(ai['provider'])}"), Spacer(1,2*mm)]
        story += [P(("&bull; " if b else "") + _rich(t)) for b, t in _plain(ai["answer"])]
        if ai.get("chart"): story += [Spacer(1,3*mm), Image(io.BytesIO(ai["chart"]), width=160*mm, height=72*mm)]
        if ai.get("caption"): story.append(P(f"<i>{_rich(ai['caption'])}</i>"))
        if ai.get("df") is not None and len(ai["df"]): story += [Spacer(1,3*mm), _pdf_table(_cells(ai["df"]), styles, size=7)]
        story += [Spacer(1,3*mm), P(f"<b>{_rich(H['sql'])}:</b> {_rich(ai['sql'] or 'none')}", "Code left")]
    # QR at the end, so anyone with the printed report can open the app.
    story += [Spacer(1,6*mm), KeepTogether([P(_rich(H["scan"]), "Heading2"), Image(io.BytesIO(qr_png()), width=38*mm, height=38*mm), P(APP_URL)])]
    doc.build(story); return buf.getvalue()

QUALITY_TEXT = {"raw": "Raw rows", "outside_oct": "Outside October", "bad_duration": "Duration not between 1 and 180 min",
    "negative_money": "Negative fare or total", "bad_distance": "Distance under 0.1 mile", "missing_passengers": "Missing passenger count (filled with 1)",
    "clean": "Rows after cleaning", "removed": "Rows removed", "duplicate_rows": "Exact duplicate rows"}

def make_eval_pdf(results, model, team=""):
    """Evaluation results as a readable PDF: benchmark, phrasings, speed, models."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.platypus import CondPageBreak, SimpleDocTemplate, Paragraph, Spacer
    b, p = results["benchmark"], results["phrasings"]
    buf = io.BytesIO(); styles = _pdf_styles()
    P = lambda text, style="Normal": Paragraph(text, styles[style])
    yes = lambda ok: "Yes" if ok else "No"
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=15*mm, bottomMargin=15*mm, title="Evaluation results")
    good, fine = sum(x["correct"] for x in b["results"]), sum(x["ok"] for x in p)
    new = [x for x in p if x.get("new")]
    story = [P("NYC Taxi AI: evaluation results", "Title"),
             *([P(f"<b>Team:</b> {_rich(team)}")] if team else []),
             P(f"<b>Model tested:</b> {_rich(model)}"), P(f"<b>Questions answered correctly:</b> {good} of {b['n']}"),
             P(f"<b>Informal phrasings mapped to the right columns:</b> {fine} of {len(p)}"
               + (f" ({sum(x['ok'] for x in new)} of {len(new)} on questions written after the prompt was finished)" if new else ""))]
    if not b["llm_benchmark"]: story.append(P("<b>Not a valid AI benchmark: some answers did not come from an AI model.</b>"))
    if results.get("is_sample"): story.append(P("<b>Made with sample data, not the real trips.</b>"))
    story += [Spacer(1,3*mm), P("Benchmark questions", "Heading2"),
              P("Correct means the result matches a checked SQL query. Seconds include waiting when the model was busy. Completeness (1 to 5) is for the team to fill in."), Spacer(1,2*mm),
              _pdf_table([["No.", "Question", "Type", "Correct", "Format OK", "Seconds", "Completeness"]]
                         + [[i, x["question"], x["type"], yes(x["correct"]), yes(x["format_ok"]), x["seconds"], x["completeness_1_to_5"] or ""] for i, x in enumerate(b["results"], 1)],
                         styles, [10*mm, 62*mm, 26*mm, 17*mm, 18*mm, 18*mm, 27*mm]),
              Spacer(1,4*mm), P("Informal phrasings", "Heading2"),
              _pdf_table([["Question", "Columns needed", "Right", "Missing"]]
                         + [[x["question"], ", ".join(x["must_use"]).replace("|", " or "), yes(x["ok"]), ", ".join(x["missing"])] for x in p], styles, [66*mm, 64*mm, 16*mm, 32*mm])]
    m = results["prediction"]
    story += [CondPageBreak(60*mm), Spacer(1,4*mm), P("Trip-time models", "Heading2"), P(_rich(f"{m['split']}. {m['n_train']:,} training trips, {m['n_test']:,} test trips.")), Spacer(1,2*mm),
              _pdf_table([["Model", "Average error (min)", "RMSE (min)", "R2"]] + [[k, v["MAE_min"], v["RMSE_min"], v["R2"]] for k, v in m["metrics"].items()], styles, [60*mm, 40*mm, 40*mm, 38*mm])]
    q, st, an = results["query_seconds"], results["storage"], results["anomaly"]
    story += [Spacer(1,4*mm), P("Speed, storage and anomaly test", "Heading2"),
              _pdf_table([["Measure", "Result"],
                  ["Filtered group-by query, median of 20 runs", f"{q['median'] * 1000:.0f} ms"], ["Same query, slowest 5%", f"{q['p95'] * 1000:.0f} ms"],
                  [f"DuckDB memory ({st['duckdb_columns']} columns)", f"{st['duckdb_memory_mb']:,} MB"],
                  [f"pandas memory ({st['pandas_columns']} columns)", f"{st['pandas_memory_mb']:,} MB"],
                  [f"pandas load, then query ({st['pandas_columns']} columns)", f"{st['pandas_load_s']} s, then {st['pandas_query_s']} s"],
                  ["Parquet file on disk", f"{st['parquet_file_mb']:,} MB"],
                  ["Planted odd trips found in the top 1%", f"{an['detected_in_top_1pct']} of {an['injected']}"]], styles, [110*mm, 68*mm]),
              Spacer(1,4*mm), P("Data quality", "Heading2"),
              _pdf_table([["Check", "Rows"]] + [[QUALITY_TEXT[k], f"{v:,}"] for k, v in results["quality"].items() if k in QUALITY_TEXT], styles, [110*mm, 68*mm]),
              Spacer(1,4*mm), P("Answers and SQL", "Heading2")]
    for i, x in enumerate(b["results"], 1):
        story.append(P(f"<b>{i}. {_rich(x['question'])}</b>"))
        story += [P(("&bull; " if bullet else "") + _rich(t)) for bullet, t in _plain(x["answer"])]
        story += [Paragraph(_rich(f"SQL: {x['sql'] or 'none'}"), styles["Normal"].clone("sql", fontSize=7.5, leading=10, alignment=0)), Spacer(1,3*mm)]
    doc.build(story); return buf.getvalue()

def make_docx(meta, kpis, quality, daily, narrative, ai=None, lang='en'):
    """Same as the PDF, but Word."""
    from docx import Document
    from docx.shared import Mm
    H = HEADINGS.get(lang, HEADINGS["en"])
    name = lambda k: LABELS_BN.get(k, k) if lang == "bn" else k
    d = Document()
    if lang == "bn":
        d.styles["Normal"].font.name = "Noto Sans Bengali"
    d.add_heading(H["title"], 0); d.add_paragraph(meta)
    d.add_heading(H["kpis"], 1)
    t = d.add_table(rows=0, cols=2); t.style = "Light Grid Accent 1"
    for k,v in kpis.items():
        c = t.add_row().cells; c[0].text = name(k); c[1].text = f"{v:,.2f}" if isinstance(v,float) else f"{v:,}"
    d.add_heading(H["quality"], 1)
    t = d.add_table(rows=0, cols=2); t.style = "Light Grid Accent 1"
    for k,v in quality.items():
        if isinstance(v,int):
            c = t.add_row().cells; c[0].text = name(k); c[1].text = f"{v:,}"
    d.add_heading(H["daily"], 1)
    d.add_picture(_chart_png(daily), width=Mm(170))
    d.add_heading(H["narrative"], 1); d.add_paragraph(narrative)
    if ai:
        d.add_heading(H["ai"], 1)
        d.add_paragraph(f"{H['question']}: {ai['question']}"); d.add_paragraph(f"{H['by']}: {ai['provider']}")
        for bullet, text in _plain(ai["answer"]): d.add_paragraph(text, style="List Bullet" if bullet else None)
        if ai.get("chart"): d.add_picture(io.BytesIO(ai["chart"]), width=Mm(165))
        if ai.get("caption"): d.add_paragraph(ai["caption"], style="Caption")
        if ai.get("df") is not None and len(ai["df"]):
            rows = _cells(ai["df"]); t = d.add_table(rows=0, cols=len(rows[0])); t.style = "Light Grid Accent 1"
            for row in rows:
                for cell, text in zip(t.add_row().cells, row): cell.text = text
        d.add_heading(H["sql"], 2); d.add_paragraph(ai["sql"] or "none")
    d.add_heading(H["scan"], 1)
    d.add_picture(io.BytesIO(qr_png()), width=Mm(38))
    d.add_paragraph(APP_URL)
    buf = io.BytesIO(); d.save(buf); return buf.getvalue()
