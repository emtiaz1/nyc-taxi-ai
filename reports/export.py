"""PDF / Word report export: data, filters, KPIs, story, charts.
English and Bangla: Bangla uses the bundled Noto Sans Bengali font for PDF;
Word uses the same font name, system Bangla font if that is missing."""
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

def _bn_font():
    """Load the bundled Bangla font for reportlab, if it is there."""
    try:
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        if "NotoBengali" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("NotoBengali", os.path.join(_FONT_DIR, "NotoSansBengali-Regular.ttf")))
            pdfmetrics.registerFont(TTFont("NotoBengali-Bold", os.path.join(_FONT_DIR, "NotoSansBengali-Bold.ttf")))
            pdfmetrics.registerFontFamily("NotoBengali", normal="NotoBengali", bold="NotoBengali-Bold", italic="NotoBengali")
        return "NotoBengali"
    except Exception:
        return None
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

def result_chart(df, x, y, kind, fmt="png"):
    """AI result chart via matplotlib, PNG or SVG. No browser needed."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    d = df.head(25) if kind == "bar" else df.head(1000)   # a month has 31 days, do not cut a line at 25
    if kind == "line": ax.plot(d[x] if len(d) else [], d[y], marker="o", color="#2563eb")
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

def make_pdf(meta, kpis, quality, daily, narrative, ai=None, lang='en'):
    """Build the PDF. Pass ai={...} to include the AI answer too."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, Image
    from reportlab.lib.styles import getSampleStyleSheet
    H = HEADINGS.get(lang, HEADINGS["en"])
    buf = io.BytesIO(); styles = getSampleStyleSheet()
    if lang == "bn" and _bn_font():
        for s in styles.byName.values(): s.fontName = "NotoBengali"
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=15*mm, bottomMargin=15*mm)
    story = [Paragraph(H["title"], styles["Title"]),
             Paragraph(meta, styles["Normal"]), Spacer(1,4*mm),
             Paragraph(H["kpis"], styles["Heading2"]),
             Table([[k, f"{v:,.2f}" if isinstance(v,float) else f"{v:,}"] for k,v in kpis.items()]),
             Spacer(1,4*mm), Paragraph(H["quality"], styles["Heading2"]),
             Table([[k, f"{v:,}"] for k,v in quality.items() if isinstance(v,int)]),
             Spacer(1,4*mm), Paragraph(H["daily"], styles["Heading2"]),
             Image(_chart_png(daily), width=170*mm, height=68*mm),
             Spacer(1,4*mm), Paragraph(H["narrative"], styles["Heading2"]),
             Paragraph(narrative.replace("\n","<br/>"), styles["Normal"])]
    if ai:
        from xml.sax.saxutils import escape
        from reportlab.lib import colors
        story += [Spacer(1,4*mm), Paragraph(H["ai"], styles["Heading2"]),
                  Paragraph(f"<b>{H['question']}:</b> {escape(ai['question'])}", styles["Normal"]),
                  Paragraph(f"<b>{H['by']}:</b> {escape(ai['provider'])}", styles["Normal"]), Spacer(1,2*mm)]
        story += [Paragraph(("&bull; " if b else "") + escape(t), styles["Normal"]) for b, t in _plain(ai["answer"])]
        if ai.get("chart"): story += [Spacer(1,3*mm), Image(io.BytesIO(ai["chart"]), width=165*mm, height=74*mm)]
        if ai.get("caption"): story.append(Paragraph(f"<i>{escape(ai['caption'])}</i>", styles["Normal"]))
        if ai.get("df") is not None and len(ai["df"]):
            small = styles["Normal"].clone("small", fontSize=7, leading=9)
            t = Table([[Paragraph(escape(c), small) for c in row] for row in _cells(ai["df"])], repeatRows=1)
            t.setStyle([("GRID",(0,0),(-1,-1),0.4,colors.grey), ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#dbeafe"))])
            story += [Spacer(1,3*mm), t]
        story += [Spacer(1,3*mm), Paragraph(f"<b>{H['sql']}:</b> {escape(ai['sql'] or 'none')}", styles["Normal"])]
    # QR at the end, so anyone with the printed report can open the app.
    story += [Spacer(1,6*mm), Paragraph(H["scan"], styles["Heading2"]),
              Image(io.BytesIO(qr_png()), width=38*mm, height=38*mm),
              Paragraph(APP_URL, styles["Normal"])]
    doc.build(story); return buf.getvalue()

def make_docx(meta, kpis, quality, daily, narrative, ai=None, lang='en'):
    """Same as the PDF, but Word."""
    from docx import Document
    from docx.shared import Mm
    H = HEADINGS.get(lang, HEADINGS["en"])
    d = Document()
    if lang == "bn":
        d.styles["Normal"].font.name = "Noto Sans Bengali"
    d.add_heading(H["title"], 0); d.add_paragraph(meta)
    d.add_heading(H["kpis"], 1)
    t = d.add_table(rows=0, cols=2); t.style = "Light Grid Accent 1"
    for k,v in kpis.items():
        c = t.add_row().cells; c[0].text = str(k); c[1].text = f"{v:,.2f}" if isinstance(v,float) else f"{v:,}"
    d.add_heading(H["quality"], 1)
    t = d.add_table(rows=0, cols=2); t.style = "Light Grid Accent 1"
    for k,v in quality.items():
        if isinstance(v,int):
            c = t.add_row().cells; c[0].text = str(k); c[1].text = f"{v:,}"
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
