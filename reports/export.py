"""One-click PDF and Word report export (dataset, filters, KPIs, narrative, charts)."""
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
    """Draw an AI result with matplotlib (no browser needed), as PNG or SVG bytes."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    d = df.head(25)
    if kind == "line": ax.plot(d[x] if len(d) else [], d[y], marker="o", color="#2563eb")
    elif kind == "scatter": ax.scatter(d[x], d[y], color="#2563eb")
    else: ax.bar(d[x].astype(str), d[y], color="#2563eb")
    ax.set_xlabel(x); ax.set_ylabel(y); ax.set_title(f"{y} by {x}"); ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); buf = io.BytesIO(); fig.savefig(buf, format=fmt, dpi=200); plt.close(fig)
    return buf.getvalue()

def _plain(md):
    """Markdown answer -> list of (is_bullet, text) lines without # and * marks."""
    out = []
    for line in str(md).splitlines():
        t = line.strip()
        if t: out.append((t[:2] in ("- ", "* "), t.lstrip("#-* ").replace("**", "").replace("`", "")))
    return out

def _cells(df, rows=15, cols=6):
    """Header plus the first rows of a result as short strings."""
    d = df.iloc[:rows, :cols]
    return [list(map(str, d.columns))] + [[f"{v:,.2f}" if isinstance(v, float) else str(v) for v in r] for r in d.itertuples(index=False)]

def make_pdf(meta, kpis, quality, daily, narrative, ai=None):
    """Return PDF bytes. ai = {question, sql, answer, caption, provider, df, chart} adds the AI answer."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, Image
    from reportlab.lib.styles import getSampleStyleSheet
    buf = io.BytesIO(); styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=15*mm, bottomMargin=15*mm)
    story = [Paragraph("NYC Taxi AI Analytics Platform", styles["Title"]),
             Paragraph(meta, styles["Normal"]), Spacer(1,4*mm),
             Paragraph("Key numbers", styles["Heading2"]),
             Table([[k, f"{v:,.2f}" if isinstance(v,float) else f"{v:,}"] for k,v in kpis.items()]),
             Spacer(1,4*mm), Paragraph("Data quality", styles["Heading2"]),
             Table([[k, f"{v:,}"] for k,v in quality.items() if isinstance(v,int)]),
             Spacer(1,4*mm), Paragraph("Daily trips and average fare", styles["Heading2"]),
             Image(_chart_png(daily), width=170*mm, height=68*mm),
             Spacer(1,4*mm), Paragraph("Narrative", styles["Heading2"]),
             Paragraph(narrative.replace("\n","<br/>"), styles["Normal"])]
    if ai:
        from xml.sax.saxutils import escape
        from reportlab.lib import colors
        story += [Spacer(1,4*mm), Paragraph("AI Assistant answer", styles["Heading2"]),
                  Paragraph(f"<b>Question:</b> {escape(ai['question'])}", styles["Normal"]),
                  Paragraph(f"<b>Answered by:</b> {escape(ai['provider'])}", styles["Normal"]), Spacer(1,2*mm)]
        story += [Paragraph(("&bull; " if b else "") + escape(t), styles["Normal"]) for b, t in _plain(ai["answer"])]
        if ai.get("chart"): story += [Spacer(1,3*mm), Image(io.BytesIO(ai["chart"]), width=165*mm, height=74*mm)]
        if ai.get("caption"): story.append(Paragraph(f"<i>{escape(ai['caption'])}</i>", styles["Normal"]))
        if ai.get("df") is not None and len(ai["df"]):
            small = styles["Normal"].clone("small", fontSize=7, leading=9)
            t = Table([[Paragraph(escape(c), small) for c in row] for row in _cells(ai["df"])], repeatRows=1)
            t.setStyle([("GRID",(0,0),(-1,-1),0.4,colors.grey), ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#dbeafe"))])
            story += [Spacer(1,3*mm), t]
        story += [Spacer(1,3*mm), Paragraph(f"<b>SQL:</b> {escape(ai['sql'] or 'none')}", styles["Normal"])]
    doc.build(story); return buf.getvalue()

def make_docx(meta, kpis, quality, daily, narrative, ai=None):
    """Return Word (.docx) bytes, with the same optional AI answer as the PDF."""
    from docx import Document
    from docx.shared import Mm
    d = Document(); d.add_heading("NYC Taxi AI Analytics Platform", 0); d.add_paragraph(meta)
    d.add_heading("Key numbers", 1)
    t = d.add_table(rows=0, cols=2); t.style = "Light Grid Accent 1"
    for k,v in kpis.items():
        c = t.add_row().cells; c[0].text = str(k); c[1].text = f"{v:,.2f}" if isinstance(v,float) else f"{v:,}"
    d.add_heading("Data quality", 1)
    t = d.add_table(rows=0, cols=2); t.style = "Light Grid Accent 1"
    for k,v in quality.items():
        if isinstance(v,int):
            c = t.add_row().cells; c[0].text = str(k); c[1].text = f"{v:,}"
    d.add_heading("Daily trips and average fare", 1)
    d.add_picture(_chart_png(daily), width=Mm(170))
    d.add_heading("Narrative", 1); d.add_paragraph(narrative)
    if ai:
        d.add_heading("AI Assistant answer", 1)
        d.add_paragraph(f"Question: {ai['question']}"); d.add_paragraph(f"Answered by: {ai['provider']}")
        for bullet, text in _plain(ai["answer"]): d.add_paragraph(text, style="List Bullet" if bullet else None)
        if ai.get("chart"): d.add_picture(io.BytesIO(ai["chart"]), width=Mm(165))
        if ai.get("caption"): d.add_paragraph(ai["caption"], style="Caption")
        if ai.get("df") is not None and len(ai["df"]):
            rows = _cells(ai["df"]); t = d.add_table(rows=0, cols=len(rows[0])); t.style = "Light Grid Accent 1"
            for row in rows:
                for cell, text in zip(t.add_row().cells, row): cell.text = text
        d.add_heading("SQL", 2); d.add_paragraph(ai["sql"] or "none")
    buf = io.BytesIO(); d.save(buf); return buf.getvalue()
