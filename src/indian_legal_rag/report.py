"""Readable PDF exports. Treat all provider and user text as untrusted plain text."""

import re
from xml.sax.saxutils import escape, quoteattr
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, KeepTogether, PageBreak
from .citations import SOURCES

NAVY = "#162D48"
TEAL = "#006B68"
INK = "#263B50"


def style(name, size, leading, color=INK, bold=False, **kwargs):
    return ParagraphStyle(
        name,
        fontName="Helvetica-Bold" if bold else "Helvetica",
        fontSize=size,
        leading=leading,
        textColor=HexColor(color),
        spaceAfter=5,
        **kwargs,
    )


title = style("title", 22, 26, NAVY, True)
heading = style("section", 13, 16, TEAL, True, spaceBefore=7, keepWithNext=True)
body = style("body", 10.5, 14)
example = style(
    "example", 10, 13, NAVY, leftIndent=10, borderPadding=4, backColor=HexColor("#EFF6F6")
)
detail = style("detail", 9, 12, "#445A70")
meta = style("meta", 9, 13, TEAL, True)


def chrome(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(HexColor(NAVY))
    canvas.setFont("Helvetica-Bold", 11)
    canvas.drawString(46, 802, "LexIndia AI")
    canvas.setFont("Helvetica", 9)
    canvas.drawRightString(
        549, 802, "LEGAL RESEARCH    /    " + ("AGENTIC" if doc.agentic else "STANDARD")
    )
    canvas.setStrokeColor(HexColor("#84BCBA"))
    canvas.line(46, 791, 549, 791)
    canvas.line(46, 49, 549, 49)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(
        46,
        33,
        "Research aid only. Check the current law and seek qualified advice before relying on this report.",
    )
    canvas.drawRightString(549, 33, f"PAGE   {doc.page}")
    canvas.restoreState()


def clean(text):
    text = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", text)

    def cite(m):
        d = SOURCES.get(m[1])
        name = d["title"].split(".")[0] if d else m[1]
        return "[" + name + (m[2] or "") + "]"

    return escape(re.sub(r"\[SOURCE:\s*([^:\]]+)(:[^\]]+)?\]", cite, text))


def render(a):
    doc = SimpleDocTemplate(
        a.pdf_path,
        pagesize=A4,
        leftMargin=40,
        rightMargin=40,
        topMargin=60,
        bottomMargin=55,
        title="LexIndia AI research report",
        author="LexIndia AI",
    )
    doc.agentic = a.rag_mode == "agentic"
    overview = bool(a.retrieved_evidence and a.retrieved_evidence[0].get("article"))
    gen = a.generation
    labels = [gen["status"]]
    if gen.get("model"):
        labels.extend(
            [
                gen["model"],
                f"{a.token_usage.get('total', 0)} tokens",
                f"Finish: {gen['finish_reason']}",
            ]
        )
    story = [
        Paragraph(
            "Fundamental rights in India"
            if overview
            else "Legal research"
            if a.input_type == "question"
            else "Contract review",
            title,
        )
    ]
    if a.input_type == "question":
        story.append(Paragraph(escape(a.input_data), body))
        story.append(Paragraph(escape("   /   ".join(labels)), meta))
    if a.verification_result:
        story.append(Paragraph(escape(a.verification_result["summary"]), detail))
    if overview:
        story.append(
            Paragraph("Constitution of India   /   Part III   /   1 May 2024 edition", detail)
        )
        for block in a.final_answer.split("\n\n")[2:]:
            if re.match(r"^\d+\. ", block):
                story.append(Paragraph(clean(block), heading))
            elif block.startswith("Example"):
                story.extend([Spacer(1, 3), Paragraph(clean(block), example)])
            else:
                story.append(Paragraph(clean(block), body))
    else:
        for raw in a.final_answer.splitlines():
            line = raw.strip()
            if not line:
                continue
            if re.match(r"^https?://\S+$", line):
                story.append(
                    Paragraph(
                        f'<link href={quoteattr(line)} color="{TEAL}">Open source document</link>',
                        detail,
                    )
                )
                continue
            header = bool(
                re.match(r"^(?:#{1,6}\s|Clause \d|Article \d|[A-Z][^.\n]{0,65} Section \d)", line)
            )
            line = re.sub(r"^#{1,6}\s*", "", line)
            story.append(Paragraph(clean(line), heading if header else body))
    if a.input_type == "question" and a.retrieved_evidence and (overview or a.use_provider):
        seen = set()
        for item in a.retrieved_evidence:
            sid = item["source_id"]
            if not overview and item.get("snippet", "") in a.final_answer:
                continue
            if sid in seen:
                continue
            if not seen or (overview and len(seen) == 10):
                story.extend(
                    [
                        PageBreak(),
                        Paragraph("Source excerpts", title),
                        Paragraph(
                            "Select a provision to open its source. Extracts may end mid-sentence. Examples are illustrative.",
                            detail,
                        ),
                    ]
                )
            seen.add(sid)
            d = SOURCES.get(sid, {})
            name = item.get("provision") or d.get("title") or sid
            url = d.get("url")
            label = clean(name)
            if url and url.startswith("https://"):
                label = f"<link href={quoteattr(url)}>{label}</link>"
            story.append(
                KeepTogether(
                    [
                        Paragraph(label, meta),
                        Paragraph(clean(item.get("snippet", "")), detail),
                        Spacer(1, 6),
                    ]
                )
            )
    doc.build(story, onFirstPage=chrome, onLaterPages=chrome)
