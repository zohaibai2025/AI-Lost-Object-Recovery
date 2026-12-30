"""Export search results to CSV and PDF."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.matching.similarity import similarity_label
from src.utils.helpers import format_timestamp

DISCLAIMER = (
    "Similarity scores are cosine similarities between image embeddings. They are NOT "
    "probabilities and do not prove that two images show the same physical object. "
    "Always verify candidate matches manually."
)

COLUMNS = [
    "rank", "reference_image", "video_name", "similarity", "timestamp", "timestamp_sec",
    "frame_number", "x1", "y1", "x2", "y2", "class_name", "track_id", "detection_conf",
]


def results_to_dataframe(results: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Flatten result dictionaries into a tidy DataFrame."""
    rows = []
    for r in results:
        x1, y1, x2, y2 = r["bbox"]
        rows.append(
            {
                "rank": r["rank"],
                "reference_image": r["reference_image"],
                "video_name": r["video_name"],
                "similarity": round(float(r["similarity"]), 4),
                "timestamp": format_timestamp(r["timestamp_sec"]),
                "timestamp_sec": round(float(r["timestamp_sec"]), 3),
                "frame_number": int(r["frame_number"]),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "class_name": r.get("class_name"),
                "track_id": r.get("track_id"),
                "detection_conf": (
                    round(float(r["detection_conf"]), 3)
                    if r.get("detection_conf") is not None else None
                ),
            }
        )
    return pd.DataFrame(rows, columns=COLUMNS)


def results_to_csv(results: Sequence[dict[str, Any]]) -> bytes:
    """CSV bytes (UTF-8) for download."""
    return results_to_dataframe(results).to_csv(index=False).encode("utf-8")


def results_to_pdf(
    results: Sequence[dict[str, Any]],
    search_info: dict[str, Any] | None = None,
    base_dir: Path | None = None,
    max_rows: int = 50,
) -> bytes:
    """Render a PDF report (with crop thumbnails when files still exist)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image as RLImage
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    base = base_dir or Path.cwd()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=landscape(A4), leftMargin=1.2 * cm, rightMargin=1.2 * cm,
        topMargin=1.2 * cm, bottomMargin=1.2 * cm, title="Lost Object Search Report",
    )
    styles = getSampleStyleSheet()
    story: list[Any] = [Paragraph("AI Lost Object Recovery - Search Report", styles["Title"])]
    if search_info:
        story.append(Paragraph(
            f"Search ID: {search_info.get('search_id', '-')} &nbsp; | &nbsp; "
            f"Date: {search_info.get('created_at', '-')}", styles["Normal"]))
    story += [Spacer(1, 0.3 * cm), Paragraph(DISCLAIMER, styles["Italic"]), Spacer(1, 0.4 * cm)]

    header = ["#", "Crop", "Reference", "Video", "Score", "Time", "Frame", "Box (x1,y1,x2,y2)", "Class"]
    data: list[list[Any]] = [header]
    for r in list(results)[:max_rows]:
        thumb: Any = ""
        crop = r.get("crop_path")
        if crop:
            p = Path(crop) if Path(crop).is_absolute() else base / crop
            if p.exists():
                try:
                    thumb = RLImage(str(p), width=2.0 * cm, height=2.0 * cm, kind="proportional")
                except Exception:
                    thumb = ""
        data.append([
            r["rank"], thumb, Paragraph(str(r["reference_image"]), styles["BodyText"]),
            Paragraph(str(r["video_name"]), styles["BodyText"]),
            f"{r['similarity']:.3f}\n{similarity_label(r['similarity'])}",
            format_timestamp(r["timestamp_sec"]), r["frame_number"],
            ",".join(str(v) for v in r["bbox"]), r.get("class_name") or "",
        ])
    if len(data) == 1:
        story.append(Paragraph("No matches above the selected threshold.", styles["Normal"]))
    else:
        table = Table(data, repeatRows=1, colWidths=[1 * cm, 2.4 * cm, 4 * cm, 4.5 * cm,
                                                    2.6 * cm, 2.6 * cm, 1.8 * cm, 4 * cm, 2.6 * cm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
        ]))
        story.append(table)
    doc.build(story)
    return buf.getvalue()
