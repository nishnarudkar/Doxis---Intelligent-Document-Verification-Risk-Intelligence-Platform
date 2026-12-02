"""Doxis review dashboard (Streamlit). Run with: streamlit run app.py

Text that comes from a document is always shown with st.text / st.code / st.dataframe,
never as Markdown, so a document cannot inject links, images or formatting.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import streamlit as st

from config.settings import MAX_PAGES, MAX_UPLOAD_MB, OLLAMA_TEXT_MODEL
from modules.document_intelligence.classification import DocumentScope, document_scope
from modules.document_intelligence.label_extraction import MIN_OCR_CONFIDENCE
from modules.document_intelligence.ocr import DocumentOCR
from modules.integration.analysis import INCONSISTENT, WARNING, Analysis, analyze_document, findings
from modules.integration.reviews import REVIEW_STATUSES, load_marks, save_mark

# Warnings that build_extraction_result adds when the local model fails.
LLM_FAILURES = ("Cannot reach local Ollama", "Ollama returned", "Structured extraction failed")
SEVERITY_ICON ={"info": "⚪", "low": "🔵", "medium": "🟡", "high": "🟠", "critical": "🔴"}


@st.cache_resource(show_spinner="Loading the OCR engine…")
def ocr_engine() -> DocumentOCR:
    return DocumentOCR()


def label(value: str) -> str:
    text = value.replace("_", " ")
    return (text[:1].upper() + text[1:]).replace("Qr", "QR").replace(" qr ", " QR ")


def ocr_confidence(analysis: Analysis) -> float | None:
    scores = [b.confidence for p in analysis.report.extraction.pages for b in p.text_blocks if b.confidence is not None]
    return sum(scores) / len(scores) if scores else None


def _item(item: dict) -> str:
    detail = " x ".join(str(item[k]) for k in ("quantity", "unit_price") if item.get(k))
    return f"{item.get('label')}: {detail + ' = ' if detail else ''}{item.get('value')}"


def display_value(value) -> str:
    if isinstance(value, list):
        return "; ".join(_item(i) if isinstance(i, dict) else str(i) for i in value)
    return str(value)


def show_summary(analysis: Analysis) -> None:
    report = analysis.report
    risk = report.verification.risk_assessment
    confidence = ocr_confidence(analysis)
    columns = st.columns(4)
    scope = document_scope(report.extraction.document_type, report.extraction.pages)
    columns[0].metric("Document type", {DocumentScope.SUPPORTED: label(report.extraction.document_type.value),
                                        DocumentScope.GENERIC_FORM: "Generic form"}.get(scope, "Unknown"))
    if scope != DocumentScope.SUPPORTED:
        st.warning("This is not one of the six supported document types. Only general checks were run.")
    columns[1].metric("Pages", report.extraction.page_count)
    columns[2].metric("OCR confidence", "N/A" if confidence is None else f"{confidence:.0%}")
    if risk:
        columns[3].metric("Review priority", f"{risk.score}/100", help=f"Band: {risk.category}")
    if risk:
        st.text(f"Review priority band: {risk.category}")
    st.info(report.review_recommendation)
    st.markdown("**What to do**")
    st.text("\n".join(f"{n}. {action}" for n, action in enumerate(report.review_actions, start=1))
            or "No additional action indicated by the configured checks.")
    engines = {p.ocr_engine for p in report.extraction.pages}
    if "pdf_text_layer" in engines:
        st.warning("OCR was not available. The text comes from the PDF text layer, which can differ from what is "
                   "visible on the page. Compare it with the preview.")
    if "unavailable" in engines:
        st.warning("Some pages could not be read: no OCR engine was available.")
    if any(w.startswith(LLM_FAILURES) for w in report.extraction.warnings):
        st.warning("The local model was not used: it could not be reached or gave no usable answer. "
                   "Fields come from printed labels only.")
    st.caption("Review priority ranks documents for human review. It is not a fraud probability, and a low value "
               "does not mean that a document is authentic.")


def show_preview(analysis: Analysis) -> None:
    for number, page in enumerate(analysis.document.pages, start=1):
        st.image(page["image"], channels="BGR", caption=f"Page {number}", width="stretch")


def show_text(analysis: Analysis) -> None:
    for page in analysis.report.extraction.pages:
        scores = [b.confidence for b in page.text_blocks if b.confidence is not None]
        mean = f"{sum(scores) / len(scores):.0%}" if scores else "not available"
        st.markdown(f"**Page {page.page_number}** · source: `{page.ocr_engine}` · mean OCR confidence: {mean}")
        st.code(page.text or "No text was read on this page.", language=None, wrap_lines=True)
        low = [{"Text": b.text, "OCR confidence": round(b.confidence, 2)} for b in page.text_blocks
               if b.confidence is not None and b.confidence < MIN_OCR_CONFIDENCE]
        if low:
            st.markdown("Text read with low confidence:")
            st.dataframe(low, hide_index=True, width="stretch")


def show_fields(analysis: Analysis) -> None:
    fields = analysis.report.extraction.extracted_fields
    if not fields:
        st.warning("No fields were extracted.")
        return
    st.dataframe([{
        "Field": label(name), "Value": display_value(f.value),
        "Status": "Check this value" if f.needs_review else "Extracted",
        "Model confidence": "—" if f.confidence is None else f"{f.confidence:.0%}",
        "Method": f.extraction_method, "Page": str(f.page_number or "—"),
        "Evidence": " | ".join(e.text for e in f.evidence) or "None",
    } for name, f in fields.items()], hide_index=True, width="stretch")
    st.caption("Model confidence is the language model's own estimate. It is separate from OCR confidence, and label "
               "rules have none. Fields that could not be found are not listed; nothing is filled in.")


def show_check(check) -> None:
    st.markdown(f"{SEVERITY_ICON[check.severity.value]} **{label(check.check_name)}** — {label(check.status.value)}"
                + (f" · page {check.page_number}" if check.page_number else ""))
    st.text(check.description)
    if check.evidence:
        with st.expander("Evidence"):
            st.json(check.evidence)


def show_verification(analysis: Analysis) -> None:
    verification = analysis.report.verification
    for title, statuses, empty in (
            ("Inconsistencies", INCONSISTENT, "No inconsistency was found by the configured checks."),
            ("Warnings", WARNING, "No warnings.")):
        st.subheader(title)
        found = findings(verification, statuses)
        for check in found:
            show_check(check)
        if not found:
            st.text(empty)
    with st.expander("Other checks"):
        for check in verification.checks:
            if check.status not in INCONSISTENT | WARNING:
                st.text(f"{label(check.check_name)}: {label(check.status.value)}. {check.description}")
    st.subheader("Visual elements")
    st.dataframe([{
        "Element": label(d.element), "Page": d.page_number, "Detected": "Yes" if d.detected else "No",
        "Content": d.decoded_data or "—", "Notes": " ".join(d.notes) or "—"} for d in verification.detections],
        hide_index=True, width="stretch")
    st.subheader("File properties")
    st.json(verification.forensics.model_dump(mode="json"))


def show_risk(analysis: Analysis) -> None:
    risk = analysis.report.verification.risk_assessment
    if risk is None:
        st.warning("No risk assessment is available.")
        return
    st.progress(risk.score / 100)
    st.text(risk.explanation)
    if risk.contributions:
        st.dataframe([{"Points": c.points, "Rule": label(c.rule_id), "Severity": label(c.severity.value),
                       "Why": c.reason} for c in risk.contributions], hide_index=True, width="stretch")


def show_review(analysis: Analysis) -> None:
    report = analysis.report
    with st.form("review"):
        status = st.selectbox("Status", REVIEW_STATUSES, format_func=label)
        note = st.text_area("Note", max_chars=2000)
        if st.form_submit_button("Save review mark"):
            try:
                save_mark(report.source_file_hash, report.filename, status, note)
                st.success("Saved on this computer.")
            except (OSError, ValueError) as exc:
                st.error(f"The mark could not be saved: {exc}")
    try:
        marks = load_marks(report.source_file_hash)
    except (OSError, ValueError) as exc:
        st.error(f"Earlier marks could not be read: {exc}")
        marks = []
    if marks:
        st.dataframe([{"Time (UTC)": m.marked_at, "Status": label(m.status), "Note": m.note} for m in reversed(marks)],
                     hide_index=True, width="stretch")
    st.download_button("Download report (JSON)", json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False),
                       file_name=f"{Path(report.filename).stem}_report.json", mime="application/json")


def show(analysis: Analysis) -> None:
    show_summary(analysis)
    warnings = [*analysis.report.extraction.warnings, *analysis.report.verification.warnings]
    if warnings:
        with st.expander(f"Processing messages ({len(warnings)})"):
            for warning in warnings:
                st.text(warning)
    views = {"Findings": show_verification, "Review priority": show_risk, "Fields": show_fields, "Text": show_text,
             "Preview": show_preview, "Human review": show_review}
    for tab, view in zip(st.tabs(list(views)), views.values()):
        with tab:
            view(analysis)


def main() -> None:
    st.set_page_config(page_title="Doxis document review", page_icon="📄", layout="wide")
    st.title("Doxis document review")
    with st.sidebar:
        st.header("Settings")
        expected = st.multiselect("Elements this document should carry", ["qr", "barcode", "stamp", "signature"],
                                  format_func=lambda e: "QR code" if e == "qr" else label(e))
        use_llm = st.checkbox(f"Use the local model ({OLLAMA_TEXT_MODEL})", value=False,
                              help="Needs Ollama running on this computer. Fields with printed labels work without it.")
        today = st.date_input("Reference date", value=date.today(), help="Used for expiry and metadata checks.")
        st.caption("Everything is processed on this computer.")
    uploaded = st.file_uploader(f"PDF or image, up to {MAX_UPLOAD_MB} MB and {MAX_PAGES} pages",
                                type=["pdf", "png", "jpg", "jpeg", "tif", "tiff"])
    if uploaded is None:
        st.session_state.pop("analysis", None)
        st.info("Upload a document to begin. Doxis points out what a person should look at; "
                "it does not decide whether a document is authentic.")
        return
    key = (uploaded.file_id, tuple(sorted(expected)), use_llm, today)
    # Widgets rerun the script; only analyse again when the file or a setting changed.
    if st.session_state.get("analysis", (None,))[0] != key:
        st.session_state.pop("analysis", None)
        with st.spinner("Analysing the document…"):
            try:
                result = analyze_document(uploaded.getvalue(), uploaded.name, expected_elements=expected, today=today,
                                          ocr=ocr_engine(), use_llm=use_llm)
            except ValueError as exc:  # DocumentError: message is meant for the user
                st.error("This document could not be processed.")
                st.text(str(exc))
                return
        st.session_state["analysis"] = (key, result)
    show(st.session_state["analysis"][1])


if __name__ == "__main__":
    main()
