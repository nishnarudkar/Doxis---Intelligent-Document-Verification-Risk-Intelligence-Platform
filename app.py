import json
from datetime import datetime
from pathlib import Path

import streamlit as st
from modules.document_processor import process_uploaded_document
from modules.ocr_engine import extract_text_from_image
from modules.visual_detection import detect_qr, detect_stamp_presence, detect_signature_presence
from modules.validation_engine import validate_document
from modules.risk_assessment import calculate_risk

st.set_page_config(page_title="Intelligent Document Verification", page_icon="📄", layout="wide")
st.title("📄 Intelligent Document Verification & Risk Assessment")
st.caption("48-hour MVP • General-purpose PDF and image document analysis")

with st.sidebar:
    st.header("Verification settings")
    require_qr = st.checkbox("QR code is expected for this document", value=False)
    require_stamp = st.checkbox("Stamp is expected for this document", value=False)
    require_signature = st.checkbox("Signature is expected for this document", value=False)
    st.divider()
    st.caption("Presence checks are heuristic. They do not establish authenticity.")

uploaded = st.file_uploader("Upload a document", type=["pdf", "png", "jpg", "jpeg", "tif", "tiff"])

if uploaded:
    with st.spinner("Processing document..."):
        try:
            doc = process_uploaded_document(uploaded)
            page_results = []
            for idx, page in enumerate(doc["pages"]):
                image = page["image"]
                ocr_text, ocr_status = extract_text_from_image(image)
                qr = detect_qr(image)
                stamp = detect_stamp_presence(image)
                signature = detect_signature_presence(image)
                page_results.append({
                    "page": idx + 1,
                    "ocr_text": ocr_text,
                    "ocr_status": ocr_status,
                    "qr": qr,
                    "stamp": stamp,
                    "signature": signature,
                    "image": image,
                    "source": page["source"],
                })

            combined_text = "\n".join(p["ocr_text"] for p in page_results).strip()
            validation = validate_document(
                combined_text, page_results,
                require_qr=require_qr,
                require_stamp=require_stamp,
                require_signature=require_signature,
            )
            risk = calculate_risk(validation)
        except Exception as exc:
            st.error(f"Could not process this document: {exc}")
            st.stop()

    st.success(f"Processed {doc['page_count']} page(s) from **{uploaded.name}**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Pages", doc["page_count"])
    c2.metric("Extracted characters", len(combined_text))
    c3.metric("Risk score", f"{risk['score']}/100", risk["level"])

    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Extracted text", "Visual checks", "Validation & report"])

    with tab1:
        st.subheader("Document preview")
        for p in page_results:
            st.markdown(f"**Page {p['page']}**")
            st.image(p["image"], use_container_width=True)
            if p["ocr_status"] != "available":
                st.warning(f"OCR status: {p['ocr_status']}")

    with tab2:
        st.subheader("Extracted text")
        st.text_area("OCR / text output", combined_text or "No text was extracted.", height=350)
        st.caption("Text extraction is not the same as understanding or verifying the document.")

    with tab3:
        for p in page_results:
            st.markdown(f"**Page {p['page']}**")
            a, b, c = st.columns(3)
            a.metric("QR detected", "Yes" if p["qr"]["detected"] else "No")
            b.metric("Stamp-like mark", "Yes" if p["stamp"]["detected"] else "No")
            c.metric("Signature-like mark", "Yes" if p["signature"]["detected"] else "No")
            if p["qr"]["detected"]:
                st.write("Decoded QR content:", p["qr"].get("data", ""))
            st.caption("Stamp/signature results indicate visual presence only, not genuineness.")

    with tab4:
        st.subheader("Risk assessment")
        st.metric("Risk score", f"{risk['score']}/100", risk["level"])
        st.progress(risk["score"] / 100)
        st.write(risk["summary"])
        st.subheader("Validation checks")
        for check in validation["checks"]:
            icon = "✅" if check["status"] == "pass" else ("⚠️" if check["status"] == "warning" else "❌")
            st.write(f"{icon} **{check['name']}** — {check['details']}")

        report = {
            "filename": uploaded.name,
            "processed_at": datetime.utcnow().isoformat() + "Z",
            "page_count": doc["page_count"],
            "extracted_text": combined_text,
            "pages": [
                {
                    "page": p["page"],
                    "ocr_status": p["ocr_status"],
                    "qr": p["qr"],
                    "stamp": p["stamp"],
                    "signature": p["signature"],
                } for p in page_results
            ],
            "validation": validation,
            "risk_assessment": risk,
            "limitations": [
                "Risk score is a rule-based review-priority indicator, not a probability of fraud.",
                "QR decoding does not verify the destination or establish document authenticity.",
                "Stamp and signature checks detect visual presence only, not authenticity or identity.",
            ],
        }
        st.download_button(
            "Download verification report (JSON)",
            data=json.dumps(report, indent=2, ensure_ascii=False),
            file_name=f"{Path(uploaded.name).stem}_verification_report.json",
            mime="application/json",
        )
else:
    st.info("Upload a PDF or image to begin. For scanned PDFs, install Tesseract OCR to enable OCR.")
    st.markdown("""
    **MVP capabilities**
    - PDF rendering and image preprocessing
    - Text extraction / OCR
    - QR code decoding
    - Heuristic stamp and signature presence checks
    - Configurable validation rules and explainable risk score
    """)
