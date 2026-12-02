"""Layout-aware invoice tables, document scope and weak classification signals."""

from __future__ import annotations

import pytest

from modules.document_intelligence import extraction as ex
from modules.document_intelligence.classification import DocumentScope, classify_document, document_scope
from modules.document_intelligence.table_extraction import extract_table_fields, find_tables, row_problems
from modules.verification.consistency import check_arithmetic
from modules.verification.risk import assess_risk
from public_datasets.evaluation.evaluation_runner import evaluate_dataset
from public_datasets.evaluation.predictors import OracleTextPredictor
from public_datasets.normalization.schema import NormalizedSample, TextBlock
from schemas.common import CheckStatus as S, DocumentType
from schemas.extraction import PageExtraction

X = (0, 300, 400, 520)


def cells(*rows, confidence=0.95, step=40):
    """Rows of (x, text) cells, or plain strings placed on the standard columns."""
    out = []
    for r, row in enumerate(rows):
        for x, text in (row if isinstance(row[0], tuple) else zip(X, row)):
            if text:
                out.append({"text": text, "confidence": confidence,
                            "bbox": {"x1": x, "y1": r * step, "x2": x + 8 * len(text), "y2": r * step + 20}})
    return out


HEAD = ("Description", "Qty", "Unit Price", "Amount")
A, B = ("Bracket", "2", "INR 5.00", "INR 10.00"), ("Cable", "1", "INR 20.00", "INR 20.00")


def foot(label, value):
    return [(400, label), (520, value)]


def page(*rows, **kw):
    return PageExtraction(page_number=1, text_blocks=cells(*rows, **kw), ocr_engine="paddleocr")


def extraction(*rows, **kw):
    blocks = cells(*rows, **kw)
    return ex.build_extraction_result(filename="a.png", source_file_hash="a" * 64, use_llm=False, page_results=[
        {"page_number": 1, "text": "TAX INVOICE\n" + "\n".join(b["text"] for b in blocks), "text_blocks": blocks,
         "ocr_engine": "paddleocr"}])


TOTALS = (foot("Subtotal", "INR 30.00"), foot("GST (18%)", "INR 5.40"), foot("Grand Total", "INR 35.40"))


def test_all_columns_and_totals():
    fields, warnings = extract_table_fields([page(HEAD, A, B, *TOTALS)])
    assert fields["line_items"].value == [
        {"label": "Bracket", "value": "INR 10.00", "quantity": "2", "unit_price": "INR 5.00"},
        {"label": "Cable", "value": "INR 20.00", "quantity": "1", "unit_price": "INR 20.00"}]
    assert {k: f.value for k, f in fields.items() if k != "line_items"} == {
        "subtotal_amount": "INR 30.00", "tax_amount": "INR 5.40", "total_amount": "INR 35.40"}
    assert len(fields["line_items"].evidence) == 2 and fields["tax_amount"].evidence[0].bbox and not warnings
    assert all(f.confidence is None and not f.needs_review for f in fields.values())


@pytest.mark.parametrize("head", [("Item", "Quantity", "Rate", "Total"), ("Particulars", "Nos", "Price", "Line Total"),
                                  ("Product", "Units", "Rate (INR)", "Amount (INR)")])
def test_header_wording(head):
    assert len(extract_table_fields([page(head, A, B)])[0]["line_items"].value) == 2


@pytest.mark.parametrize("head", [("Date", "", "", "Amount"), ("Description", "Qty", "", ""), ("Name", "Total", "", "")])
def test_not_an_item_table(head):
    assert find_tables([page(head, ("x", "1", "2", "3.00"))]) == []


def test_missing_cells_stay_absent():
    fields, _ = extract_table_fields([page(HEAD, ("Bracket", "", "", "INR 10.00"))])
    assert fields["line_items"].value == [{"label": "Bracket", "value": "INR 10.00"}]


def test_wrapped_description_and_serial_numbers():
    rows = [[(60, "Description"), (300, "Qty"), (520, "Amount")], [(0, "1"), (60, "Bracket"), (300, "2"), (520, "10.00")],
            [(60, "with warranty")], [(0, "2."), (60, "Cable"), (300, "1"), (520, "20.00")]]
    items = extract_table_fields([page(*rows, step=24)])[0]["line_items"].value
    assert [(i["label"], i["quantity"]) for i in items] == [("Bracket with warranty", "2"), ("Cable", "1")]


def test_extra_columns_do_not_leak():
    rows = [[(0, "Description"), (200, "HSN Code"), (300, "Qty"), (400, "GST %"), (520, "Amount")],
            [(0, "Bracket"), (200, "8471"), (300, "2"), (400, "18%"), (520, "10.00")]]
    assert extract_table_fields([page(*rows)])[0]["line_items"].value == [{"label": "Bracket", "value": "10.00", "quantity": "2"}]
    e = extraction(*rows)
    assert "tax_amount" not in e.extracted_fields  # "GST %" is a column, not a label


def test_unattributable_amount_marks_uncertain():
    assert extract_table_fields([page(HEAD, A, [(520, "INR 99.00")])])[0]["line_items"].needs_review


def test_low_ocr_confidence_marks_uncertain():
    assert extract_table_fields([page(HEAD, A, confidence=.4)])[0]["line_items"].needs_review


def test_several_tables_are_not_guessed():
    fields, warnings = extract_table_fields([page(HEAD, A), page(HEAD, B)])
    assert fields == {} and "Several item tables" in warnings[0]


def test_text_without_boxes_has_no_table():
    assert extract_table_fields([PageExtraction(page_number=1, text="Description Qty Amount\nA 1 2.00")]) == ({}, [])


@pytest.mark.parametrize("row,bad", [(("2", "5.00", "10.00"), False), (("2", "5.00", "11.00"), True), (("3", "3.33", "10.00"), False),
                                     (("3", "3.33", "9.99"), False), (("3", "x", "10.00"), False), (("2", None, "10.00"), False)])
def test_row_arithmetic(row, bad):
    item = {"label": "a", **{k: v for k, v in zip(("quantity", "unit_price", "value"), row) if v is not None}}
    assert bool(row_problems([item])) is bad


@pytest.mark.parametrize("total,status", [("INR 35.40", S.PASS), ("INR 95.40", S.MISMATCH)])
def test_total_checked_from_layout(total, status):
    e = extraction(HEAD, A, B, TOTALS[0], TOTALS[1], foot("Grand Total", total))
    checks = check_arithmetic(e)
    assert next(c for c in checks if c.check_name == "Invoice total").status == status


@pytest.mark.parametrize("extra", [[foot("CGST (9%)", "INR 2.70"), foot("SGST (9%)", "INR 2.70")],
                                   [foot("GST", "INR 5.40"), foot("Shipping", "INR 4.00")]])
def test_unsupported_charges_never_raise_an_inconsistency(extra):
    e = extraction(HEAD, A, B, TOTALS[0], *extra, foot("Grand Total", "INR 39.40"))
    assert all(c.status != S.MISMATCH for c in check_arithmetic(e))
    assert any("manual check" in w for w in e.warnings)
    if len(extra) == 2 and "CGST" in extra[0][0][1]:
        assert "tax_amount" not in e.extracted_fields


def test_llm_cannot_replace_layout_amounts(monkeypatch):
    monkeypatch.setattr(ex, "generate_json", lambda *a, **k: {"document_type": "invoice", "fields": {
        "line_items": {"value": [{"label": "Bracket", "value": "INR 35.40"}], "evidence": "Bracket"},
        "total_amount": {"value": "INR 30.00", "evidence": "INR 30.00", "confidence": 1}}})
    blocks = cells(HEAD, A, B, *TOTALS)
    e = ex.build_extraction_result(filename="a", source_file_hash="a" * 64, page_results=[
        {"page_number": 1, "text": "TAX INVOICE\n" + "\n".join(b["text"] for b in blocks), "text_blocks": blocks, "ocr_engine": "paddleocr"}])
    assert len(e.extracted_fields["line_items"].value) == 2 and e.extracted_fields["total_amount"].value == "INR 35.40"


def line_checks(e):
    return [c for c in check_arithmetic(e) if c.check_name.startswith("Line item")]


def test_wrong_row_is_an_inconsistency_with_its_numbers():
    # The amounts add up to the printed subtotal and total, so only the row itself is wrong.
    wrong = ("Bracket", "2", "INR 5.00", "INR 11.00")
    e = extraction(HEAD, wrong, B, foot("Subtotal", "INR 31.00"), foot("Grand Total", "INR 31.00"))
    (c,) = line_checks(e)
    assert c.status == S.MISMATCH and c.rule_id == "arithmetic_mismatch" and c.check_name == "Line item 1"
    assert c.evidence["computed"] == "10.00" and c.evidence["printed"] == "INR 11.00" and c.evidence["label"] == "Bracket"
    risk = assess_risk(check_arithmetic(e))
    assert risk.score == 25 and str(getattr(risk.category, "value", risk.category)) == "moderate"


def test_correct_rows_give_no_line_item_check():
    assert line_checks(extraction(HEAD, A, B, *TOTALS)) == []


def test_uncertain_table_turns_a_wrong_row_into_review():
    e = extraction(HEAD, ("Bracket", "2", "INR 5.00", "INR 11.00"), [(520, "INR 99.00")])
    assert [c.status for c in line_checks(e)] == [S.NEEDS_REVIEW]


def test_rows_not_read_from_the_layout_are_not_checked():
    e = extraction(HEAD, ("Bracket", "2", "INR 5.00", "INR 11.00"))
    items = e.extracted_fields["line_items"].model_copy(update={"extraction_method": "llm"})
    e = e.model_copy(update={"extracted_fields": {**e.extracted_fields, "line_items": items}})
    assert line_checks(e) == []


def test_tables_only_apply_to_invoices():
    blocks = cells(HEAD, A)
    e = ex.build_extraction_result(filename="a", source_file_hash="a" * 64, use_llm=False, page_results=[
        {"page_number": 1, "text": "hello", "text_blocks": blocks, "ocr_engine": "paddleocr"}])
    assert "line_items" not in e.extracted_fields


# ---------------------------------------------------------------- classification

LONG = "lorem ipsum dolor " * 20


@pytest.mark.parametrize("text,kind", [
    ("Passport\n" + LONG, DocumentType.IDENTITY_DOCUMENT), (LONG + " passport", DocumentType.GENERAL),
    (LONG + " I certify that this is so", DocumentType.GENERAL),
    (LONG + " passport nationality", DocumentType.IDENTITY_DOCUMENT)])
def test_single_signal_counts_only_in_the_title(text, kind):
    assert classify_document(text)[0] == kind


FORM = ["Name: ____", "Department:", "Date ______", "Reason for request: travel", "Approved by:", "Cost (USD) ....."]


@pytest.mark.parametrize("lines,kind,scope", [
    (FORM, DocumentType.GENERAL, DocumentScope.GENERIC_FORM), (FORM[:4], DocumentType.GENERAL, DocumentScope.UNKNOWN),
    (["Dear Sir,", "We met at 10:30.", "http://x.invalid"] * 4, DocumentType.GENERAL, DocumentScope.UNKNOWN),
    ([], DocumentType.GENERAL, DocumentScope.UNKNOWN), (FORM, DocumentType.APPLICATION, DocumentScope.SUPPORTED)])
def test_scope(lines, kind, scope):
    assert document_scope(kind, [PageExtraction(page_number=1, text="\n".join(lines))]) == scope


def test_generic_forms_are_scoped_not_scored_as_application():
    sample = NormalizedSample(sample_id="1", dataset_name="funsd", document_type="application", classification_label="form",
                              ocr_ground_truth="\n".join(FORM), metadata={"document_scope": "generic_form"})
    data = evaluate_dataset([sample], predict_fn=OracleTextPredictor()).to_dict()
    assert data["document_scope"] == {"generic_form": 1} and data["classification_metrics"]["accuracy"] is None
    assert "classification" in data["unsupported_metrics"]


def test_oracle_text_keeps_line_layout():
    sample = NormalizedSample(sample_id="1", dataset_name="funsd", ocr_ground_truth=" ".join(FORM),
                              text_blocks=[TextBlock(text=line) for line in FORM])
    assert OracleTextPredictor()(sample)["document_scope"] == "generic_form"
