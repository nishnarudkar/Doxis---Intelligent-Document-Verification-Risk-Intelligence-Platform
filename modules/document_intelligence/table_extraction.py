"""Invoice line items from table layout: columns come from the header row's geometry.

Needs text boxes (OCR or PDF text layer). Values are copied as printed. Nothing is
computed to fill a gap: a missing cell stays absent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from modules.document_intelligence.label_extraction import MIN_OCR_CONFIDENCE, Segment, group_rows, page_segments
from schemas.common import EvidenceSpan
from schemas.extraction import ExtractedField, PageExtraction
from utils.values import field_key, is_regular_amount, parse_amount

_COLUMNS = {
    "description": {"description", "item", "items", "item_description", "particulars", "product", "service", "details",
                    "description_of_goods", "goods", "product_description", "services"},
    "quantity": {"qty", "quantity", "units", "nos", "hours", "hrs"},
    "unit_price": {"unit_price", "price", "rate", "unit_cost", "unit_rate", "price_unit", "rate_unit", "price_each"},
    "amount": {"amount", "total", "line_total", "line_amount", "net_amount", "total_price", "value", "amount_inr",
               "total_amount", "item_total"},
}
# Recognised so that their cells are not mistaken for a neighbouring column; not extracted.
_IGNORED = {"no", "s_no", "sr_no", "sl_no", "serial_no", "line", "hsn", "hsn_code", "sac", "code", "sku", "item_code", "tax",
            "gst", "vat", "tax_rate", "gst_rate", "discount", "disc", "unit", "uom"}
_FOOTER = {
    "subtotal_amount": {"subtotal", "sub_total", "total_before_tax", "net_total", "taxable_amount", "taxable_value"},
    "tax_amount": {"tax", "gst", "vat", "cgst", "sgst", "igst", "sales_tax", "total_tax", "tax_amount"},
    "discount_amount": {"discount"},
    "total_amount": {"total", "grand_total", "total_amount", "amount_due", "total_due", "invoice_total", "balance_due",
                     "total_payable", "net_payable"},
}
_OTHER_CHARGES = {"shipping", "freight", "delivery", "round_off", "rounding", "handling", "cess", "tip", "insurance"}
_MONEY = re.compile(r"^\(?[-−]?\s*(?:[A-Z][A-Za-z]{1,2}\.?\s*|[$€£¥₹]\s*)?[-−]?\d[\d,. ]*\)?$")


@dataclass
class Table:
    items: list[dict[str, str]] = field(default_factory=list)
    evidence: list[EvidenceSpan] = field(default_factory=list)
    footer: dict[str, list[Segment]] = field(default_factory=dict)
    other_charges: list[str] = field(default_factory=list)
    uncertain: bool = False


def _label_key(text: str) -> str:
    """Label without rates and colon: "GST (18%):" -> "gst", "Unit Price (INR)" -> "unit_price"."""
    text = re.sub(r"\([^)]*\)|@?\s*\d+(\.\d+)?\s*%", " ", text)
    return field_key(text)


def _money(text: str) -> bool:
    return bool(_MONEY.match(text.strip())) and parse_amount(text) is not None


def _split(segment: Segment) -> tuple[str, str]:
    """("Total", "INR 5.00") for "Total: INR 5.00"; ("Total", "") for a bare label."""
    label, sep, value = segment.text.partition(":")
    if sep and value.strip():
        return _label_key(label), value.strip()
    return _label_key(segment.text), ""


def _header(row: list[Segment]) -> dict[str, Segment] | None:
    found: dict[str, Segment] = {}
    for segment in row:
        key = _label_key(segment.text)
        column = next((c for c, names in _COLUMNS.items() if key in names), None)
        if column and column not in found:
            found[column] = segment
        elif key in _IGNORED:
            found[f"ignored:{key}"] = segment
    # "Total" alone or "Date | Amount" is not an item table.
    return found if "description" in found and "amount" in found else None


def _nearest(segment: Segment, header: dict[str, Segment]) -> str | None:
    """Column whose header overlaps the cell, else the one with the closest edge or centre."""
    b = segment.bbox

    def distance(h: Segment) -> float:
        a = h.bbox
        if min(a.x2, b.x2) - max(a.x1, b.x1) > 0:
            return 0.0
        return min(abs(a.x1 - b.x1), abs(a.x2 - b.x2), abs(a.x1 + a.x2 - b.x1 - b.x2) / 2)

    ranked = sorted(header, key=lambda c: distance(header[c]))
    if len(ranked) > 1 and distance(header[ranked[0]]) == distance(header[ranked[1]]) == 0:
        return None  # the cell spans two columns
    return ranked[0]


def _read_rows(rows: list[list[Segment]], header: dict[str, Segment]) -> Table:
    table = Table()
    heights = [s.bbox.y2 - s.bbox.y1 for s in header.values()]
    line = sum(heights) / len(heights)
    bottom = max(s.bbox.y2 for s in header.values())
    in_items = True
    for row in rows:
        gap, top = min(s.bbox.y1 for s in row) - bottom, row[0]
        footer = _footer(row)
        if footer:
            name, value = footer
            in_items = False
            if name in _FOOTER:
                table.footer.setdefault(name, []).append(value)
            else:
                table.other_charges.append(name)
            table.uncertain |= _weak(value)
            bottom = max(s.bbox.y2 for s in row)
            continue
        if gap > 8 * line or (not in_items and gap > 5 * line):
            break  # unrelated content further down the page
        if not in_items:
            continue
        cells: dict[str, Segment] = {}
        for segment in row:
            # A serial number printed left of the descriptions, with or without its own header.
            if re.fullmatch(r"\d{1,3}[.)]?", segment.text.strip()) and segment.bbox.x2 <= header["description"].bbox.x1:
                continue
            column = _nearest(segment, header)
            if column and column.startswith("ignored:"):
                continue
            if column is None or column in cells:
                # Several text cells under the description column form one description.
                if column == "description" and not _money(segment.text):
                    cells[column] = Segment(f"{cells[column].text} {segment.text}", segment.page, cells[column].bbox,
                                            cells[column].confidence, segment.source)
                else:
                    table.uncertain = True
                continue
            cells[column] = segment
        if "amount" in cells and _money(cells["amount"].text) and "description" in cells:
            item = {"label": cells["description"].text, "value": cells["amount"].text}
            for column in ("quantity", "unit_price"):
                if column in cells and parse_amount(cells[column].text) is not None:
                    item[column] = cells[column].text
                elif column in cells:
                    table.uncertain = True
            table.items.append(item)
            # The whole row supports the item, in reading order.
            table.evidence.append(EvidenceSpan(page_number=top.page, text=" ".join(s.text for s in row),
                                               bbox=cells["amount"].bbox, source=top.source))
            table.uncertain |= any(_weak(cells[c]) for c in cells if c != "description")
        elif set(cells) == {"description"} and table.items and gap < 1.2 * line:
            table.items[-1]["label"] += " " + cells["description"].text  # wrapped description
        elif "amount" in cells and _money(cells["amount"].text):
            table.uncertain = True  # an amount we cannot attribute must not be dropped silently
        bottom = max(s.bbox.y2 for s in row)
    return table


def _weak(segment: Segment) -> bool:
    low = segment.confidence is not None and segment.confidence < MIN_OCR_CONFIDENCE
    return low or not is_regular_amount(segment.text.partition(":")[2] or segment.text)


def _footer(row: list[Segment]) -> tuple[str, Segment] | None:
    """(field or charge name, segment holding the amount) if the row is a totals line."""
    for i, segment in enumerate(row):
        key, value = _split(segment)
        name = next((f for f, names in _FOOTER.items() if key in names), None)
        if name is None and key in _OTHER_CHARGES:
            name = key
        if name is None:
            continue
        if value and _money(value):
            return name, segment
        amounts = [s for s in row[i + 1:] if _money(s.text)]
        # The last amount on the row: "GST 18% | 100.00 | 18.00" ends with the tax itself.
        if not value and amounts:
            return name, amounts[-1]
    return None


def find_tables(pages: list[PageExtraction]) -> list[Table]:
    tables = []
    for page in pages:
        segments = page_segments(page)
        if any(s.bbox is None for s in segments):
            continue
        rows = group_rows(segments)
        for i, row in enumerate(rows):
            header = _header(row)
            if header:
                table = _read_rows(rows[i + 1:], header)
                if table.items:
                    tables.append(table)
    return tables


def _field(segment: Segment, uncertain: bool) -> ExtractedField:
    value = segment.text.partition(":")[2].strip() or segment.text
    return ExtractedField(value=value, page_number=segment.page, extraction_method="table_layout",
                          evidence=[EvidenceSpan(page_number=segment.page, text=segment.text, bbox=segment.bbox,
                                                 source=segment.source)],
                          needs_review=uncertain or _weak(segment))


def extract_table_fields(pages: list[PageExtraction]) -> tuple[dict[str, ExtractedField], list[str]]:
    """(fields, warnings) for the invoice's item table, if there is exactly one."""
    tables = find_tables(pages)
    if not tables:
        return {}, []
    if len(tables) > 1:
        return {}, ["Several item tables were found; line items were not extracted because their totals cannot be "
                    "attributed reliably."]
    (table,) = tables
    warnings = []
    out = {"line_items": ExtractedField(value=table.items, page_number=table.evidence[0].page_number,
                                        evidence=table.evidence, extraction_method="table_layout",
                                        needs_review=table.uncertain)}
    for name, segments in table.footer.items():
        # Two tax lines are two charges even when their amounts are equal (CGST = SGST).
        several = len(segments) > 1
        if several and name != "total_amount":
            # CGST + SGST and similar: there is no single printed value to copy.
            warnings.append(f"Several values are printed for '{name}'; totals need a manual check.")
            table.other_charges.append(name)
            continue
        out[name] = _field(segments[-1], several)
    if table.other_charges:
        warnings.append("Charges without a dedicated field were found "
                        f"({', '.join(sorted(set(table.other_charges)))}); totals need a manual check.")
        # Arithmetic over the known parts alone would raise a false inconsistency.
        for name in ("total_amount", "line_items"):
            if name in out:
                out[name] = out[name].model_copy(update={"needs_review": True})
    return out, warnings + row_problems(table.items)


def row_problems(items: list[dict[str, Any]]) -> list[str]:
    """Rows whose printed quantity x unit price differs from the printed amount.

    Uses only values read from the layout, never values proposed by a language model.
    """
    return [f"Line item {number}: quantity {item['quantity']} x unit price {item['unit_price']} does not equal "
            f"the printed amount {item['value']}." for number, item in enumerate(items, start=1) if row_mismatch(item)]


def row_mismatch(item: Any) -> tuple[Decimal, Decimal, Decimal] | None:
    """(quantity, unit price, amount) when quantity x unit price differs from the printed amount, else None."""
    if not isinstance(item, dict):
        return None
    parts = [parse_amount(item.get(k)) for k in ("quantity", "unit_price", "value")]
    if None in parts:
        return None
    quantity, price, amount = map(Decimal, parts)
    # Unit prices are printed rounded, so the tolerance grows with the quantity.
    if abs(quantity * price - amount) > Decimal("0.01") + abs(quantity) * Decimal("0.005"):
        return quantity, price, amount
    return None
