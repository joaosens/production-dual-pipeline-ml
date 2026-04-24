from __future__ import annotations

import re

from unidecode import unidecode

CARAGUATATUBA_HIGHWAY = "doutor manoel hyppolito rego caraguatatuba"
KM_PATTERN = re.compile(r"\bkm\b\.?\s*(\d+(?:[.,]\d+)?)", re.IGNORECASE)


def clean_highway_name(raw_highway: str) -> str:
    highway = unidecode(raw_highway or "")
    highway = re.sub(r"^•\s*", "", highway)
    highway = re.sub(r"^Rodovia\s+", "", highway, flags=re.IGNORECASE)
    highway = re.sub(r"\(SP\)\.?$", "", highway, flags=re.IGNORECASE)
    highway = re.sub(r",?\s*km\s*\d+(?:[.,]\d+)?", "", highway, flags=re.IGNORECASE)
    highway = re.sub(r"[-–—]+", " ", highway)
    highway = re.sub(r"\s+", " ", highway)
    return highway.lower().strip(" .,-")


def extract_km_value(*text_chunks: str | None) -> str | None:
    for chunk in text_chunks:
        if not chunk:
            continue
        normalized = unidecode(chunk)
        match = KM_PATTERN.search(normalized)
        if match is None:
            continue
        km_value = match.group(1).replace(",", ".").strip()
        if "." in km_value:
            km_value = km_value.rstrip("0").rstrip(".")
        return km_value
    return None


def is_caraguatatuba_highway(
    raw_highway: str,
    context_text: str | None = None,
) -> bool:
    cleaned_highway = clean_highway_name(raw_highway)
    if cleaned_highway == CARAGUATATUBA_HIGHWAY:
        return True

    normalized_context = unidecode(context_text or "").lower()
    return (
        "doutor manoel hyppolito rego" in cleaned_highway
        and "caraguatatuba" in normalized_context
    )


def build_market_highway(
    raw_highway: str,
    *,
    context_text: str | None = None,
) -> str | None:
    highway = clean_highway_name(raw_highway)
    if not is_caraguatatuba_highway(raw_highway, context_text):
        return highway

    km_value = extract_km_value(raw_highway, context_text)
    if km_value is None:
        return None

    return f"{CARAGUATATUBA_HIGHWAY}_{km_value}"
