"""Local PDF bibliographic metadata for the MaskingLens library."""
import re
import unicodedata
from pathlib import Path
import fitz
import streamlit as st

TITLE_OVERRIDES = {
    "wicherkiewicz": "Relations Between Social Camouflaging, Life Satisfaction, and Depression Among Polish Women with ADHD",
    "hartung": "Gender Differences in the Diagnosis of Mental Disorders: Conclusions and Controversies of the DSM-IV",
    "fraticelli": "Gender differences in attention deficit hyperactivity disorder: an update of the current evidence",
    "miller": "‘Masking Is Life’: Experiences of Masking in Autistic and Nonautistic Adults",
    "tierney": "Looking behind the mask: Social coping strategies of girls on the autistic spectrum",
}

@st.cache_data(show_spinner=False)
def publication_info(path, modified):
    result = {"title": "", "abstract": "", "doi": "", "pages": 0}
    if not Path(path).is_file():
        return result
    try:
        with fitz.open(path) as doc:
            result["pages"] = len(doc)
            text = unicodedata.normalize("NFKC", doc[0].get_text())
            title = (doc.metadata.get("title") or "").strip()
            for prefix, override in TITLE_OVERRIDES.items():
                if Path(path).name.casefold().startswith(prefix):
                    title = override
                    break
            result["title"] = title
            # Only use DOI printed on the first page or in its metadata.
            match = re.search(r"(?:https?://(?:dx\.)?doi\.org/|\bdoi\s*:?\s*)(10\.\d{4,9}/[-._;()/:A-Z0-9]+)", text, re.I)
            if match:
                result["doi"] = match.group(1).rstrip(".,;)")
            match = re.search(r"(?im)^\s*(?:abstract|summary|sommario)\s*[:.]?\s*(?=\S)", text)
            if match:
                body = text[match.end():]
                stop = re.search(r"(?im)^\s*(?:keywords?\b|key words\b|introduction\b|background and aims\s*$|correspondence\b|accepted:|©|references\s*$)", body)
                if stop:
                    body = body[:stop.start()]
                body = re.sub(r"[-\u00ad]\s*\n\s*", "", body)
                body = " ".join(body.split())
                if len(body) >= 100:
                    result["abstract"] = body[:3500]
    except Exception:
        pass
    return result
