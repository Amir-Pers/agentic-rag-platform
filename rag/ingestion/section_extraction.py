"""
Section extraction for structured PDF documents.

Splits page-level Documents into section-level Documents by detecting
topic headings, e.g.:

    شرایط لغو رزرو
    • لغو رایگان تا ۴۸ ساعت قبل از تاریخ ورود امکانپذیر است...

    قوانین و مقررات هتل
    • استعمال دخانیات در اتاقها ممنوع است...

Detection is intentionally NOT tied to hotels, Persian, or any fixed
vocabulary. A line is treated as a heading purely by document
structure: it is short, contains no bullet marker of its own, does
not end mid-sentence, and is immediately followed by a bulleted list.
This is a common structural pattern across many kinds of documents
(policies, FAQs, manuals), so this also works — to a reasonable
degree — on non-hotel PDFs with the same "short label, then bullet
list" layout. Front matter that never precedes a bulleted list (title,
document code, update date, contact info, page footers, ...) is
naturally excluded and falls under section=None or whatever section
was already open, with no hardcoded list of things to ignore.

If no heading is identifiable anywhere in a document, all of its
content is attributed to section=None. That is the expected fallback
for unstructured or non-matching documents, not an error condition.
"""

import re

from langchain_core.documents import Document


# Bullet markers seen at the start of a list item line.
_BULLET_CHARS = "•\u2022\u25AA\u25CF\u25CB\u25BA\u00B7\\-*"
_BULLET_LINE_PATTERN = re.compile(
    rf"^\s*(?:[{_BULLET_CHARS}]\s+|[۰-۹0-9]+[.)]\s+)"
)

# Page footers such as "صفحه 1 از 2", "صفحه" (bare, when the page
# number got lost/misplaced during extraction), "Page 1 of 2" — layout
# noise, never a real heading, and stripped out of section content too.
_PAGE_FOOTER_PATTERN = re.compile(
    r"^\s*(?:صفحه(?:\s*[۰-۹0-9]+)?(?:\s*از\s*[۰-۹0-9]+)?"
    r"|page(?:\s*\d+)?(?:\s*of\s*\d+)?)\s*$",
    re.IGNORECASE,
)

# A heading must contain at least one actual letter (Persian/Arabic or
# Latin) — filters out stray punctuation/number-only lines.
_HAS_LETTER_PATTERN = re.compile(r"[A-Za-z\u0600-\u06FF]")

# Punctuation that marks the end of a sentence/clause. A real heading
# label doesn't end with these (a wrapped body sentence does).
_SENTENCE_END_CHARS = ".؟!،,:"

_DASH = r"[-–—]"

# Headings observed so far are short (10-25 chars). This bound is
# generous on purpose to tolerate longer topic labels while still
# rejecting full sentences.
_MAX_HEADING_LENGTH = 60


def _normalize_heading(text: str) -> str:
    """
    Normalize superficial whitespace/punctuation differences so that
    equivalent headings compare equal.
    """
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(rf"\s*{_DASH}\s*", " — ", text)

    return text.strip()


def _is_bullet_line(line: str) -> bool:
    return _BULLET_LINE_PATTERN.match(line) is not None


def _is_page_footer(line: str) -> bool:
    return _PAGE_FOOTER_PATTERN.match(line) is not None


def _next_non_blank(lines: list[str], start_index: int) -> str | None:
    """
    Return the first non-blank, non-footer line at or after
    `start_index`, or None if there isn't one.
    """
    for line in lines[start_index:]:
        stripped = line.strip()

        if not stripped or _is_page_footer(stripped):
            continue

        return stripped

    return None


def _is_heading_candidate(line: str) -> bool:
    """
    Return True when `line`, taken on its own, structurally could be a
    heading: short, not a bullet item, not a footer, contains a
    letter, and does not end mid-sentence.
    """
    stripped = line.strip()

    if not stripped:
        return False

    if len(stripped) > _MAX_HEADING_LENGTH:
        return False

    if _is_bullet_line(stripped):
        return False

    if _is_page_footer(stripped):
        return False

    if not _HAS_LETTER_PATTERN.search(stripped):
        return False

    if stripped[-1] in _SENTENCE_END_CHARS:
        return False

    return True


def _find_section_lines(lines: list[str]) -> list[tuple[int, str]]:
    """
    Find all identifiable section headings and their line indexes.

    A line qualifies as a heading only when it is a heading candidate
    AND the next non-blank line is a bulleted list item — a heading
    with no list under it (e.g. a document title, a metadata line)
    does not count.
    """
    sections = []

    for index, line in enumerate(lines):
        if not _is_heading_candidate(line):
            continue

        next_line = _next_non_blank(lines, index + 1)

        if next_line is not None and _is_bullet_line(next_line):
            sections.append((index, _normalize_heading(line)))

    return sections


def _build_section_document(
    document: Document,
    content_lines: list[str],
    section: str | None,
) -> Document:
    """
    Build a Document representing one extracted section, with page
    footer noise lines stripped from the content.
    """
    metadata = document.metadata.copy()
    metadata["section"] = section

    cleaned_lines = [
        line for line in content_lines
        if not _is_page_footer(line.strip())
    ]

    return Document(
        page_content="\n".join(cleaned_lines).strip(),
        metadata=metadata,
    )


def extract_sections(documents: list[Document]) -> list[Document]:
    """
    Split page-level documents into section-level documents.

    Lines that structurally look like a heading — short, not a bullet
    item, immediately followed by a bulleted list — are treated as
    section boundaries. A section started on one page carries over to
    the next page of the same source document until a new heading is
    found. If no heading is identifiable, content falls back to
    section=None.

    Returns:
        Section-level LangChain Documents.
    """
    extracted_documents: list[Document] = []
    current_section: str | None = None
    current_source: object = object()  # sentinel, never equals a real source

    for document in documents:
        source = document.metadata.get("source")

        if source != current_source:
            current_section = None
            current_source = source

        lines = document.page_content.splitlines()

        section_boundaries = _find_section_lines(lines)

        if not section_boundaries:
            extracted_documents.append(
                _build_section_document(
                    document=document,
                    content_lines=lines,
                    section=current_section,
                )
            )
            continue

        first_boundary_index = section_boundaries[0][0]

        if first_boundary_index > 0:
            prefix_lines = lines[:first_boundary_index]
            prefix_content = "\n".join(prefix_lines).strip()

            if prefix_content:
                extracted_documents.append(
                    _build_section_document(
                        document=document,
                        content_lines=prefix_lines,
                        section=current_section,
                    )
                )

        for index, (start_line, section) in enumerate(section_boundaries):
            if index + 1 < len(section_boundaries):
                end_line = section_boundaries[index + 1][0]
                section_lines = lines[start_line:end_line]
            else:
                section_lines = lines[start_line:]

            extracted_documents.append(
                _build_section_document(
                    document=document,
                    content_lines=section_lines,
                    section=section,
                )
            )

            current_section = section

    return extracted_documents