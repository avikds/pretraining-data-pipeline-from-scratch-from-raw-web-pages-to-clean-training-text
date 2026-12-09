"""
Pretraining Data Pipeline from Scratch: From Raw Web Pages to Clean Training Text

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - html_to_text
import re
import html

BLOCK_TAGS = {
    "article", "blockquote", "body", "br", "div", "footer",
    "h1", "h2", "h3", "h4", "h5", "h6", "head", "header",
    "hr", "html", "li", "nav", "ol", "p", "section", "table",
    "title", "tr", "ul"
}


def html_to_text(page):
    """
    Convert HTML source into clean plain text, with one line per
    block of content.

    Processing steps:
    1. Remove HTML comments.
    2. Remove script and style elements, including their contents.
    3. Remove HTML declarations such as DOCTYPE.
    4. Replace remaining source newline characters with spaces.
    5. Replace block-level tags with newlines and remove other tags.
    6. Decode HTML entities.
    7. Normalize whitespace, remove empty lines, and join the result.
    """

    # 1. Remove HTML comments.
    page = re.sub(r"<!--.*?-->", "", page, flags=re.DOTALL)

    # 2. Remove script and style elements (case-insensitive).
    page = re.sub(
        r"<(script|style)(?=[\s/>])[^>]*>.*?</\1\s*>",
        "",
        page,
        flags=re.IGNORECASE | re.DOTALL
    )

    # 3. Remove HTML declarations such as <!DOCTYPE html>.
    page = re.sub(r"<![^>]*>", "", page)

    # 4. Replace remaining newline characters in the HTML source
    # with spaces.
    page = re.sub(r"[\r\n]", " ", page)

    # 5. Handle HTML tags.
    # Block tags become newlines; all other valid tags are removed.
    def replace_tag(match):
        tag_name = match.group(1).lower()

        if tag_name in BLOCK_TAGS:
            return "\n"

        return ""

    page = re.sub(
        r"</?([A-Za-z][A-Za-z0-9]*)[^>]*>",
        replace_tag,
        page
    )

    # 6. Decode HTML entities (e.g., &amp;, &#39;, &nbsp;).
    page = html.unescape(page)

    # 7. Normalize whitespace in each line, remove empty lines,
    # and join the remaining lines.
    lines = []

    for line in page.splitlines():
        line = re.sub(r"\s+", " ", line).strip()

        if line:
            lines.append(line)

    return "\n".join(lines)

