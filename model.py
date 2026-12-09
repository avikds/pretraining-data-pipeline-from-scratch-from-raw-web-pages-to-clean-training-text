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

# Step 2 - CharLM
import math
from collections import Counter


class CharLM:
    """
    Character n-gram language model with additive smoothing.

    The model predicts the next character using the preceding characters.
    It backs off to shorter contexts when longer contexts have insufficient
    training data.
    """

    def __init__(self, text, order=5, alpha=4.0, vocab_size=256):
        """
        Initialize the character n-gram language model.

        Args:
            text (str): Training text.
            order (int): Maximum n-gram order.
            alpha (float): Additive smoothing parameter.
            vocab_size (int): Assumed character vocabulary size.
        """
        if order < 1:
            raise ValueError("order must be at least 1.")

        if alpha <= 0:
            raise ValueError("alpha must be greater than 0.")

        if vocab_size <= 0:
            raise ValueError("vocab_size must be greater than 0.")

        self.order = order
        self.alpha = alpha
        self.vocab_size = vocab_size

        # Store n-gram counts and context counts for each context length.
        # Index k stores counts for contexts of exactly k characters.
        self.ngram_counts = [
            Counter() for _ in range(order)
        ]

        self.context_counts = [
            Counter() for _ in range(order)
        ]

        # Count every character and its preceding context.
        for i, ch in enumerate(text):
            for k in range(order):

                # A context of length k requires at least k preceding
                # characters in the training text.
                if i < k:
                    continue

                context = text[i - k:i] if k > 0 else ""

                # N_k(context, ch): number of occurrences of this
                # context-character combination.
                self.ngram_counts[k][(context, ch)] += 1

                # N_k(context): number of occurrences of this context
                # followed by any character.
                self.context_counts[k][context] += 1

    def prob(self, context, ch):
        """
        Calculate the probability of character ch following context.

        The probability is calculated recursively using additive
        smoothing, starting with a uniform character distribution
        and backing off through progressively longer contexts.

        Args:
            context (str): Previously observed characters.
            ch (str): Character whose probability is being calculated.

        Returns:
            float: Probability of ch given context.
        """
        # Consider at most order - 1 preceding characters.
        m = min(len(context), self.order - 1)

        # Start with a uniform distribution over the vocabulary.
        probability = 1.0 / self.vocab_size

        # Refine the probability using contexts of increasing length.
        for k in range(m + 1):

            # Obtain the last k characters of the supplied context.
            current_context = context[-k:] if k > 0 else ""

            # Number of times this context was followed by ch.
            count = self.ngram_counts[k][(current_context, ch)]

            # Total number of times this context was followed
            # by any character.
            total = self.context_counts[k][current_context]

            # Additive smoothing with the probability from
            # the previous, shorter context.
            probability = (
                count + self.alpha * probability
            ) / (
                total + self.alpha
            )

        return probability

    def bits_per_char(self, text):
        """
        Calculate the average negative log-probability in bits per character.

        Each character is evaluated using the preceding order - 1
        characters as its context.

        Args:
            text (str): Text to evaluate.

        Returns:
            float: Average bits per character, or 0.0 for empty text.
        """
        if not text:
            return 0.0

        total_bits = 0.0

        for i, ch in enumerate(text):

            # Extract the available preceding context.
            context = text[max(0, i - self.order + 1):i]

            # Calculate the probability assigned to the character.
            probability = self.prob(context, ch)

            # Accumulate the negative log-probability.
            total_bits -= math.log2(probability)

        # Return the average bits per character.
        return total_bits / len(text)

