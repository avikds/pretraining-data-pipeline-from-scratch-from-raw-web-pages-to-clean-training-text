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

# Step 3 - identify_language
def identify_language(text, lms, max_chars=400):
    """
    Identify the language of a text using character n-gram language models.

    Each language model evaluates the first max_chars characters of the
    input text. The language with the lowest bits-per-character score wins.

    If multiple languages have the same score, the language name that
    comes first alphabetically is selected.

    Args:
        text (str): Text whose language needs to be identified.
        lms (dict): Dictionary mapping language names to trained CharLM
                    instances.
        max_chars (int): Maximum number of characters to evaluate.

    Returns:
        tuple: (language, margin), where:
            - language (str): Predicted language.
            - margin (float): Difference between the second-lowest and
                              lowest bits-per-character scores.
              Returns 0.0 when only one language model is available.
    """

    if not lms:
        raise ValueError("At least one language model is required.")

    # Consider only the first max_chars characters of the input text.
    prefix = text[:max_chars]

    # Calculate the bits-per-character score for every language model.
    scores = [
        (lm.bits_per_char(prefix), language)
        for language, lm in lms.items()
    ]

    # Sort by score in ascending order.
    # If scores are equal, alphabetical language order breaks the tie.
    scores.sort(key=lambda item: (item[0], item[1]))

    # The language with the lowest score is the predicted language.
    best_score, best_language = scores[0]

    # Calculate the margin between the best and second-best scores.
    # A single language model gives a margin of 0.0.
    if len(scores) > 1:
        second_best_score = scores[1][0]
        margin = second_best_score - best_score
    else:
        margin = 0.0

    return best_language, float(margin)

# Step 4 - mask_pii
EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)

IP_RE = re.compile(
    r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\.?\d)"
)

PHONE_RE = re.compile(
    r"(?<![\d+])(?:\+?1[-. ])?(?:\(\d{3}\) ?|\d{3}[-. ])\d{3}[-. ]\d{4}(?!\d)"
)


def mask_pii(text):
    """
    Replace personally identifiable information with placeholders.

    The masking operations are performed in the following order:
    1. E-mail addresses are replaced with [EMAIL].
    2. Valid IPv4 addresses are replaced with [IP].
    3. Phone numbers are replaced with [PHONE].

    IPv4 addresses are masked only when all four octets are
    between 0 and 255, inclusive.

    Args:
        text (str): Input text containing potentially sensitive information.

    Returns:
        tuple: A tuple containing:
            - masked_text (str): Text with personal information masked.
            - counts (dict): Number of replacements for each category,
              with keys "email", "ip", and "phone".
    """

    # 1. Mask e-mail addresses.
    text, email_count = EMAIL_RE.subn("[EMAIL]", text)

    # 2. Mask valid IPv4 addresses.
    # Invalid addresses are retained without modification.
    ip_count = 0

    def replace_ip(match):
        """Replace an IPv4 address only if all octets are valid."""
        nonlocal ip_count

        ip_address = match.group(0)
        octets = ip_address.split(".")

        # Every IPv4 octet must be within the range 0-255.
        if all(int(octet) <= 255 for octet in octets):
            ip_count += 1
            return "[IP]"

        # Preserve invalid IPv4 addresses.
        return ip_address

    text = IP_RE.sub(replace_ip, text)

    # 3. Mask phone numbers.
    text, phone_count = PHONE_RE.subn("[PHONE]", text)

    # Return masked text and replacement counts.
    counts = {
        "email": email_count,
        "ip": ip_count,
        "phone": phone_count
    }

    return text, counts

# Step 5 - quality_rules
def quality_rules(text, min_words=30, max_words=5000, min_mean_len=3.0,
                  max_mean_len=10.0, max_ellipsis=0.3, min_alpha=0.8):
    """
    Check the quality of text using four rule-based filters.

    Rules:
    1. word_count: Checks whether the number of words is within
       the specified minimum and maximum limits.
    2. mean_word_length: Checks whether the average word length
       is within the specified range.
    3. ellipsis_lines: Checks whether the proportion of non-empty
       lines ending with an ellipsis exceeds the allowed maximum.
    4. alphabetic_words: Checks whether the proportion of words
       containing at least one alphabetic character meets the
       specified minimum.

    Args:
        text (str): Input text to evaluate.
        min_words (int): Minimum permitted word count.
        max_words (int): Maximum permitted word count.
        min_mean_len (float): Minimum permitted mean word length.
        max_mean_len (float): Maximum permitted mean word length.
        max_ellipsis (float): Maximum permitted share of lines
                              ending with an ellipsis.
        min_alpha (float): Minimum permitted share of words
                           containing at least one alphabetic character.

    Returns:
        list: Names of the broken rules in the required order.
              An empty list indicates that the text passes all rules.
    """

    # Split the text into words.
    words = text.split()

    # Extract non-empty lines.
    lines = [
        line for line in text.split("\n")
        if line.strip()
    ]

    broken_rules = []

    # ---------------------------------------------------------
    # Rule 1: Word count
    # ---------------------------------------------------------
    word_count = len(words)

    if word_count < min_words or word_count > max_words:
        broken_rules.append("word_count")

    # ---------------------------------------------------------
    # Rule 2: Mean word length
    # ---------------------------------------------------------
    if words:
        mean_word_length = sum(len(word) for word in words) / len(words)
    else:
        mean_word_length = 0.0

    if mean_word_length < min_mean_len or mean_word_length > max_mean_len:
        broken_rules.append("mean_word_length")

    # ---------------------------------------------------------
    # Rule 3: Ellipsis lines
    # ---------------------------------------------------------
    if lines:
        ellipsis_count = sum(
            line.rstrip().endswith(("...", "…"))
            for line in lines
        )

        ellipsis_share = ellipsis_count / len(lines)
    else:
        ellipsis_share = 0.0

    if ellipsis_share > max_ellipsis:
        broken_rules.append("ellipsis_lines")

    # ---------------------------------------------------------
    # Rule 4: Alphabetic words
    # ---------------------------------------------------------
    if words:
        alphabetic_count = sum(
            any(character.isalpha() for character in word)
            for word in words
        )

        alphabetic_share = alphabetic_count / len(words)
    else:
        alphabetic_share = 0.0

    if alphabetic_share < min_alpha:
        broken_rules.append("alphabetic_words")

    return broken_rules

# Step 6 - hashed_features
import numpy as np


def hashed_features(text, dim=1024):
    """
    Convert text into a fixed-length vector of hashed word counts.

    Each word is converted to lowercase and assigned to a bucket
    using stable_hash(word) % dim.

    The resulting NumPy array contains the number of words assigned
    to each bucket.

    Args:
        text (str): Input text.
        dim (int): Number of feature buckets. Defaults to 1024.

    Returns:
        np.ndarray: A float array of shape (dim,), where each element
                    represents the count of words assigned to that bucket.
    """

    if dim <= 0:
        raise ValueError("dim must be a positive integer.")

    # Initialize a zero-filled feature vector.
    features = np.zeros(dim, dtype=float)

    # Split the lowercased text into individual words.
    words = text.lower().split()

    # Assign each word to its corresponding hash bucket.
    for word in words:
        bucket = stable_hash(word) % dim

        # Increment the count of the corresponding bucket.
        features[bucket] += 1.0

    return features

# Step 7 - QualityModel
class QualityModel:
    """
    Quality classifier based on two smoothed word distributions.

    One distribution is learned from good-quality pages and another
    from bad-quality pages. Each hashed word feature receives a weight
    representing the difference between its log probabilities under
    the two distributions.
    """

    def __init__(self, texts, labels, dim=1024, alpha=1.0):
        """
        Train the quality classifier using labelled page texts.

        Args:
            texts (list): List of page texts.
            labels (list): Corresponding labels. True/1 indicates a
                           good page; False/0 indicates a bad page.
            dim (int): Number of hashed feature buckets.
            alpha (float): Additive smoothing parameter.

        Attributes:
            dim (int): Number of feature buckets.
            w (np.ndarray): Log-probability difference for each bucket.
        """

        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length.")

        if dim <= 0:
            raise ValueError("dim must be a positive integer.")

        if alpha <= 0:
            raise ValueError("alpha must be greater than 0.")

        self.dim = dim

        # Initialize feature-count distributions for both classes.
        good_counts = np.zeros(dim, dtype=float)
        bad_counts = np.zeros(dim, dtype=float)

        # Track whether both classes are represented in the training data.
        has_good = False
        has_bad = False

        # Convert each training text into hashed word-count features.
        for text, label in zip(texts, labels):

            features = hashed_features(text, dim)

            if label:
                # Accumulate feature counts from good-quality pages.
                good_counts += features
                has_good = True
            else:
                # Accumulate feature counts from bad-quality pages.
                bad_counts += features
                has_bad = True

        if not has_good or not has_bad:
            raise ValueError(
                "Training data must contain both good and bad pages."
            )

        # Total word counts across the two classes.
        good_total = good_counts.sum()
        bad_total = bad_counts.sum()

        # Calculate smoothed probability distributions.
        # Add alpha to every bucket to avoid zero probabilities.
        p_good = (good_counts + alpha) / (
            good_total + alpha * dim
        )

        p_bad = (bad_counts + alpha) / (
            bad_total + alpha * dim
        )

        # Calculate the log2 probability difference for each bucket.
        # Positive weights indicate association with good pages.
        # Negative weights indicate association with bad pages.
        self.w = np.log2(p_good) - np.log2(p_bad)

    def score(self, text):
        """
        Calculate the average quality score of a text.

        The score is the mean feature weight across all words,
        using hashed word counts.

        Args:
            text (str): Page text to evaluate.

        Returns:
            float: Average quality score.
                   Positive values indicate good-quality text.
                   Negative values indicate bad-quality text.
                   Returns 0.0 for text containing no words.
        """

        # Convert the input text into hashed word-count features.
        x = hashed_features(text, self.dim)

        # Calculate the total number of words.
        total_words = x.sum()

        # Handle empty text.
        if total_words == 0:
            return 0.0

        # Calculate the weighted mean of the word features.
        return float(np.dot(x, self.w) / total_words)

# Step 8 - threshold_report
def threshold_report(scores, labels, threshold):
    """
    Evaluate a filtering threshold using precision, recall, and kept rate.

    A page is retained when its quality score is greater than or
    equal to the specified threshold.

    Args:
        scores (list or np.ndarray): Quality scores, one per page.
        labels (list or np.ndarray): True labels, where True/1
                                     represents a good page and
                                     False/0 represents a bad page.
        threshold (float): Minimum score required to retain a page.

    Returns:
        dict: Dictionary containing three Python float values:
            - precision: Fraction of retained pages that are good.
            - recall: Fraction of all good pages that are retained.
            - kept: Fraction of all pages that are retained.

        Returns 0.0 for a metric when its denominator is zero.
    """

    # Convert inputs into NumPy arrays.
    scores = np.asarray(scores)
    labels = np.asarray(labels, dtype=bool)

    # Ensure that each score has a corresponding label.
    if scores.ndim != 1 or labels.ndim != 1:
        raise ValueError("scores and labels must be one-dimensional.")

    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length.")

    # Determine which pages are retained by the threshold.
    kept_mask = scores >= threshold

    # Count the total number of pages.
    total_pages = len(scores)

    # Count the number of retained pages.
    kept_count = int(np.sum(kept_mask))

    # Count the total number of good pages.
    good_count = int(np.sum(labels))

    # Count the number of good pages that are retained.
    true_positives = int(np.sum(kept_mask & labels))

    # Calculate precision.
    # Return 0.0 when no pages are retained.
    precision = (
        true_positives / kept_count
        if kept_count > 0
        else 0.0
    )

    # Calculate recall.
    # Return 0.0 when there are no good pages.
    recall = (
        true_positives / good_count
        if good_count > 0
        else 0.0
    )

    # Calculate the fraction of all pages retained.
    # Return 0.0 when the input contains no pages.
    kept = (
        kept_count / total_pages
        if total_pages > 0
        else 0.0
    )

    # Return all metrics as Python floats.
    return {
        "precision": float(precision),
        "recall": float(recall),
        "kept": float(kept)
    }

# Step 9 - dedup_lines
def dedup_lines(docs, max_docs=10):
    """
    Remove lines that appear in more than max_docs documents.

    Each line is identified using stable_hash(line). A line is counted
    only once per document, even if it appears multiple times within
    that document.

    Lines exceeding the document-frequency threshold are removed
    from every document.

    Args:
        docs (list): List of document strings.
        max_docs (int): Maximum number of documents in which a line
                        may appear before being considered boilerplate.

    Returns:
        list: New list of documents with boilerplate lines removed.
              The original document order is preserved.
    """

    # Count how many distinct documents contain each line hash.
    line_counts = Counter()

    # Store the hashes belonging to each document.
    document_hashes = []

    for doc in docs:

        # Split the document into individual lines.
        lines = doc.split("\n")

        # Use a set so repeated occurrences within the same document
        # contribute only once to the document frequency.
        hashes = {stable_hash(line) for line in lines}

        document_hashes.append(hashes)

        # Update the document frequency for each distinct line hash.
        line_counts.update(hashes)

    # Identify hashes belonging to boilerplate lines.
    # A line is boilerplate only when it appears in MORE than max_docs
    # distinct documents.
    boilerplate_hashes = {
        line_hash
        for line_hash, count in line_counts.items()
        if count > max_docs
    }

    # Remove boilerplate lines from every document.
    cleaned_docs = []

    for doc in docs:

        remaining_lines = [
            line
            for line in doc.split("\n")
            if stable_hash(line) not in boilerplate_hashes
        ]

        # Reconstruct the document using the remaining lines.
        cleaned_docs.append("\n".join(remaining_lines))

    return cleaned_docs

# Step 10 - word_shingles
def word_shingles(text, k=5):
    """
    Generate a set of word shingles from the input text.

    A word shingle consists of k consecutive lowercased words,
    joined together using single spaces.

    If the text contains fewer than k words but at least one word,
    a single shingle containing all words is returned.

    If the text contains no words, an empty set is returned.

    Args:
        text (str): Input text.
        k (int): Number of consecutive words per shingle. Defaults to 5.

    Returns:
        set: A set of distinct word shingles.
    """

    if k < 1:
        raise ValueError("k must be at least 1.")

    # Convert the text to lowercase and split it into words.
    words = text.lower().split()

    # Return an empty set when the text contains no words.
    if not words:
        return set()

    # If fewer than k words are available, return one shingle
    # containing all available words.
    if len(words) < k:
        return {" ".join(words)}

    # Generate all consecutive sequences of k words.
    shingles = {
        " ".join(words[i:i + k])
        for i in range(len(words) - k + 1)
    }

    return shingles

# Step 11 - minhash_signature
MERSENNE = (1 << 31) - 1


def minhash_signature(shingles, num_hashes=60, seed=0):
    """
    Generate a MinHash signature for a set of word shingles.

    Each shingle is converted into an integer using stable_hash().
    Multiple hash functions are then applied, and the minimum
    hash value for each function becomes an entry in the signature.

    Args:
        shingles (set): Set of word shingles.
        num_hashes (int): Number of hash functions to use.
                          Defaults to 60.
        seed (int): Random seed for reproducibility.
                    Defaults to 0.

    Returns:
        np.ndarray: Integer NumPy array of shape (num_hashes,)
                    with dtype int64.

                    For an empty shingle set, every entry is
                    initialized to MERSENNE.
    """

    # Create a reproducible random number generator.
    rng = np.random.default_rng(seed)

    # Generate coefficients for the MinHash functions.
    # a values are drawn from [1, MERSENNE).
    a = rng.integers(1, MERSENNE, size=num_hashes)

    # b values are drawn from [0, MERSENNE).
    b = rng.integers(0, MERSENNE, size=num_hashes)

    # Initialize the signature with the maximum possible value.
    signature = np.full(
        num_hashes,
        MERSENNE,
        dtype=np.int64
    )

    # Sort the shingles to ensure deterministic traversal.
    # The minimum operation also makes the final result independent
    # of the original set iteration order.
    for shingle in sorted(shingles):

        # Convert the shingle into an integer hash value.
        x_s = stable_hash(shingle) % MERSENNE

        # Apply all MinHash functions:
        # h_i(s) = (a_i * x_s + b_i) mod MERSENNE.
        hash_values = (a * x_s + b) % MERSENNE

        # Keep the minimum hash value for every hash function.
        signature = np.minimum(signature, hash_values)

    return signature

# Step 12 - lsh_candidates
from collections import defaultdict


def lsh_candidates(signatures, bands=20):
    """
    Find candidate near-duplicate document pairs using
    Locality-Sensitive Hashing (LSH).

    Each MinHash signature is divided into the specified number
    of equal-sized bands. Two documents become candidate pairs
    when their signature segments match exactly in at least
    one band.

    Args:
        signatures (np.ndarray): Integer array of shape
                                 (n_docs, num_hashes).
        bands (int): Number of bands into which each signature
                     is divided. Defaults to 20.

    Returns:
        list: Sorted list of unique (i, j) document-index pairs,
              where i < j.

    Raises:
        ValueError: If signatures is not two-dimensional,
                    if bands is not positive, or if bands
                    does not divide num_hashes evenly.
    """

    # Convert the signatures into a NumPy array.
    signatures = np.asarray(signatures)

    # Ensure the signatures have the expected two-dimensional structure.
    if signatures.ndim != 2:
        raise ValueError("signatures must be a two-dimensional array.")

    # Get the number of documents and hashes per signature.
    n_docs, num_hashes = signatures.shape

    # Validate the number of bands.
    if bands <= 0 or num_hashes <= 0 or num_hashes % bands != 0:
        raise ValueError(
            "bands must be a positive integer that divides num_hashes."
        )

    # Calculate the number of signature entries in each band.
    rows = num_hashes // bands

    # A set ensures that candidate pairs found in multiple bands
    # are included only once.
    candidates = set()

    # Process each band independently.
    for band in range(bands):

        # Dictionary mapping each band signature to document indices.
        buckets = defaultdict(list)

        # Calculate the starting and ending positions of this band.
        start = band * rows
        end = start + rows

        # Place each document into its corresponding bucket.
        for i in range(n_docs):

            # Convert the signature segment into a hashable tuple.
            band_signature = tuple(signatures[i, start:end])

            # Store the document index in the matching bucket.
            buckets[band_signature].append(i)

        # Documents sharing a bucket become candidate pairs.
        for document_indices in buckets.values():

            # Generate unique pairs within the current bucket.
            for i in range(len(document_indices)):
                for j in range(i + 1, len(document_indices)):

                    doc_i = document_indices[i]
                    doc_j = document_indices[j]

                    # Store each pair in ascending index order.
                    candidates.add((doc_i, doc_j))

    # Return unique candidate pairs in sorted order.
    return sorted(candidates)

# Step 13 - cluster_duplicates
def cluster_duplicates(shingle_sets, candidates, threshold=0.6):
    """
    Confirm near-duplicate document pairs and group them into clusters.

    Candidate pairs are verified using their true Jaccard similarity.
    Confirmed duplicate pairs are joined using the Union-Find algorithm.

    Documents connected through multiple confirmed duplicate pairs
    belong to the same cluster, even if their direct similarity is
    below the specified threshold.

    The representative of each cluster is its smallest document index.

    Args:
        shingle_sets (list): List containing one set of word shingles
                             for each document.
        candidates (list): Candidate document-index pairs (i, j).
        threshold (float): Minimum Jaccard similarity required to
                           confirm a duplicate pair. Defaults to 0.6.

    Returns:
        list: Python integers containing the representative index
              of each document's cluster.
    """

    n = len(shingle_sets)

    # Initialize the Union-Find data structure.
    # Initially, every document belongs to its own cluster.
    parent = list(range(n))
    size = [1] * n

    # Track the smallest document index in each component.
    smallest = list(range(n))

    def find(x):
        """
        Find the root of a document's component.

        Path compression makes subsequent lookups more efficient.
        """
        if parent[x] != x:
            parent[x] = find(parent[x])

        return parent[x]

    def union(x, y):
        """
        Merge the components containing documents x and y.

        Union by size keeps the tree relatively shallow.
        """
        root_x = find(x)
        root_y = find(y)

        # Nothing to merge if both documents are already connected.
        if root_x == root_y:
            return

        # Attach the smaller component to the larger component.
        if size[root_x] < size[root_y]:
            root_x, root_y = root_y, root_x

        parent[root_y] = root_x
        size[root_x] += size[root_y]

        # Maintain the smallest document index in the merged component.
        smallest[root_x] = min(
            smallest[root_x],
            smallest[root_y]
        )

    # Examine only the candidate pairs supplied to the function.
    for i, j in candidates:

        # Retrieve the shingle sets for the two documents.
        set_i = shingle_sets[i]
        set_j = shingle_sets[j]

        # Calculate the intersection and union.
        intersection = set_i & set_j
        union_set = set_i | set_j

        # Two empty sets are never considered duplicate documents.
        if not union_set:
            continue

        # Calculate the true Jaccard similarity.
        similarity = len(intersection) / len(union_set)

        # Merge the documents only when their similarity
        # meets or exceeds the specified threshold.
        if similarity >= threshold:
            union(i, j)

    # Find the smallest index belonging to each document's cluster.
    representatives = [
        smallest[find(i)]
        for i in range(n)
    ]

    return representatives

# Step 14 - run_pipeline
def run_pipeline(pages, lms, model, threshold, target="en",
                 max_docs=10, jaccard=0.6):
    """
    Run the complete web-page pretraining data-cleaning pipeline.

    Processing stages:
    1. Extract plain text from every HTML page.
    2. Remove lines repeated across multiple documents.
    3. Reject empty documents.
    4. Reject documents failing rule-based quality checks.
    5. Reject documents written in a language other than target.
    6. Mask personally identifiable information.
    7. Reject documents below the learned quality threshold.
    8. Detect and remove near-duplicate documents.

    The first check failed determines a page's fate. Pages rejected
    at one stage do not participate in subsequent stages.

    Args:
        pages (list): List of HTML page source strings.
        lms (dict): Dictionary mapping language names to trained
                    CharLM models.
        model (QualityModel): Trained quality classifier.
        threshold (float): Minimum quality score required to retain
                           a page.
        target (str): Target language. Defaults to "en".
        max_docs (int): Repeated-line removal threshold.
                        Defaults to 10.
        jaccard (float): Minimum Jaccard similarity for confirming
                         near-duplicate documents. Defaults to 0.6.

    Returns:
        dict: Pipeline results containing:
            texts: Final cleaned texts of retained pages.
            kept: Original indices of retained pages.
            fate: Final fate of every input page.
            counts: Number of pages at each stage.
            lines_removed: Total number of removed lines.
            rule_failures: Number of pages breaking each quality rule.
            pii: Total number of masked PII instances.
            candidate_pairs: Number of LSH candidate pairs.
    """

    # ---------------------------------------------------------
    # Initialize pipeline statistics.
    # ---------------------------------------------------------

    n_pages = len(pages)

    # Each page will eventually receive exactly one fate.
    fate = [None] * n_pages

    # Track failures of individual rule-based quality checks.
    rule_failures = {
        "word_count": 0,
        "mean_word_length": 0,
        "ellipsis_lines": 0,
        "alphabetic_words": 0
    }

    # Track total personal information masked.
    pii_totals = {
        "email": 0,
        "ip": 0,
        "phone": 0
    }

    # ---------------------------------------------------------
    # Stage 1: HTML-to-text extraction.
    # ---------------------------------------------------------

    extracted_texts = [
        html_to_text(page)
        for page in pages
    ]

    # ---------------------------------------------------------
    # Stage 2: Remove repeated lines across the entire crawl.
    # ---------------------------------------------------------

    deduplicated_texts = dedup_lines(
        extracted_texts,
        max_docs=max_docs
    )

    # Count the number of lines in a document.
    # An empty document contributes zero lines.
    def count_lines(text):
        return len(text.split("\n")) if text else 0

    # Calculate the total number of lines before and after
    # repeated-line removal.
    lines_before = sum(
        count_lines(text) for text in extracted_texts
    )

    lines_after = sum(
        count_lines(text) for text in deduplicated_texts
    )

    lines_removed = lines_before - lines_after

    # ---------------------------------------------------------
    # Stages 3-7: Per-page filtering.
    # ---------------------------------------------------------

    # Store the original indices of pages that pass every check.
    eligible_indices = []

    # Store their corresponding masked texts.
    eligible_texts = []

    for i, text in enumerate(deduplicated_texts):

        # -----------------------------------------------------
        # Stage 3: Reject empty documents.
        # -----------------------------------------------------

        if text == "":
            fate[i] = "empty"
            continue

        # -----------------------------------------------------
        # Stage 4: Apply rule-based quality filters.
        # -----------------------------------------------------

        failures = quality_rules(text)

        # Count every broken rule, including multiple failures
        # from the same document.
        for rule in failures:
            rule_failures[rule] += 1

        if failures:
            fate[i] = "rules"
            continue

        # -----------------------------------------------------
        # Stage 5: Identify the language.
        # -----------------------------------------------------

        language, _ = identify_language(text, lms)

        if language != target:
            fate[i] = "language"
            continue

        # -----------------------------------------------------
        # Stage 6: Mask personally identifiable information.
        # -----------------------------------------------------

        masked_text, pii_counts = mask_pii(text)

        # Accumulate PII replacement counts.
        for key in pii_totals:
            pii_totals[key] += pii_counts[key]

        # From this stage onward, use the masked text.
        text = masked_text

        # -----------------------------------------------------
        # Stage 7: Apply the learned quality classifier.
        # -----------------------------------------------------

        quality_score = model.score(text)

        if quality_score < threshold:
            fate[i] = "classifier"
            continue

        # The page has passed all filtering checks.
        eligible_indices.append(i)
        eligible_texts.append(text)

    # ---------------------------------------------------------
    # Stage 8: Near-duplicate detection.
    # ---------------------------------------------------------

    candidate_pairs_count = 0

    if eligible_texts:

        # Generate word shingles for every eligible document.
        shingle_sets = [
            word_shingles(text)
            for text in eligible_texts
        ]

        # Generate a MinHash signature for every shingle set.
        # Default parameters: num_hashes=60, seed=0.
        signatures = np.stack([
            minhash_signature(shingles)
            for shingles in shingle_sets
        ])

        # Generate candidate document pairs using LSH.
        # Default parameter: bands=20.
        candidates = lsh_candidates(signatures)

        # Record the number of candidate pairs returned by LSH.
        candidate_pairs_count = len(candidates)

        # Confirm candidate pairs using true Jaccard similarity
        # and group the near-duplicates into clusters.
        representatives = cluster_duplicates(
            shingle_sets,
            candidates,
            threshold=jaccard
        )

        # Keep the first document in each cluster and reject
        # all other documents belonging to that cluster.
        for local_index, representative in enumerate(representatives):

            original_index = eligible_indices[local_index]

            if local_index == representative:
                fate[original_index] = "kept"
            else:
                fate[original_index] = "near_duplicate"

    # ---------------------------------------------------------
    # Final results and page accounting.
    # ---------------------------------------------------------

    # Original indices of all retained pages, in ascending order.
    kept = [
        i
        for i, page_fate in enumerate(fate)
        if page_fate == "kept"
    ]

    # Retrieve the masked texts of retained pages in original order.
    final_texts = [
        eligible_texts[eligible_indices.index(i)]
        for i in kept
    ]

    # Count pages assigned to each fate.
    counts = {
        "input": n_pages,
        "empty": fate.count("empty"),
        "rules": fate.count("rules"),
        "language": fate.count("language"),
        "classifier": fate.count("classifier"),
        "near_duplicate": fate.count("near_duplicate"),
        "kept": fate.count("kept")
    }

    # Return the complete pipeline report.
    return {
        "texts": final_texts,
        "kept": kept,
        "fate": fate,
        "counts": counts,
        "lines_removed": lines_removed,
        "rule_failures": rule_failures,
        "pii": pii_totals,
        "candidate_pairs": candidate_pairs_count
    }

