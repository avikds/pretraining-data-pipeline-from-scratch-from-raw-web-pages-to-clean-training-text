"""
Pretraining Data Pipeline from Scratch: From Raw Web Pages to Clean Training Text scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Pretraining Data Pipeline from Scratch: from raw web pages to clean training text.

Story: a small synthetic web is generated from a seed (300 pages: articles, republished
copies, Spanish-like and German-like pages, keyword stuffing, empty pages, price tables,
dumps of encoded data, link lists). The pipeline you wrote extracts the text, removes
the lines that repeat across the crawl, applies the quality rules, keeps one language,
masks personal data, applies the learned quality classifier and removes near-duplicate
pages. The script prints what each stage removed and which kind of page it was. Then it
trains the same character n-gram model on the text as it stands after each stage and
scores every model on the same clean held-out articles, in bits per character.
Takes a few seconds on a CPU.
"""
import re
import html
import html.entities
import math
import hashlib
from collections import Counter
import numpy as np

# ---------------------------------------------------------------------------------------------------------
# A small synthetic web, generated from a seed. Nothing is downloaded and no file is read.
# make_web(seed, n_pages)            crawled pages: dicts with "url", "html", "kind", "lang", "text"
# make_articles(seed, n)             clean English articles as plain text (used as held-out text)
# make_language_samples(seed, n)     a short labelled plain-text sample for each of "en", "es", "de"
# stable_hash(s)                     a 64-bit integer that depends only on the string s
# The Spanish and German text is built from word lists; its grammar is not meant to be correct.
# ---------------------------------------------------------------------------------------------------------
_WORDS = {
    "en": {
        "D": "the their this that each every one our".split(),
        "A": ("old new quiet bright small large careful heavy narrow wide early late modern ancient simple strange "
              "familiar distant local famous empty crowded gentle sudden steady warm cold dry fresh plain patient "
              "curious honest proud clever calm busy rare common useful").split(),
        "N": ("river mountain village teacher engineer garden window bridge letter machine forest harbor library "
              "kitchen doctor farmer student captain artist winter summer morning evening journey story picture "
              "question answer building station island valley weather family neighbor visitor council company "
              "museum theater school hospital road field lake coast tower").split(),
        "V": ("watched followed carried opened closed built found studied measured painted repaired visited crossed "
              "reached described explained protected collected counted cleaned moved lifted noticed remembered "
              "welcomed questioned surprised supported examined recorded prepared delivered ordered tested compared "
              "improved replaced checked planned finished").split(),
        "R": ("slowly quickly carefully quietly often rarely finally suddenly later yesterday usually eventually "
              "together again nearby gladly").split(),
        "P": "in on near behind under across after before with without".split(),
    },
    "es": {
        "D": "el la un una este esta cada nuestro".split(),
        "A": ("viejo nuevo tranquilo brillante peque&ntilde;o grande cuidadoso pesado estrecho ancho temprano moderno "
              "antiguo sencillo extra&ntilde;o lejano famoso vac&iacute;o r&aacute;pido fr&iacute;o").split(),
        "N": ("casa ciudad camino r&iacute;o monta&ntilde;a jard&iacute;n mercado ventana puente carta m&aacute;quina "
              "bosque puerto biblioteca cocina m&eacute;dico maestro estudiante capit&aacute;n invierno verano "
              "ma&ntilde;ana tarde viaje historia pregunta respuesta edificio estaci&oacute;n isla familia vecino "
              "escuela pueblo campo lago torre a&ntilde;o d&iacute;a noche").split(),
        "V": ("mir&oacute; sigui&oacute; llev&oacute; abri&oacute; cerr&oacute; construy&oacute; encontr&oacute; "
              "estudi&oacute; midi&oacute; pint&oacute; repar&oacute; visit&oacute; cruz&oacute; alcanz&oacute; "
              "describi&oacute; explic&oacute; protegi&oacute; recogi&oacute; cont&oacute; limpi&oacute;").split(),
        "R": "despu&eacute;s tambi&eacute;n siempre nunca ayer luego entonces adem&aacute;s".split(),
        "P": "en sobre bajo con sin hacia desde para".split(),
    },
    "de": {
        "D": "der die das ein eine dieser jede unser".split(),
        "A": ("alte neue ruhige helle kleine gro&szlig;e vorsichtige schwere schmale breite fr&uuml;he moderne "
              "einfache seltsame ferne ber&uuml;hmte leere schnelle kalte sch&ouml;ne").split(),
        "N": ("Haus Stadt Weg Fluss Berg Garten Markt Fenster Br&uuml;cke Brief Maschine Wald Hafen Bibliothek "
              "K&uuml;che Arzt Lehrer Sch&uuml;ler Kapit&auml;n Winter Sommer Morgen Abend Reise Geschichte Frage "
              "Antwort Geb&auml;ude Bahnhof Insel Familie Nachbar Schule Dorf Feld See Turm Jahr Tag Nacht").split(),
        "V": ("sah folgte trug &ouml;ffnete schloss baute fand untersuchte ma&szlig; malte reparierte besuchte "
              "&uuml;berquerte erreichte beschrieb erkl&auml;rte sch&uuml;tzte sammelte z&auml;hlte reinigte").split(),
        "R": "danach auch immer nie gestern sp&auml;ter dann au&szlig;erdem".split(),
        "P": "in auf neben hinter unter mit ohne nach seit f&uuml;r".split(),
    },
}
_TEMPLATES = {
    "en": ["D A N V the N P the A N", "R , the N V D N", "the N and the N V D A N P D N",
           "when the N V the N , the A N V it R", "D N V D N because the N was A", "it was A that the N V the N",
           "after the N , D A N V the A N R", "D N P the N V D N and V the N", "the N's N V D A N",
           'D N called the N "A" and V it', "the N & N company V D N P the N"],
    "es": ["D N V D N A", "R , D N V D N P D N", "D N A V D N y D N", "cuando D N V D N , D N A V D N R",
           "D N V D N porque D N era A", "D N P D N V D N A"],
    "de": ["D A N V D N", "R V D N D A N P D N", "D N und D N V D A N", "als D N D N V , V D A N D N R",
           "D N V D N , weil D N A war", "D N P D N V D A N"],
}
_TOPIC_NOUNS = {
    "science": "telescope sample experiment laboratory particle signal sensor theory measurement crystal orbit result".split(),
    "cooking": "recipe oven flour butter sauce onion pepper dough kettle spoon bakery dinner".split(),
    "travel": "ticket passport airport suitcase hotel railway ferry tourist map border cabin platform".split(),
    "market": "price budget investor bank contract payment profit tax loan savings shop customer".split(),
    "sport": "match player coach stadium goal race team trophy referee season training medal".split(),
    "nature": "bird tree flower storm meadow stream fox owl harvest soil seed orchard".split(),
}
_SPAM = ("cheap discount pills casino bonus free win offer buy now best price deal click here loan credit online "
         "limited guaranteed").split()
_SITES = [  # name, language, topic, navigation labels
    ("Northfield Daily", "en", "nature", ["Home", "News", "Weather", "About", "Contact"]),
    ("The Harbor Post", "en", "travel", ["Front page", "Travel", "Photos", "Subscribe"]),
    ("Science Lantern", "en", "science", ["Home", "Research", "Podcast", "Team", "Contact"]),
    ("Kitchen Almanac", "en", "cooking", ["Start", "Recipes", "Seasons", "Shop", "About us"]),
    ("Open Field Journal", "en", "sport", ["Home", "Scores", "Clubs", "Archive"]),
    ("Market Ledger", "en", "market", ["Home", "Markets", "Opinion", "Newsletter", "Sign in"]),
    ("El Faro Diario", "es", None, ["Inicio", "Noticias", "Cultura", "Contacto"]),
    ("Der Stadtbote", "de", None, ["Startseite", "Nachrichten", "Kultur", "Kontakt"]),
]
_CHROME = {  # cookie banner, share line, rights line, terms line
    "en": ("We use cookies to improve your experience on this site.", "Share this story with a friend",
           "All rights reserved.", "Terms of use | Privacy policy"),
    "es": ("Usamos cookies para mejorar su experiencia en este sitio.", "Comparte esta historia",
           "Todos los derechos reservados.", "Condiciones de uso | Privacidad"),
    "de": ("Wir verwenden Cookies, um diese Seite zu verbessern.", "Diese Geschichte teilen",
           "Alle Rechte vorbehalten.", "Nutzungsbedingungen | Datenschutz"),
}
_FIRST = "anna ben carla david elena frank grace henry irene jonas".split()
_LAST = "abbott berger castro dalton evans fischer garcia holm ivanov jensen".split()
_STUBS = ["Page not found.", "Access denied. Please sign in to continue.", "This page has moved.", "Coming soon."]


def stable_hash(s):
    """A 64-bit integer that depends only on the string s: the first 8 bytes of its MD5 digest."""
    return int.from_bytes(hashlib.md5(s.encode("utf-8")).digest()[:8], "big")


def _picker(rng):
    return lambda seq: seq[int(rng.integers(len(seq)))]


def _sentence(lang, pick, topic=None):
    """One sentence as plain text: a template whose slots D, A, N, V, R, P are filled from the word lists."""
    def fill(m):
        pool = _WORDS[lang][m.group()]
        if m.group() == "N" and topic and pick([0, 1]):
            pool = _TOPIC_NOUNS[topic]
        return pick(pool)
    s = html.unescape(re.sub(r"\b[DANVRP]\b", fill, pick(_TEMPLATES[lang]))).replace(" ,", ",")
    return s[0].upper() + s[1:] + "."


def _article_lines(lang, topic, rng, pick):
    """A headline followed by 3 to 6 paragraphs of 2 to 4 sentences, as plain-text lines."""
    lines = [_sentence(lang, pick, topic)[:-1]]
    for _ in range(int(rng.integers(3, 7))):
        lines.append(" ".join(_sentence(lang, pick, topic) for _ in range(int(rng.integers(2, 5)))))
    return lines


def _encode(text):
    """Plain text to HTML source: special and non-ASCII characters become entities."""
    out = []
    for c in text:
        if c == "'":
            out.append("&#39;")
        elif c in '&<>"' or not c.isascii():
            out.append("&%s;" % html.entities.codepoint2name[ord(c)])
        else:
            out.append(c)
    return "".join(out)


def _markup(text, rng):
    """One line of text as HTML source, with a few inline tags and irregular whitespace between the words."""
    words = text.split(" ")
    noise = rng.integers(0, 40, size=(len(words), 2))
    out = []
    for w, (a, b) in zip(words, noise.tolist()):
        w = _encode(w)
        if a == 0:
            w = "<b>" + w + "</b>"
        elif a == 1:
            w = "<i>" + w + "</i>"
        elif a == 2:
            w = '<a href="/tag/%d">%s</a>' % (b, w)
        out.append(w)
        out.append("\n      " if b == 0 else "  " if b == 1 else "&nbsp;" if b == 2 else " ")
    return "".join(out[:-1])


def _contact_blocks(rng, pick):
    """Extra blocks that carry personal data: an e-mail address, a phone number, an IP address."""
    blocks = []
    if int(rng.integers(10)) < 3:
        mail = "%s.%s%d@%s" % (pick(_FIRST), pick(_LAST), int(rng.integers(10, 99)),
                               pick(["mail.example", "post.example.org", "inbox.example.net"]))
        a, x = int(rng.integers(200, 990)), int(rng.integers(100, 200))
        phone = pick(["(%d) 555-0%d", "%d-555-0%d", "%d.555.0%d", "+1 %d 555 0%d"]) % (a, x)
        blocks.append('<p class="contact">Questions? Write to %s or call %s.</p>' % (mail, phone))
    if int(rng.integers(10)) < 2:
        ip = "%s.%d" % (pick(["192.0.2", "198.51.100", "203.0.113"]), int(rng.integers(1, 255)))
        blocks.append('<div class="comment">Comment by %s from %s</div>' % (pick(_FIRST), ip))
    return blocks


def _page(kind, site, tagged_lines, rng, pick, contact=False):
    """Wrap body lines [(tag, plain text), ...] in the chrome of a site and return the page as a dict."""
    name, lang, _, nav = site
    cookie, share, rights, terms = _CHROME[lang]
    n = int(rng.integers(1000, 9999))
    parts = [
        "<!DOCTYPE html>", '<html lang="%s">' % lang, "<head>", "<title>%s</title>" % _encode(name),
        "<style>", "body { margin: 0; font: 16px/1.5 serif; }",
        ".nav a { color: #%03x; padding: 4px 8px; }" % int(rng.integers(4096)), ".footer p { font-size: 12px; }",
        "</style>",
        "<script>var pageId = %d; function track(e) { if (e.length < 3) { return; } window.hits.push([pageId, e]); }"
        "</script>" % n,
        "</head>", "<body>",
        "<!-- cache %s, rendered in %d ms -->" % (pick(["HIT", "MISS"]), int(rng.integers(5, 400))),
        '<div class="nav">' + " | ".join('<a href="/%s">%s</a>' % (x.lower().replace(" ", "-"), _encode(x))
                                         for x in nav) + "</div>",
        '<div id="cookies">%s <a href="#ok">OK</a></div>' % _encode(cookie),
    ]
    for tag, text in tagged_lines:
        parts.append("<%s>%s</%s>" % (tag, _markup(text, rng), tag))
    if contact:
        parts += _contact_blocks(rng, pick)
    if int(rng.integers(10)) < 7:
        parts.append('<div class="share">%s</div>' % _encode(share))
    parts += [
        '<script>document.write("<p>ad slot %d</p>");</script>' % n,
        '<div class="footer"><p>&copy; 2026 %s. %s</p><p>%s</p></div>' % (_encode(name), _encode(rights), _encode(terms)),
        "</body>", "</html>",
    ]
    return {"html": "\n".join(parts), "kind": kind, "lang": lang, "text": "\n".join(t for _, t in tagged_lines)}


def _body(lines):
    return [("h1", lines[0])] + [("p", t) for t in lines[1:]]


def make_articles(seed, n):
    """n clean English articles as plain text: a headline line, then one line per paragraph."""
    rng = np.random.default_rng(seed)
    pick = _picker(rng)
    return ["\n".join(_article_lines("en", pick(sorted(_TOPIC_NOUNS)), rng, pick)) for _ in range(n)]


def make_language_samples(seed, n=40):
    """A labelled plain-text sample of n sentences for each language: {"en": ..., "es": ..., "de": ...}."""
    rng = np.random.default_rng(seed)
    pick = _picker(rng)
    topics = sorted(_TOPIC_NOUNS)
    return {lang: " ".join(_sentence(lang, pick, pick(topics) if lang == "en" else None) for _ in range(n))
            for lang in ("en", "es", "de")}


def make_web(seed, n_pages=300):
    """A crawl of n_pages pages. Every page is a dict with the keys
        "url"   the address of the page
        "html"  the page source
        "kind"  what the generator made: "article", "copy" (an article republished with small edits), "foreign"
                (Spanish or German), "spam", "stub", "symbols", "blob" or "teaser"
        "lang"  "en", "es" or "de"
        "text"  the body lines the generator wrote, as plain text (the page source adds markup and site chrome)
    Only "html" is something a real crawler would have; the other keys are there for checking your work."""
    rng = np.random.default_rng(seed)
    pick = _picker(rng)
    en_sites = [s for s in _SITES if s[1] == "en"]
    foreign_sites = [s for s in _SITES if s[1] != "en"]
    n = {"foreign": n_pages * 16 // 100, "spam": n_pages * 10 // 100, "stub": n_pages * 4 // 100,
         "symbols": n_pages * 4 // 100, "blob": n_pages * 3 // 100, "teaser": n_pages * 5 // 100,
         "copy": n_pages * 14 // 100}
    n["article"] = n_pages - sum(n.values())
    pages, originals = [], []
    for _ in range(n["article"]):
        site = pick(en_sites)
        lines = _article_lines("en", site[2], rng, pick)
        if originals and int(rng.integers(12)) == 0:      # two different stories that quote the same paragraph
            lines.insert(2, pick(pick(originals)[1:]))
        originals.append(lines)
        pages.append(_page("article", site, _body(lines), rng, pick, contact=True))
    n_sources = max(1, min(len(originals), n["copy"] // 3))
    for j in range(n["copy"]):                            # each source article is republished about three times
        lines = list(originals[j % n_sources])
        for _ in range(int(rng.integers(0, 4))):          # a few words changed by an editor
            k = int(rng.integers(1, len(lines)))
            words = lines[k].split(" ")
            words[int(rng.integers(len(words)))] = pick(_WORDS["en"]["N"])
            lines[k] = " ".join(words)
        if int(rng.integers(3)) == 0:
            lines[-1] += " " + _sentence("en", pick)
        pages.append(_page("copy", pick(en_sites), _body(lines), rng, pick, contact=True))
    for j in range(n["foreign"]):
        site = foreign_sites[j % len(foreign_sites)]
        pages.append(_page("foreign", site, _body(_article_lines(site[1], None, rng, pick)), rng, pick, contact=True))
    for j in range(n["spam"]):                            # keyword stuffing
        keys = [pick(_SPAM) for _ in range(6)]
        if j % 3 == 0:                                    # blunt: almost nothing but the keywords
            lines = [" ".join(pick(keys) for _ in range(5)).capitalize()]
            for _ in range(int(rng.integers(3, 7))):
                lines.append(" ".join(pick(keys) if int(rng.integers(4)) else pick(_SPAM)
                                      for _ in range(int(rng.integers(12, 30)))))
        else:                                             # disguised: part of an ordinary story with keyword runs
            lines = _article_lines("en", pick(sorted(_TOPIC_NOUNS)), rng, pick)
            if j % 3 == 1:                                # heavy: the start of the story, then mostly keywords
                lines, runs, low, high = lines[:int(rng.integers(2, 4))], int(rng.integers(3, 6)), 10, 25
            else:                                         # light: the whole story with one or two short runs
                runs, low, high = int(rng.integers(1, 3)), 6, 13
            for _ in range(runs):
                lines.insert(int(rng.integers(1, len(lines) + 1)),
                             " ".join(pick(keys) for _ in range(int(rng.integers(low, high)))))
        pages.append(_page("spam", pick(en_sites), _body(lines), rng, pick))
    for j in range(n["stub"]):                            # almost no content, or none at all
        text = pick(_STUBS)
        if int(rng.integers(2)):
            text = "Error %d: %s" % (int(rng.integers(400, 600)), text)
        pages.append(_page("stub", pick(en_sites), [("h1", text)] if j % 3 else [], rng, pick))
    for _ in range(n["symbols"]):                         # price tables and rulers: hardly any words
        lines = []
        for _ in range(int(rng.integers(6, 12))):
            cells = ["%s %d.%02d" % (pick(["$", "#", "*", "="]), int(rng.integers(1, 90)), int(rng.integers(100)))
                     for _ in range(int(rng.integers(3, 6)))]
            lines.append(" | ".join(cells) + pick(["", " ---", " *** total", " ### item"]))
        pages.append(_page("symbols", pick(en_sites), [("div", t) for t in lines], rng, pick))
    for _ in range(n["blob"]):                            # dumps of encoded data: very long "words"
        lines = [" ".join("".join("0123456789abcdef"[d] for d in rng.integers(0, 16, int(rng.integers(16, 40))).tolist())
                          for _ in range(int(rng.integers(4, 7)))) for _ in range(int(rng.integers(8, 13)))]
        pages.append(_page("blob", pick(en_sites), [("p", t) for t in lines], rng, pick))
    for _ in range(n["teaser"]):                          # link lists: every line is cut off with an ellipsis
        site = pick(en_sites)
        lines = []
        for _ in range(int(rng.integers(8, 15))):         # headlines in title case, cut off in the middle of a word
            head = _sentence("en", pick, site[2]).title()
            lines.append(head[:int(rng.integers(25, len(head) - 2))] + pick(["...", "...", chr(8230)]))
        pages.append(_page("teaser", site, [("li", t) for t in lines], rng, pick))
    order = rng.permutation(len(pages)).tolist()
    out = []
    for position, i in enumerate(order):
        page = pages[i]
        host = re.sub(r"[^a-z]", "", html.unescape(re.search(r"<title>(.*?)</title>", page["html"]).group(1)).lower())
        out.append({"url": "https://%s.example/page/%d" % (host, position), **page})
    return out


GOOD = ("article", "copy")
FATES = ("empty", "rules", "language", "classifier", "near_duplicate", "kept")


def main():
    seed = 0

    # ---- 1. The crawl ----
    web = make_web(seed, 300)
    pages = [p["html"] for p in web]
    kinds = Counter(p["kind"] for p in web)
    print(f"[1] the crawl: {len(pages)} pages, {sum(len(p) for p in pages)} characters of page source")
    print("    made by the generator: " + ", ".join(f"{n} {kind}" for kind, n in sorted(kinds.items())))
    first = html_to_text(pages[0]).split("\n")
    print(f"    page 0 is {len(pages[0])} characters of source; its extracted text has {len(first)} lines, starting with")
    for line in first[:5]:
        print("      | " + line[:90] + ("..." if len(line) > 90 else ""))

    # ---- 2. Language models for language identification ----
    samples = make_language_samples(seed + 1, 40)
    lms = {name: CharLM(text, order=3) for name, text in samples.items()}
    print(f"\n[2] language identification: one CharLM of order 3 per language, each trained on 40 sentences")
    fresh = make_language_samples(seed + 4, 10)
    for name in sorted(fresh):
        row = "  ".join(f"{other} {lms[other].bits_per_char(fresh[name]):5.2f}" for other in sorted(lms))
        print(f"    bits per character of 10 new {name} sentences under each model:  {row}")

    # ---- 3. The quality classifier, from a second crawl that was labelled by hand ----
    labelled = make_web(seed + 2, 300)
    texts = dedup_lines([html_to_text(p["html"]) for p in labelled])
    sample = [(mask_pii(t)[0], p["kind"] in GOOD) for t, p in zip(texts, labelled) if p["kind"] in GOOD + ("spam",)]
    half = len(sample) // 2
    model = QualityModel([t for t, _ in sample[:half]], [y for _, y in sample[:half]])
    dev_scores = [model.score(t) for t, _ in sample[half:]]
    dev_labels = [y for _, y in sample[half:]]

    # candidate thresholds lie halfway between neighbouring scores; take the lowest one that reaches the target
    target_precision = 0.95
    distinct = sorted(set(dev_scores))
    candidates = [(a + b) / 2 for a, b in zip(distinct, distinct[1:])]
    threshold = min((t for t in candidates if threshold_report(dev_scores, dev_labels, t)["precision"] >= target_precision),
                    default=candidates[-1])
    print(f"\n[3] quality classifier: trained on {half} labelled pages, threshold chosen on {len(sample) - half} other labelled pages")
    print("    threshold   precision   recall   kept")
    for t in [threshold + 0.2 * k for k in range(-2, 5)]:
        r = threshold_report(dev_scores, dev_labels, t)
        mark = f"   <- lowest threshold with precision >= {target_precision}" if t == threshold else ""
        print(f"    {t:9.3f}   {r['precision']:9.3f}   {r['recall']:6.3f}   {r['kept']:.3f}{mark}")

    # ---- 4. The pipeline ----
    result = run_pipeline(pages, lms, model, threshold)
    counts, fate = result["counts"], result["fate"]
    print("\n[4] the pipeline, stage by stage")
    print(f"    extraction and repeated lines: {result['lines_removed']} lines removed from {counts['input']} pages")
    left = counts["input"]
    print(f"    {'stage':<28}{'removed':>8}{'left':>7}")
    for name, label in (("empty", "nothing left on the page"), ("rules", "quality rules"), ("language", "language is not en"),
                        ("classifier", "quality classifier"), ("near_duplicate", "near-duplicates")):
        left -= counts[name]
        print(f"    {label:<28}{counts[name]:>8}{left:>7}")
    print("    pages that broke each rule: " + ", ".join(f"{k} {v}" for k, v in result["rule_failures"].items()))
    print("    personal data masked: " + ", ".join(f"{v} {k}" for k, v in result["pii"].items()))
    n = counts["near_duplicate"] + counts["kept"]
    print(f"    near-duplicates: LSH proposed {result['candidate_pairs']} of the {n * (n - 1) // 2} possible pairs of {n} pages")

    print("\n    what happened to each kind of page (rows: what the generator made; columns: the stage that removed it)")
    print("    " + " " * 10 + "".join(f"{name:>16}" for name in FATES))
    for kind in sorted(kinds):
        row = [sum(1 for p, f in zip(web, fate) if p["kind"] == kind and f == name) for name in FATES]
        print(f"    {kind:<10}" + "".join(f"{v:>16}" for v in row))
    reached = [i for i, f in enumerate(fate) if f in ("classifier", "near_duplicate", "kept")]
    r = threshold_report([float(fate[i] != "classifier") for i in reached], [web[i]["kind"] in GOOD for i in reached], 0.5)
    print(f"    the classifier on this crawl, checked against the generator: precision {r['precision']:.3f}, "
          f"recall {r['recall']:.3f}, kept {r['kept']:.3f} of the {len(reached)} pages that reached it")

    # ---- 5. The payoff: the same language model trained on the text after each stage ----
    heldout = "\n".join(make_articles(seed + 3, 40))
    extracted = [html_to_text(page) for page in pages]
    masked = [mask_pii(t)[0] for t in dedup_lines(extracted)]

    def after(*removed):
        return [t for t, f in zip(masked, fate) if f not in removed]

    corpora = [
        ("raw page source", pages),
        ("extracted text", extracted),
        ("+ repeated lines removed", after("empty")),
        ("+ quality rules", after("empty", "rules")),
        ("+ one language", after("empty", "rules", "language")),
        ("+ quality classifier", after("empty", "rules", "language", "classifier")),
        ("+ near-duplicates removed", result["texts"]),
        ("the generator's clean articles", [p["text"] for p in web if p["kind"] == "article"]),
    ]
    print(f"\n[5] CharLM of order 5 trained on each corpus, scored on {len(heldout)} characters of held-out clean articles")
    print(f"    {'training text':<34}{'pages':>6}{'characters':>12}{'bits per character':>20}")
    scores = []
    for name, corpus in corpora:
        text = "\n".join(corpus)
        scores.append(CharLM(text).bits_per_char(heldout))
        print(f"    {name:<34}{len(corpus):>6}{len(text):>12}{scores[-1]:>20.4f}")
    raw, cleaned, reference = scores[0], scores[6], scores[7]
    print(f"    raw page source {raw:.4f} -> cleaned text {cleaned:.4f} bits per character: "
          f"{raw - cleaned:.4f} lower, with {len(chr(10).join(result['texts'])) / len(chr(10).join(pages)):.0%} of the characters")
    steps = [(scores[k] - scores[k + 1], corpora[k + 1][0]) for k in range(6)]
    gain, name = max(steps)
    print(f"    largest single gain: {gain:.4f} at '{name.lstrip('+ ')}'; smallest: {min(steps)[0]:.4f} at '{min(steps)[1].lstrip('+ ')}'")
    print(f"    cleaned text minus the generator's own clean articles: {cleaned - reference:+.4f} bits per character")


if __name__ == "__main__":
    main()

