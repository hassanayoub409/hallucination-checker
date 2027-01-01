"""Keyword-overlap baseline: how many of the claim's content words appear in the source."""

import re

STOPWORDS = set("""a an the and or but if of to in on at by for with from as is are was were be been
being it its this that these those he she they them his her their we our you your i me my not no
so than then there here which who whom whose what when where why how all any each also has have had
do does did will would can could should may might must about into over after before during while
said says one""".split())


def content_words(text):
    words = re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", text.lower())
    return [w for w in words if w not in STOPWORDS]


def overlap_support(claim, source_words):
    """Share of the claim's content words found in the source (1.0 = all of them)."""
    words = content_words(claim)
    if not words:
        return 1.0
    return sum(w in source_words for w in words) / len(words)
