import unicodedata

from pypinyin import Style, pinyin

_MARKS = {"̄": 1, "́": 2, "̌": 3, "̀": 4}


def base_and_tone(syl):
    """'nǐ' -> ('ni', 3); neutral tone (no mark) -> 5. 'ü' is kept as is."""
    tone, base = 5, []
    for ch in unicodedata.normalize("NFD", syl):
        if ch in _MARKS:
            tone = _MARKS[ch]
        else:
            base.append(ch)
    return unicodedata.normalize("NFC", "".join(base)), tone


def align(ref, hyp):
    """Levenshtein alignment of two sequences.

    Returns a list of (op, ref_item, hyp_item); op is one of
    'correct', 'sub', 'del' (reference item missing from hyp) or 'ins' (extra item in hyp).
    """
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)

    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("correct" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


def score(ref, hyp):
    """CER and error breakdown for two lists of syllables (e.g. ['nǐ', 'hǎo'])."""
    ops = align(ref, hyp)
    c = {k: sum(o[0] == k for o in ops) for k in ("correct", "sub", "del", "ins")}
    tone_only = sum(o[0] == "sub" and base_and_tone(o[1])[0] == base_and_tone(o[2])[0] for o in ops)
    n = len(ref)
    return {
        "ops": ops,
        "n_ref": n,
        "correct": c["correct"],
        "substituted": c["sub"],
        "tone_only": tone_only,   # substitutions where only the tone differs
        "missing": c["del"],
        "extra": c["ins"],
        "cer": 100.0 * (c["sub"] + c["del"] + c["ins"]) / n if n else 0.0,
    }


def cer(ref, pred):
    """Character error rate in percent between two strings."""
    return score(list(ref.strip()), list(pred.strip()))["cer"]


def reference_syllables(text):
    """Toned pinyin syllables (same style as the training targets) for the Chinese characters in text."""
    chars = [c for c in text if "一" <= c <= "鿿"]
    return chars, [p[0] for p in pinyin("".join(chars), style=Style.TONE)]
