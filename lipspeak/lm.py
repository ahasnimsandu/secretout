"""CTC prefix beam search with a word-level LM, plus conservative spelling.

Greedy CTC picks one path; beam search keeps the best few hypotheses and the
word LM steers them toward real English. This is the same recipe the VSR
checkpoint's published numbers used (beam + LM), just with a lightweight
unigram LM built from common-word frequencies so nothing needs downloading.
"""

from __future__ import annotations

import math

import numpy as np

# Rough frequency ranks of common English words (Zipf-ish). The exact numbers
# matter little; relative order does.
COMMON_WORDS = """
the be to of and a in that have i it for not on with he as you do at this but
his by from they we say her she or an will my one all would there their what so
up out if about who get which go me when make can like time no just him know
take people into year your good some could them see other than then now look
only come its over think also back after use two how our work first well way
even new want because any these give day most us is was are been has had were
said did having may should am being too where much thanks thank please hello hi
hey yeah yes okay ok great nice sure sorry right really very love need help
mean let talk tell ask trying tried try doing done went going goes gone
thing things something nothing everything anything someone anyone everyone
man men woman women boy girl kid kids child children mother father mom dad
sister brother family friend friends home house school college high academy
park hyde chicago year years old age name called live lived living work
worked working job enjoy enjoyed referee football basketball sport sports
team play played game games coach guidance senior junior freshman sophomore
eighteen sixteen seventeen fifteen fourteen twenty thirty hundred
first second third last next morning afternoon evening night today tomorrow
yesterday week month minute hours time times
guidance band program youth director mark sean bacon christian champagne
mars company universal host talent constant saw college skills
one two three four five six seven eight nine ten
mister missus miss doctor president obama
""".split()

_WORD_RANK = {w: i for i, w in enumerate(dict.fromkeys(COMMON_WORDS))}


def word_logprob(word: str) -> float:
    """Unigram log-probability of a word piece that starts a word."""
    w = word.lower().strip()
    if not w:
        return 0.0
    rank = _WORD_RANK.get(w)
    if rank is not None:
        return -math.log(rank + 10.0)
    # Unknown word: mildly penalized, more for longer odd strings.
    return -math.log(len(_WORD_RANK) + 50.0)


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


NEG_INF = -math.inf


def beam_search(log_probs: np.ndarray, vocab, beam: int = 16, lm_weight: float = 0.35,
                blank: int = 0):
    """CTC prefix beam search with shallow LM fusion.

    log_probs: [T, vocab] log-probabilities. Returns the best token-id list.
    """
    T = log_probs.shape[0]
    eos = len(vocab) - 1
    beams: dict[tuple, tuple[float, float]] = {(): (0.0, NEG_INF)}
    for t in range(T):
        lp = log_probs[t]
        # Only expand the most promising tokens per frame.
        top = np.argsort(lp)[-beam * 3:]
        top = [int(c) for c in top if c != blank and c != eos]
        new: dict[tuple, tuple[float, float]] = {}
        for prefix, (p_blank, p_nonblank) in beams.items():
            p_total = _logaddexp(p_blank, p_nonblank)
            nb, nn = new.get(prefix, (NEG_INF, NEG_INF))
            new[prefix] = (_logaddexp(nb, p_total + lp[blank]), nn)
            for c in top:
                lm = lm_weight * word_logprob(vocab[c][1:]) if vocab[c].startswith("▁") else 0.0
                if prefix and prefix[-1] == c:
                    npfx = prefix + (c,)
                    cb, cn = new.get(npfx, (NEG_INF, NEG_INF))
                    new[npfx] = (cb, _logaddexp(cn, p_blank + lp[c] + lm))
                    cb, cn = new.get(prefix, (NEG_INF, NEG_INF))
                    new[prefix] = (cb, _logaddexp(cn, p_nonblank + lp[c]))
                else:
                    npfx = prefix + (c,)
                    cb, cn = new.get(npfx, (NEG_INF, NEG_INF))
                    new[npfx] = (cb, _logaddexp(cn, p_total + lp[c] + lm))
        beams = dict(
            sorted(new.items(), key=lambda kv: _logaddexp(kv[1][0], kv[1][1]), reverse=True)[:beam]
        )
    best_prefix = max(beams, key=lambda p: _logaddexp(*beams[p]))
    return list(best_prefix)


def tokens_to_text(ids, vocab) -> str:
    return "".join(vocab[i] for i in ids).replace("▁", " ").strip()


def _edit_distance(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 2:
        return 99
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def correct_text(text: str) -> str:
    """Conservative single-edit correction of unknown words."""
    out = []
    for raw in text.split():
        word = raw.lower().strip(".,!?'\"")
        suffix = raw[len(word):] if raw.lower().startswith(word) else ""
        if not word or word in _WORD_RANK:
            out.append(raw)
            continue
        best, best_d = None, 99
        for cand in _WORD_RANK:
            if abs(len(cand) - len(word)) > 1:
                continue
            d = _edit_distance(word, cand)
            if d < best_d:
                best, best_d = cand, d
        # Only replace clear single-error cases for reasonably long words.
        if best and best_d == 1 and len(word) >= 4:
            out.append(best.upper() + suffix)
        else:
            out.append(raw)
    return " ".join(out)
