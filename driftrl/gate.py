"""Promotion gate: what may be deployed?

Start from "do nothing". A challenger replaces the current champion only if, over the uninterrupted held-out run,
the whole 95% interval of its advantage is above zero, against the champion AND against doing nothing, and every
training seed (for a probing rule: every draw of probed rows) is ahead, so one lucky seed cannot get through.
"""


def passes(cmp):
    return cmp["lo"] > 0 and cmp["ahead"] == cmp["seeds"]


def decide(row):
    """row: one budget of results/continuous_<data>.json["deployment"] -> (champion, list of decisions)"""
    champion, log = "never", []
    rule = row["versus_never"]["redone"]
    ok = passes(rule); log.append(dict(challenger="rule", against="never", passed=ok, **rule))
    if ok: champion = "rule"
    for n in ("rl", "res"):
        checks = [("never", row["versus_never"][n])] + ([("rule", row["versus"][n])] if champion == "rule" else [])
        ok = all(passes(x) for _, x in checks)
        log += [dict(challenger=n, against=a, passed=passes(x), **x) for a, x in checks]
        if ok:
            champion = n; break
    return champion, log
