#!/usr/bin/env python3
"""Undervisited Radar — C4 candidate entry.

A fitted logistic model scores each eligible game and returns the top
candidates for the next Roblox breakout. The ranking core is an L2 logistic
regression (lambda 0.2, fitted on the 12 public practice snapshots) applied
to within-snapshot percentile transforms of 19 per-game curve features, plus
a newborn flag and an isolated-peak flag. The fitted weights below are data,
transcribed from the lab fit.

Around the model, the frame is the team's v23 design: a dead-week gate on
platform growth (g3 < 1.08 and g77 < 0.07 -> answer empty), one-day spikes
that fade are dropped, and the answer length follows the week kind
(quiet 6 / normal 6 / viral 10).

I/O: reads every *.in file from $MAKEFUN_INPUT_DIR (default /input) and
writes <id>.out with {"ranked": [...]} into $MAKEFUN_OUTPUT_DIR (default
/output). A corrupt input file yields {"ranked": []} for that file and the
program still exits 0. Python 3 stdlib only; deterministic; no network,
no clock, no randomness.
"""
import json
import math
import os
import statistics
import sys

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_VISITS = 100000

# Feature names, in the order the fitted weights below apply to them.
FEATURES = ("need", "need7", "growth7", "growth3", "accel", "last3", "last1",
            "rate3", "proj3", "xproj", "log_slope", "favshare", "session",
            "youth", "slope_rel", "cv7", "min_last3", "share3", "visits")
# Fitted logistic weights, aligned with FEATURES, then the two flag weights.
WEIGHTS = (0.7603893139500488, 0.2797167176745922, -0.20695162278317916,
           0.3410473700706272, 0.9339461975217961, 0.6420734493523607,
           3.5909202813764507, 0.6420734493523607, 0.14050860501689016,
           -0.9142532797209424, -0.105089735156366, 1.6842993802261432,
           1.2404071226812998, 0.5923246000720855, 1.5062743855569092,
           0.6705636742975137, 0.6975109592904136, 0.6420734493523607,
           -1.4425916870380522)
WEIGHT_IS_NEW = -1.053453668103275
WEIGHT_ISOLATED = -1.779441240181883
INTERCEPT = -10.209388917033813

ANSWER_LENGTHS = {"quiet": 6, "normal": 6, "viral": 10}
# The only fields the ranking reads. name/creator carry no signal (and the
# official ex1 example omits creator), so they are only type-checked when
# present; a game missing any field below is treated as corrupt input.
REQUIRED_FIELDS = ("id", "visits", "favorites", "avg_session_min",
                   "days_since_release", "daily_visits")


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_snapshot(snap):
    """Return the games list, or raise ValueError on a malformed snapshot."""
    if not isinstance(snap, dict):
        raise ValueError("snapshot is not an object")
    games = snap.get("games")
    if not isinstance(games, list):
        raise ValueError("games is missing or not a list")
    for game in games:
        if not isinstance(game, dict):
            raise ValueError("game is not an object")
        for key in REQUIRED_FIELDS:
            if key not in game:
                raise ValueError("game is missing field %r" % key)
        if not isinstance(game["id"], str):
            raise ValueError("id is not a string")
        for key in ("name", "creator"):
            if key in game and not isinstance(game[key], str):
                raise ValueError("name/creator is not a string")
        if not _is_number(game["visits"]) or not _is_number(game["favorites"]):
            raise ValueError("visits/favorites are not numeric")
        if not _is_number(game["avg_session_min"]):
            raise ValueError("avg_session_min is not numeric")
        dsr = game["days_since_release"]
        if dsr is not None and not _is_number(dsr):
            raise ValueError("days_since_release is not numeric")
        daily = game["daily_visits"]
        if not isinstance(daily, list):
            raise ValueError("daily_visits is not a list")
        for value in daily:
            if not _is_number(value):
                raise ValueError("daily_visits holds a non-numeric value")
    return games


def _slope(xs, ys):
    """Least-squares slope of ys against xs (xs are 0..n-1 here)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    return (sxy / sxx) if sxx > 0 else 0.0


def build_features(raw):
    """Per-game features from the snapshot fields only. Windows are relative
    (first/last 3 and first/last 7 values of the series), so a 7-value
    series such as the official ex1 example works the same way."""
    daily = [max(0, int(v)) for v in (raw.get("daily_visits") or [])]
    visits = max(0, int(raw.get("visits", 0)))
    favorites = max(0, int(raw.get("favorites", 0)))
    session = float(raw.get("avg_session_min", 0) or 0)
    dsr = raw.get("days_since_release")
    dsr = int(dsr) if dsr is not None else -1

    n = len(daily)
    first3 = sum(daily[0:3])
    last3 = sum(daily[-3:])
    first7 = sum(daily[0:7])
    last7 = sum(daily[-7:])
    prev3 = sum(daily[-6:-3]) if n >= 6 else sum(daily[0:3])
    last1 = daily[-1] if daily else 0

    growth7 = last7 / max(first7, 1)
    growth3 = last3 / max(first3, 1)
    accel = last3 / max(prev3, 1)
    gap = max(BREAKOUT_VISITS - visits, 1)
    rate3 = last3 / 3.0
    rate7 = last7 / 7.0
    need = (rate3 * 30.0) / gap
    need7 = (rate7 * 30.0) / gap
    proj3 = (visits + rate3 * 30.0) / 100000.0

    tail7 = daily[-7:]
    mean7 = sum(tail7) / max(len(tail7), 1)
    if mean7 > 0 and len(tail7) > 1:
        var7 = sum((v - mean7) ** 2 for v in tail7) / len(tail7)
        cv7 = math.sqrt(var7) / mean7
    else:
        cv7 = 0.0

    if n >= 2:
        xs = list(range(n))
        slope_rel = _slope(xs, daily) / max(sum(daily) / n, 1.0)
    else:
        slope_rel = 0.0
    if n >= 3:
        log_slope = _slope(list(range(n)),
                           [math.log(v + 0.5) for v in daily])
    else:
        log_slope = 0.0
    gfac = math.exp(max(-0.35, min(0.35, log_slope)))
    if gfac > 1.001:
        mult = (gfac ** 30 - 1.0) / (gfac - 1.0)
    else:
        mult = 30.0
    xproj = (visits + rate3 * mult) / 100000.0

    return {
        "id": str(raw.get("id", "")),
        "visits": visits,
        "favshare": favorites / max(visits, 1),
        "session": session,
        "youth": -max(1, dsr) if dsr >= 0 else -1,
        "first3": first3, "last3": last3, "first7": first7, "last7": last7,
        "growth7": growth7, "growth3": growth3, "accel": accel,
        "need": need, "need7": need7, "proj3": proj3,
        "rate3": rate3, "last1": last1,
        "cv7": cv7, "slope_rel": slope_rel, "log_slope": log_slope,
        "xproj": xproj,
        "min_last3": min(daily[-3:]) if daily else 0,
    }


def platform_growth(feats):
    """(g3, g77) platform aggregates over all games in the snapshot."""
    count = len(feats)
    if count == 0:
        return 0.0, 0.0
    mean_first3 = sum(f["first3"] for f in feats) / count
    mean_last3 = sum(f["last3"] for f in feats) / count
    if all(f["first3"] + f["last3"] == 0 for f in feats):
        g3 = 0.0
    else:
        g3 = mean_last3 / max(mean_first3, 1.0)
    sum_first7 = sum(f["first7"] for f in feats)
    sum_last7 = sum(f["last7"] for f in feats)
    g77 = 0.0 if sum_first7 == 0 else (sum_last7 - sum_first7) / sum_first7
    return g3, g77


def week_kind(g3, g77):
    if g3 < 1.08 and g77 < 0.07:
        return "dead"
    if g3 < 1.28:
        return "quiet"
    if g3 < 1.48:
        return "normal"
    return "viral"


def spike_flags(raw):
    """(faded, isolated): a one-day spike that fades within days, and an
    isolated peak standing far above its immediate neighbours."""
    daily = [max(0, int(v)) for v in (raw.get("daily_visits") or [])]
    faded = isolated = False
    if daily:
        peak = max(daily)
        if len(daily) >= 4:
            rest = list(daily)
            rest.remove(peak)
            if peak > 3 * max(statistics.median(rest), 1) and \
                    sum(daily[-3:]) < 0.5 * peak:
                faded = True
        idx = daily.index(peak)
        neighbours = []
        if idx > 0:
            neighbours.append(daily[idx - 1])
        if idx + 1 < len(daily):
            neighbours.append(daily[idx + 1])
        if neighbours and peak > 2.0 * max(statistics.median(neighbours), 1):
            isolated = True
    return faded, isolated


def _percentile_ranks(values):
    """Average-rank percentile in (0, 1]: rank / n, tied values share the
    mean rank (the same convention as scipy rankdata, divided by n)."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    out = [0.0] * n
    a = 0
    while a < n:
        b = a
        while b + 1 < n and values[order[b + 1]] == values[order[a]]:
            b += 1
        avg_rank = (a + b) / 2.0 + 1.0
        for k in range(a, b + 1):
            out[order[k]] = avg_rank / n
        a = b + 1
    return out


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def rank_snapshot(snap):
    games = check_snapshot(snap)
    feats = [build_features(g) for g in games]
    total_last3 = sum(f["last3"] for f in feats)
    for f in feats:
        f["share3"] = f["last3"] / total_last3 if total_last3 > 0 else 0.0
    g3, g77 = platform_growth(feats)
    kind = week_kind(g3, g77)
    if kind == "dead":
        return []
    pool = []
    for feat, game in zip(feats, games):
        faded, isolated = spike_flags(game)
        if feat["visits"] < ELIGIBLE_MAX_VISITS and not faded:
            entry = dict(feat)
            entry["isolated"] = isolated
            pool.append(entry)
    if not pool:
        return []
    percentiles = {}
    for name in FEATURES:
        percentiles[name] = _percentile_ranks([f[name] for f in pool])
    scored = []
    for i, feat in enumerate(pool):
        z = INTERCEPT
        for j, name in enumerate(FEATURES):
            z += WEIGHTS[j] * percentiles[name][i]
        if feat["first3"] == 0:
            z += WEIGHT_IS_NEW
        if feat["isolated"]:
            z += WEIGHT_ISOLATED
        scored.append((-_sigmoid(z), feat["id"]))
    scored.sort()
    return [gid for _negp, gid in scored[:ANSWER_LENGTHS[kind]]]


def process_file(in_path, out_path):
    picks = []
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            snap = json.load(f)
        picks = rank_snapshot(snap)
    except Exception:
        picks = []
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"ranked": picks}, f)
    except OSError:
        pass


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
