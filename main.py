# Vibration trend classification and onset estimation.
#
# Reads each case (<id>.in: one JSON line with "timestamps" and
# "values") from MAKEFUN_INPUT_DIR and writes <id>.out with
# {"label": ..., "onset_time": ...} to MAKEFUN_OUTPUT_DIR.
#
# Method: drop inactive floor readings (a tight low cluster separated
# from the rest in log space), drop isolated glitches, apply the
# brief's insufficient-data rules on the active readings, then read
# the baseline shape in log space: a persistent level shift is a step,
# a shift that keeps climbing is a sustained rise, an elevated segment
# that returns to baseline is a spike, and no significant departure is
# no change. Onset is reported as the midpoint between the last
# baseline reading and the first departed one.
import json
import math
import os
import sys

FLOOR_GAP = 0.55        # dex separating the inactive floor cluster
GLITCH_RATIO = 4.0      # isolated point this far from neighbours
SHIFT_MIN = 0.16        # log-space level shift worth calling a change
RISE_SLOPE = 0.0016     # log-space slope per day worth calling a rise


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def split_floor(t, v):
    """Return (active_t, active_v): readings above the inactive floor."""
    if not v:
        return t, v
    order = sorted(range(len(v)), key=lambda i: v[i])
    logs = [math.log10(v[i]) for i in order]
    # Find the largest log gap in the lower half of the sorted values.
    best_gap, best_k = 0.0, -1
    half = max(2, len(logs) // 2)
    for k in range(1, half + 1):
        gap = logs[k] - logs[k - 1]
        if gap > best_gap:
            best_gap, best_k = gap, k
    if best_k > 0 and best_gap >= FLOOR_GAP:
        keep = set(order[best_k:])
        at = [t[i] for i in range(len(t)) if i in keep]
        av = [v[i] for i in range(len(v)) if i in keep]
        return at, av
    return t, v


def deglitch(t, v):
    """Drop isolated single-point spikes/dips (kept timestamps aside)."""
    if len(v) < 5:
        return t, v
    keep = []
    for i in range(len(v)):
        lo = v[i - 1] if i > 0 else v[i]
        hi = v[i + 1] if i < len(v) - 1 else v[i]
        ref = math.sqrt(lo * hi)
        if ref > 0 and (v[i] / ref > GLITCH_RATIO or ref / v[i] > GLITCH_RATIO):
            continue
        keep.append(i)
    return [t[i] for i in keep], [v[i] for i in keep]


def lin_slope(ts, ys):
    n = len(ts)
    if n < 2:
        return 0.0
    mt = sum(ts) / n
    my = sum(ys) / n
    num = sum((ts[i] - mt) * (ys[i] - my) for i in range(n))
    den = sum((ts[i] - mt) ** 2 for i in range(n))
    return num / den if den > 0 else 0.0


def classify(t, v):
    # --- active readings and insufficient-data rules A and B --------
    at, av = split_floor(t, v)
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14:
        return "insufficient_data", None
    # --- cleaned series for shape ----------------------------------
    ct, cv = deglitch(at, av)
    if len(ct) < 15:
        ct, cv = at, av
    y = [math.log(x) for x in cv]
    n = len(ct)

    # A spike is checked first: the level-split below cannot see an
    # elevated segment that comes back down.
    spike = _spike_onset(ct, y)
    if spike is not None:
        pre_pts = ct[:spike]
        post_pts = ct[spike:]
        if (len(pre_pts) >= 6 and pre_pts[-1] - pre_pts[0] >= 10
                and len(post_pts) >= 7 and post_pts[-1] - post_pts[0] >= 14):
            return "spike_recovery", 0.5 * (ct[spike - 1] + ct[spike])
        return "insufficient_data", None

    # Candidate change point: the split minimising the within-segment
    # squared error of the log values (binary segmentation). Prefix
    # sums keep it linear. The early baseline level anchors onsets.
    s1 = [0.0]
    s2 = [0.0]
    for val in y:
        s1.append(s1[-1] + val)
        s2.append(s2[-1] + val * val)

    def sse(a, b):
        if b - a < 1:
            return 0.0
        tot = s1[b] - s1[a]
        return (s2[b] - s2[a]) - tot * tot / (b - a)

    best = None
    for k in range(4, n - 3):
        cost = sse(0, k) + sse(k, n)
        if best is None or cost < best[1]:
            best = (k, cost)
    k = best[0]
    shift = (s1[n] - s1[k]) / (n - k) - s1[k] / k
    pre_med = median(y[:max(6, n // 4)])
    post = y[k:]
    post_med = median(post)
    # Does the tail return to the pre baseline (spike)?
    tail_med = median(y[-max(3, n // 6):])
    returns = abs(tail_med - pre_med) < SHIFT_MIN * 0.9 and abs(post_med - pre_med) >= SHIFT_MIN

    onset_idx = None
    label = None
    if abs(shift) < SHIFT_MIN:
        # Maybe a pure rise with no single big level jump: check the
        # overall trend of the cleaned series.
        slope = lin_slope(ct, y)
        span_rise = slope * (ct[-1] - ct[0])
        if slope > RISE_SLOPE and span_rise > 0.35:
            label = "sustained_rise"
            onset_idx = (_crossing_onset(ct, y) or _rise_onset(ct, y)
                         or _depart_index(ct, y, k, pre_med))
        else:
            return "no_change", None
    elif shift < 0:
        # A downward level shift is not one of the change labels.
        return "no_change", None
    elif returns:
        label = "spike_recovery"
        onset_idx = _depart_index(ct, y, k, pre_med)
    else:
        # Step or sustained rise: if the post segment (or the whole
        # series) keeps climbing materially, it is a rise.
        post_slope = lin_slope(ct[k:], post)
        climb = post_slope * max(1.0, ct[-1] - ct[k])
        if post_slope > RISE_SLOPE and climb > 0.30:
            label = "sustained_rise"
            onset_idx = (_crossing_onset(ct, y) or _rise_onset(ct, y)
                         or _depart_index(ct, y, k, pre_med))
        else:
            label = "step_stable"
            onset_idx = _depart_index(ct, y, k, pre_med)

    if onset_idx is None or onset_idx <= 0:
        return "no_change", None
    onset_idx = min(onset_idx, n - 1)
    pre_pts = ct[:onset_idx]
    post_pts = ct[onset_idx:]
    # Rule C and the ambiguous zone, then confirmation requirements.
    elevated = len(post_pts)
    if label in ("step_stable", "sustained_rise", "spike_recovery"):
        if elevated <= 5:
            mid = 0.5 * (pre_pts[-1] + post_pts[0]) if pre_pts else post_pts[0]
            if ct[-1] - mid < 7:
                return "insufficient_data", None
        if len(pre_pts) < 6 or (pre_pts and pre_pts[-1] - pre_pts[0] < 10):
            return "insufficient_data", None
        if elevated < 7 or (post_pts and post_pts[-1] - post_pts[0] < 14):
            return "insufficient_data", None
    onset_time = 0.5 * (ct[onset_idx - 1] + ct[onset_idx])
    return label, onset_time


def _quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _spike_onset(ct, y):
    """Index of the first reading of an elevated segment that later
    returns to the pre-segment regime, or None."""
    n = len(y)
    if n < 12:
        return None
    roll = []
    for i in range(n):
        roll.append(median(y[max(0, i - 2):i + 3]))
    high = _quantile(y, 0.75)
    thresh = high + math.log(1.35)
    # Maximal runs of the rolling median above the high regime.
    runs = []
    i = 0
    while i < n:
        if roll[i] > thresh:
            j = i
            while j + 1 < n and roll[j + 1] > thresh:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    for a, b in runs:
        if b - a + 1 < 3:
            continue
        if median(y[a:b + 1]) < high + math.log(1.4):
            continue
        post = y[b + 1:]
        if len(post) < 5:
            continue  # never comes back down inside the series
        pre_q = _quantile(y[:a], 0.75) if a >= 4 else None
        post_q = _quantile(post, 0.75)
        if pre_q is not None and abs(post_q - pre_q) > 0.35:
            continue
        return a
    return None


def _depart_index(ct, y, k, pre_med):
    """Walk back from the split to the first departed reading, judging
    departure by a 3-reading rolling median so one noisy reading in
    the baseline cannot pull the onset too early."""
    thresh = pre_med + SHIFT_MIN * 0.6
    roll = [median(y[max(0, j - 1):j + 2]) for j in range(len(y))]
    i = k
    while i > 0 and roll[i - 1] > thresh:
        i -= 1
    return i


def _crossing_onset(ct, y):
    """First index where the rolling median crosses 35% of the log
    climb from the early baseline to the late level: a stable estimate
    of where a rise leaves its baseline."""
    n = len(y)
    base = median(y[:max(6, n // 4)])
    late = median(y[-max(6, n // 4):])
    if late - base < 0.2:
        return None
    thresh = base + max(0.12, 0.15 * (late - base))
    roll = [median(y[max(0, j - 1):j + 2]) for j in range(n)]
    for i in range(1, n):
        if roll[i] > thresh and ct[i] - ct[0] >= 10:
            return i
    return None


def _rise_onset(ct, y, slope=None):
    """The knee of a rise: the first window whose log-space slope per
    day is well above the early drift and stays there."""
    n = len(y)
    if n < 10:
        return None
    w = max(5, n // 10)
    head = max(w + 2, (2 * n) // 5)
    base_slope = lin_slope(ct[:head], y[:head])
    thresh = max(0.012, 2.2 * base_slope)
    base_level = median(y[:max(6, n // 4)])
    slopes = []
    for i in range(0, n - w + 1):
        slopes.append(lin_slope(ct[i:i + w], y[i:i + w]))
    roll = [median(y[max(0, j - 1):j + 2]) for j in range(n)]
    for i in range(len(slopes) - 1):
        start = i + w // 2
        if ct[start] - ct[0] < 10:
            continue  # a confirmed change needs a real baseline first
        if median(y[i:i + w]) < base_level + 0.08:
            continue  # still at the baseline level: noise, not a knee
        if slopes[i] <= thresh or slopes[i + 1] <= thresh:
            continue
        # The departure must persist: no fall back to the baseline
        # level over the next stretch of readings.
        horizon = min(n - 1, start + 15)
        if min(roll[start:horizon + 1]) < base_level + 0.08:
            continue
        return start
    return None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8") as f:
                case = json.loads(f.readline())
            pairs = sorted(
                (float(a), float(b))
                for a, b in zip(case["timestamps"], case["values"])
                if float(b) > 0
            )
            t = [p[0] for p in pairs]
            v = [p[1] for p in pairs]
            label, onset = classify(t, v)
        except Exception:
            # One malformed case must not sink the whole run.
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
