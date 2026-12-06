import heapq
import json
import math
import os
from pathlib import Path


def median_sorted(arr: list[float]) -> float:
    n = len(arr)
    mid = n // 2
    if n & 1:
        return arr[mid]
    return 0.5 * (arr[mid - 1] + arr[mid])


def median(vals: list[float]) -> float:
    return median_sorted(sorted(vals))


def mad(vals: list[float], center: float | None = None) -> float:
    if center is None:
        center = median(vals)
    return median_sorted(sorted(abs(x - center) for x in vals))


def running_medians(vals: list[float]) -> list[float]:
    """Return out[i] = median(vals[:i+1]) in O(n log n)."""
    lo: list[float] = []  # max-heap (negated)
    hi: list[float] = []  # min-heap
    out: list[float] = []
    for x in vals:
        if not lo or x <= -lo[0]:
            heapq.heappush(lo, -x)
        else:
            heapq.heappush(hi, x)
        if len(lo) > len(hi) + 1:
            heapq.heappush(hi, -heapq.heappop(lo))
        elif len(hi) > len(lo):
            heapq.heappush(lo, -heapq.heappop(hi))
        if len(lo) > len(hi):
            out.append(-lo[0])
        else:
            out.append(0.5 * (-lo[0] + hi[0]))
    return out


def find_floor_threshold(values: list[float]) -> float | None:
    """Detect tight low inactive/floor cluster in log space in O(n log n)."""
    n = len(values)
    if n < 4:
        return None
    indexed = sorted((v, i) for i, v in enumerate(values))
    sv = [v for v, _ in indexed]
    orig_idx = [i for _, i in indexed]

    # Prefix max of orig_idx (last occurrence of <= sv[k])
    pref_max = [0] * n
    cur = -1
    for k in range(n):
        if orig_idx[k] > cur:
            cur = orig_idx[k]
        pref_max[k] = cur

    # Suffix min of orig_idx (first occurrence of > sv[k], i.e. in k+1..n-1)
    suff_min = [n] * n
    cur = n
    for k in range(n - 1, -1, -1):
        if orig_idx[k] < cur:
            cur = orig_idx[k]
        suff_min[k] = cur

    best_gap = 0.0
    best_thresh: float | None = None
    for k in range(1, n - 2):
        lo_val = sv[k]
        hi_val = sv[k + 1]
        gap = hi_val / lo_val
        if gap < 1.45:
            continue
        if lo_val / sv[0] > 4.5:
            continue
        # O(1) medians of sv[:k+1] and sv[k+1:]
        m_lo = k + 1
        med_lo = sv[m_lo // 2] if (m_lo & 1) else 0.5 * (sv[m_lo // 2 - 1] + sv[m_lo // 2])
        m_hi = n - m_lo
        hi_mid = m_lo + m_hi // 2
        med_hi = sv[hi_mid] if (m_hi & 1) else 0.5 * (sv[hi_mid - 1] + sv[hi_mid])
        sep = med_hi / med_lo
        if sep < 2.5:
            continue
        if m_lo > 0.65 * n and sep < 8.0:
            continue
        interspersed = suff_min[k + 1] < pref_max[k]
        if not interspersed and sep < 8.0:
            continue
        if gap > best_gap:
            best_gap = gap
            best_thresh = lo_val
    return best_thresh


def deglitch(t: list[float], v: list[float]) -> tuple[list[float], list[float]]:
    """Remove isolated single-point glitches wildly off from both neighbors."""
    m = len(v)
    if m < 4:
        return t, v
    keep = [True] * m
    for i in range(1, m - 1):
        a, b = v[i - 1], v[i + 1]
        hi = a if a >= b else b
        lo = b if a >= b else a
        if hi / lo <= 2.5:
            if v[i] > 3.0 * hi or v[i] < lo / 3.0:
                keep[i] = False
    hi0 = v[1] if v[1] >= v[2] else v[2]
    lo0 = v[2] if v[1] >= v[2] else v[1]
    if hi0 / lo0 <= 2.0 and (v[0] > 3.0 * hi0 or v[0] < lo0 / 3.0):
        keep[0] = False
    hi1 = v[-2] if v[-2] >= v[-3] else v[-3]
    lo1 = v[-3] if v[-2] >= v[-3] else v[-2]
    if hi1 / lo1 <= 2.0 and (v[-1] > 3.0 * hi1 or v[-1] < lo1 / 3.0):
        keep[-1] = False
    return (
        [ti for ti, kp in zip(t, keep) if kp],
        [vi for vi, kp in zip(v, keep) if kp],
    )


def has_confirmation_counts(act_t: list[float], onset_time: float) -> bool:
    """Check confirmation gate on active timestamps (floor excluded, glitches included)."""
    # act_t is strictly increasing; binary search via bisect-like loop or index
    lo, hi = 0, len(act_t)
    while lo < hi:
        mid = (lo + hi) // 2
        if act_t[mid] < onset_time:
            lo = mid + 1
        else:
            hi = mid
    if lo < 6 or (len(act_t) - lo) < 7:
        return False
    if (act_t[lo - 1] - act_t[0]) < 10.0:
        return False
    if (act_t[-1] - act_t[lo]) < 14.0:
        return False
    return True


def check_rule_c(act_t: list[float], ct: list[float], cy: list[float]) -> bool:
    """Check Rule C: pure tail upward departure of 2..5 readings with < 7 days post-onset."""
    m = len(cy)
    if m < 8:
        return False
    for k_tail in range(5, 1, -1):
        if m - k_tail < 6:
            continue
        base_y = cy[: m - k_tail]
        tail_y = cy[m - k_tail :]
        base_med = median(base_y)
        base_scale = max(mad(base_y, base_med), 0.03)
        min_tail = min(tail_y)
        med_tail = median(tail_y)
        # Clear upward departure in tail
        if min_tail - base_med < max(math.log(1.30), 3.0 * base_scale):
            continue
        if med_tail - base_med < max(math.log(1.35), 3.5 * base_scale):
            continue
        # Must not be a continuation of an already-elevated point right before tail
        if base_y[-1] - base_med >= max(math.log(1.20), 2.5 * base_scale):
            continue
        # Must not be a return to an earlier high regime
        sorted_base = sorted(base_y)
        p90_base = sorted_base[int(0.90 * (len(sorted_base) - 1))]
        if min_tail <= p90_base + 0.05:
            continue
        # Must not be decaying back toward baseline
        if k_tail >= 3 and tail_y[-1] < tail_y[0] - 0.5 * (tail_y[0] - base_med) and (tail_y[-1] - base_med) < math.log(1.25):
            continue
        # Time calculation using full active timestamps act_t
        t_first_elev = ct[m - k_tail]
        idx_first = 0
        lo, hi = 0, len(act_t)
        while lo < hi:
            mid = (lo + hi) // 2
            if act_t[mid] < t_first_elev:
                lo = mid + 1
            else:
                hi = mid
        idx_first = lo
        if idx_first == 0:
            continue
        last_pre_active_t = act_t[idx_first - 1]
        onset_mid = 0.5 * (last_pre_active_t + t_first_elev)
        if act_t[-1] - onset_mid < 7.0:
            return True
    return False


def is_spike_recovery(post_y: list[float], pre_m: float, pre_s: float) -> bool:
    """Return True if post_y shows a clear peak followed by recovery toward pre_m."""
    n_post = len(post_y)
    if n_post < 6:
        return False
    w_sp = min(5, n_post)
    peak_idx = max(range(0, n_post - w_sp + 1), key=lambda k: median(post_y[k : k + w_sp]))
    peak_med = median(post_y[peak_idx : peak_idx + w_sp])
    peak_diff = peak_med - pre_m
    if peak_diff < max(math.log(1.30), 3.0 * pre_s):
        return False
    after_peak = post_y[peak_idx + w_sp :]
    if len(after_peak) < 3:
        return False
    tail_seg = after_peak[len(after_peak) // 2 :] if len(after_peak) >= 10 else after_peak
    tail_diff = median(tail_seg) - pre_m
    return tail_diff < 0.5 * peak_diff and tail_diff < math.log(1.35)


def classify(timestamps: list[float], values: list[float]) -> tuple[str, float | None]:
    thresh = find_floor_threshold(values)
    if thresh is None:
        act_t = timestamps
        act_v = values
    else:
        act_t = [t for t, v in zip(timestamps, values) if v > thresh]
        act_v = [v for v in values if v > thresh]

    # Rule A and Rule B
    if len(act_t) < 15:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None

    ct, cv = deglitch(act_t, act_v)
    m = len(ct)
    if m < 13:
        if check_rule_c(act_t, ct, [math.log(v) for v in cv]):
            return "insufficient_data", None
        return "no_change", None

    cy = [math.log(v) for v in cv]

    # Compute running prefix and suffix medians in O(m log m)
    pre_meds = running_medians(cy)
    suff_meds = running_medians(cy[::-1])[::-1]

    # Windowed forward medians for spike/onset detection
    w = min(max(5, m // 25), 21)
    win_meds = [0.0] * m
    for i in range(m):
        end = min(m, i + w)
        win_meds[i] = median(cy[i:end])

    # Search for strongest persistent shift AND strongest local (spike) shift
    best_pers_score = 0.0
    best_pers_idx = -1
    best_spike_score = 0.0
    best_spike_idx = -1

    for i in range(6, m - 6):
        onset_t = 0.5 * (ct[i - 1] + ct[i])
        if not has_confirmation_counts(act_t, onset_t):
            continue
        p_med = pre_meds[i - 1]
        pers_diff = suff_meds[i] - p_med
        if pers_diff > best_pers_score:
            best_pers_score = pers_diff
            best_pers_idx = i
        win_diff = win_meds[i] - p_med
        if win_diff > best_spike_score:
            best_spike_score = win_diff
            best_spike_idx = i

    # Evaluate persistent shift candidate first (refining onset backward)
    if best_pers_idx != -1:
        p_med = pre_meds[best_pers_idx - 1]
        # Estimate pre-baseline scale from the first half of pre-segment to avoid contamination by a gradual rise
        early_end = max(6, best_pers_idx // 2)
        early_med = pre_meds[early_end - 1]
        p_scale = max(mad(cy[:early_end], early_med), 0.03)
        if best_pers_score >= math.log(1.15) and best_pers_score >= 2.5 * p_scale:
            # Refine onset backward to where local readings first depart from pre-baseline
            ref_idx = best_pers_idx
            step_thresh = max(math.log(1.15), 2.0 * p_scale)
            j = best_pers_idx
            while j > 6:
                cand_t = 0.5 * (ct[j - 2] + ct[j - 1])
                if not has_confirmation_counts(act_t, cand_t):
                    break
                prev_med = pre_meds[j - 2]
                loc_end = min(m, j - 1 + 5)
                loc_med = median(cy[j - 1 : loc_end])
                if loc_med - prev_med >= step_thresh and cy[j - 1] - prev_med >= 0.5 * step_thresh:
                    j -= 1
                    ref_idx = j
                else:
                    break

            onset_t = 0.5 * (ct[ref_idx - 1] + ct[ref_idx])
            pre_y = cy[:ref_idx]
            post_y = cy[ref_idx:]
            pre_m = median(pre_y)
            pre_s = max(mad(pre_y, pre_m), 0.03)
            post_m = median(post_y)
            shift = post_m - pre_m

            if shift >= math.log(1.15) and shift >= 2.5 * pre_s and has_confirmation_counts(act_t, onset_t):
                if is_spike_recovery(post_y, pre_m, pre_s):
                    return "spike_recovery", onset_t

                # Classify sustained_rise vs step_stable
                n_post = len(post_y)
                skip = min(3, n_post // 10)
                seg = post_y[skip:] if n_post - skip >= 6 else post_y
                n_seg = len(seg)
                t1 = seg[: n_seg // 3]
                t2 = seg[n_seg // 3 : (2 * n_seg) // 3]
                t3 = seg[(2 * n_seg) // 3 :]
                m1, m2, m3 = median(t1), median(t2), median(t3)
                seg_noise = max(mad(t1, m1), mad(t3, m3), 0.03)
                if (m3 - m1) >= max(math.log(1.20), 2.0 * seg_noise) and m3 >= m2 - 0.05:
                    return "sustained_rise", onset_t
                return "step_stable", onset_t

    # Evaluate spike_recovery candidate (where suffix median was diluted by recovery)
    if best_spike_idx != -1:
        # Refine onset backward to start of spike
        ref_idx = best_spike_idx
        p_med = pre_meds[ref_idx - 1]
        p_scale = max(mad(cy[:ref_idx], p_med), 0.03)
        if best_spike_score >= max(math.log(1.30), 3.0 * p_scale):
            while ref_idx > 6:
                cand_t = 0.5 * (ct[ref_idx - 2] + ct[ref_idx - 1])
                if not has_confirmation_counts(act_t, cand_t):
                    break
                prev_med = pre_meds[ref_idx - 2]
                if cy[ref_idx - 1] - prev_med >= max(math.log(1.25), 2.5 * p_scale):
                    ref_idx -= 1
                else:
                    break
            onset_t = 0.5 * (ct[ref_idx - 1] + ct[ref_idx])
            pre_y = cy[:ref_idx]
            post_y = cy[ref_idx:]
            pre_m = median(pre_y)
            pre_s = max(mad(pre_y, pre_m), 0.03)
            if has_confirmation_counts(act_t, onset_t) and is_spike_recovery(post_y, pre_m, pre_s):
                return "spike_recovery", onset_t

    # No change confirmed -> check Rule C
    if check_rule_c(act_t, ct, cy):
        return "insufficient_data", None

    return "no_change", None


def main() -> None:
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for in_path in sorted(in_dir.glob("*.in")):
        data = json.loads(in_path.read_text(encoding="utf-8"))
        label, onset_time = classify(data["timestamps"], data["values"])
        if onset_time is not None:
            t0, t1 = data["timestamps"][0], data["timestamps"][-1]
            if onset_time < t0:
                onset_time = t0
            elif onset_time > t1:
                onset_time = t1
            onset_time = round(onset_time, 6)
        out_path = out_dir / f"{in_path.stem}.out"
        out_path.write_text(
            json.dumps({"label": label, "onset_time": onset_time}) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
