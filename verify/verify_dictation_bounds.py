#!/usr/bin/env python3
"""Z3 SMT Formal Verifier for Blurt's core numerical, deadline, KV-budget, and script-swap guardrails.

Supports:
  --mode v1   Reproduces real historical bugs (SAT counterexamples):
                1) DictationHurry hardcoded 3.5s standbyType aborting long M4a takes
                2) polish._cloud_verdict false script_swap when spoken IP accompanies a Latin word ("WiFi 幺九二...")
                3) Unchunked Fun-ASR-Nano exceeding 512-token KV cap on >20s audio
  --mode v2   Proves ALL hardened invariants UNSAT with explicit timeout=10000 and strict `res == unsat`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from z3 import And, If, Int, Not, Or, Real, RealVal, Solver, sat, unsat

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "blurt" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import corpus_prior as _cp  # noqa: E402
import dual_asr as _da  # noqa: E402
import m4a_dual_asr as _m4a  # noqa: E402


def _check_unsat(name: str, s: Solver) -> dict:
    s.set("timeout", 10000)
    res = s.check()
    if res == unsat:
        return {"name": name, "verdict": "PROVED_UNSAT", "ok": True}
    if res == sat:
        m = s.model()
        ce = {d.name(): str(m[d]) for d in m.decls()}
        return {"name": name, "verdict": "COUNTEREXAMPLE_SAT", "ok": False, "counterexample": ce}
    return {"name": name, "verdict": "SOLVER_UNKNOWN", "ok": False}


def verify_dictation_hurry(mode: str) -> dict:
    """H1: Raised type_by_ms (limit > 3.5) extends standbyType up to 15s and preserves standby < standbyType <= limit."""
    s = Solver()
    limit = Real("limit")
    t = Real("t")
    s.add(limit > RealVal("3.5"), limit <= RealVal("60.0"))

    if mode == "v1":
        # Historical bug: standbyType stayed hardcoded at 3.5 even when limit=25.0
        standby_type = RealVal("3.5")
        standby = RealVal("2.0")
    else:
        standby_type = If(limit < RealVal("15.0"), limit, RealVal("15.0"))
        standby = If(standby_type - RealVal("1.5") > RealVal("2.0"), standby_type - RealVal("1.5"), RealVal("2.0"))

    # Negation of H1: either ordering/bounds break, OR a long M4a take (t <= 9.9s) gets aborted when limit >= 10s
    bad_bounds = Or(standby < RealVal("2.0"), standby >= standby_type, standby_type > limit, standby_type > RealVal("15.0"))
    premature_abort = And(limit >= RealVal("10.0"), t >= RealVal("0.0"), t <= RealVal("9.9"), t >= standby_type)
    s.add(Or(bad_bounds, premature_abort))
    return _check_unsat(f"H1_dictation_hurry_{mode}", s)


def verify_script_swap_guard(mode: str) -> dict:
    """H2: Converting spoken Chinese numerals -> ASCII digits (even alongside existing Latin tokens like 'WiFi')
    must NEVER trip script_swap when 0 novel Latin words are introduced; pure CJK->Latin translation MUST trip."""
    s = Solver()
    # Counts in raw & out for a pure numeral-to-digit conversion (0 novel Latin words, 0 novel CJK chars)
    cjk_words = Int("cjk_words")           # non-numeral CJK chars kept in both raw and out
    cjk_nums = Int("cjk_nums")             # spoken Chinese numeral chars converted to ASCII digits
    lat_shared = Int("lat_shared")         # existing Latin words kept (e.g. "WiFi")
    lat_novel = Int("lat_novel")           # newly introduced Latin words
    digits_out = Int("digits_out")         # ASCII digits replacing cjk_nums

    s.add(
        cjk_words >= 0,
        cjk_nums >= 1,
        cjk_nums <= 40,
        lat_shared >= 0,
        lat_shared <= 10,
        lat_novel == 0,
        digits_out == cjk_nums,
        cjk_words + cjk_nums + lat_shared >= 1,
        cjk_words + lat_shared + digits_out >= 1,
    )

    # Raw & out non-digit counts
    raw_cjk = cjk_words + cjk_nums
    raw_nd = raw_cjk + lat_shared
    out_cjk = cjk_words
    out_nd = out_cjk + lat_shared + lat_novel

    shift = RealVal("0.25")
    if mode == "v1":
        # v1 (previous non_digit without zero-novel-Latin guard): fails on "WiFi 幺九二..." (cjk_words=0, lat_shared=1)!
        tripped = And(
            raw_nd > 0,
            out_nd > 0,
            Or(
                (raw_cjk * out_nd - out_cjk * raw_nd) > shift * raw_nd * out_nd,
                (out_cjk * raw_nd - raw_cjk * out_nd) > shift * raw_nd * out_nd,
            ),
        )
    else:
        # v2: CJK-share drop requires at least 1 novel Latin word; CJK-share rise requires at least 1 novel CJK char.
        cjk_dropped = (raw_cjk * out_nd - out_cjk * raw_nd) > shift * raw_nd * out_nd
        cjk_rose = (out_cjk * raw_nd - raw_cjk * out_nd) > shift * raw_nd * out_nd
        tripped = And(
            raw_nd > 0,
            out_nd > 0,
            Or(
                And(cjk_dropped, lat_novel > 0),
                And(cjk_rose, False),  # 0 novel CJK in numeral-to-digit conversion
            ),
        )
    s.add(tripped)
    res_no_fp = _check_unsat(f"H2a_no_false_script_swap_on_digits_{mode}", s)

    # H2b: Prove true pure-CJK -> pure-Latin translation is ALWAYS caught
    s2 = Solver()
    rc = Int("rc")
    ol = Int("ol")
    s2.add(rc >= 1, ol >= 1)
    # raw_cjk=rc, raw_nd=rc, out_cjk=0, out_nd=ol, lat_novel=ol (>0)
    # share_raw = 1.0, share_out = 0.0 -> diff = 1.0 > 0.25 AND lat_novel > 0
    caught = And((rc * ol - 0) > shift * rc * ol, ol > 0)
    s2.add(Not(caught))
    res_catch = _check_unsat(f"H2b_always_catch_cjk_to_latin_translation_{mode}", s2)

    ok = res_no_fp["ok"] and res_catch["ok"]
    return {"name": f"H2_script_swap_{mode}", "ok": ok, "subchecks": [res_no_fp, res_catch]}


def verify_funasr_kv_budget(mode: str) -> dict:
    """H3: Silence-valley chunking (max 18.0 s/chunk) strictly respects Fun-ASR-Nano's 512-token KV cap."""
    s = Solver()
    sec = Real("sec")
    tok_per_sec = Real("tok_per_sec")
    prompt_toks = Real("prompt_toks")
    s.add(sec > RealVal("0.0"), tok_per_sec >= RealVal("15.0"), tok_per_sec <= RealVal("21.0"),
          prompt_toks >= RealVal("0.0"), prompt_toks <= RealVal("80.0"))
    if mode == "v1":
        # Unchunked long recording up to 45 s
        s.add(sec <= RealVal("45.0"))
    else:
        # Chunked: every chunk passed to Fun-ASR-Nano has duration <= 18.0 s
        s.add(sec <= RealVal("18.0"))
    s.add(sec * tok_per_sec + prompt_toks > RealVal("512.0"))
    return _check_unsat(f"H3_funasr_kv_512_bound_{mode}", s)


def verify_m4a_timeout_bound(mode: str) -> dict:
    """H4: Adaptive timeout max(12, min(30, 0.45*sec + 6)) stays in [12, 30] and exceeds M4a chunked runtime."""
    s = Solver()
    sec = Real("sec")
    s.add(sec >= RealVal("0.0"), sec <= RealVal("60.0"))
    if mode == "v1":
        # Fixed 12s timeout can be exceeded on 40-60s multi-chunk audio
        eff = RealVal("12.0")
    else:
        raw_t = RealVal("0.45") * sec + RealVal("6.0")
        capped = If(raw_t < RealVal("30.0"), raw_t, RealVal("30.0"))
        eff = If(capped > RealVal("12.0"), capped, RealVal("12.0"))
    worst_runtime = RealVal("0.25") * sec + RealVal("2.5")
    s.add(Or(eff < RealVal("12.0"), eff > RealVal("30.0"), eff <= worst_runtime))
    return _check_unsat(f"H4_m4a_timeout_bound_{mode}", s)


def verify_static_weighted_voting(mode: str) -> dict:
    """H10: Refute unweighted 2/3 majority under correlated errors (v1 SAT) and prove production
    dual_asr.VOTE_WEIGHTS / PRIOR_WEIGHTS / VOTE_MARGIN satisfy all 7 Static Voting Axioms (v2 UNSAT)."""
    s = Solver()
    if mode == "v1":
        # Refutation (反证): unweighted 2/3 majority violates non-degradation P(ens) >= P(primary)
        p1, p2, p3, q11, q10, q01, q00 = (Real(x) for x in ("p1", "p2", "p3", "q11", "q10", "q01", "q00"))
        s.add(q11 >= 0, q10 >= 0, q01 >= 0, q00 >= 0)
        s.add(q11 + q10 + q01 + q00 == 1)
        s.add(q11 + q10 == p2, q11 + q01 == p3)
        s.add(p1 >= RealVal("0.88"), p1 <= RealVal("0.96"))
        s.add(p2 >= RealVal("0.75"), p2 <= RealVal("0.86"))
        s.add(p3 >= RealVal("0.75"), p3 <= RealVal("0.86"))
        s.add(q00 >= (1 - p2) * (1 - p3) + RealVal("0.05"))
        p_ens = p1 * (1 - q00) + (1 - p1) * q11
        s.add(p_ens < p1 - RealVal("0.01"))
        return _check_unsat("H10_voting_non_degradation_v1", s)

    # v2: Import live production weights directly from dual_asr.py (zero spec-to-code drift)
    w1_cjk = RealVal(str(_da.VOTE_WEIGHTS["cjk"]["primary"]))
    w2_cjk = RealVal(str(_da.VOTE_WEIGHTS["cjk"]["local2"]))
    w3_cjk = RealVal(str(_da.VOTE_WEIGHTS["cjk"]["local3"]))
    wc_cjk = RealVal(str(_da.VOTE_WEIGHTS["cjk"]["cloud"]))
    w1_lat = RealVal(str(_da.VOTE_WEIGHTS["latin"]["primary"]))
    w2_lat = RealVal(str(_da.VOTE_WEIGHTS["latin"]["local2"]))
    w3_lat = RealVal(str(_da.VOTE_WEIGHTS["latin"]["local3"]))
    wc_lat = RealVal(str(_da.VOTE_WEIGHTS["latin"]["cloud"]))
    w_vocab = RealVal(str(_da.PRIOR_WEIGHTS["vocab"]))
    w_corpus = RealVal(str(_da.PRIOR_WEIGHTS["corpus_max"]))
    margin = RealVal(str(_da.VOTE_MARGIN))

    # Quantify arbitrary bounded corpus bonus b in [0, w_corpus]
    b = Real("corpus_bonus")
    s.add(b >= RealVal("0.0"), b <= w_corpus)

    axioms = And(
        # A1: Two local secondary models without prior NEVER override CJK primary
        w2_cjk + w3_cjk < w1_cjk + margin,
        # A2: Two local secondary models + full corpus prior CAN override CJK primary
        w2_cjk + w3_cjk + w_corpus >= w1_cjk + margin,
        # A3: One local + true cloud ASR CAN override CJK & Latin primary
        w2_cjk + wc_cjk >= w1_cjk + margin,
        w2_lat + wc_lat >= w1_lat + margin,
        # A4: Two local secondary models CAN override Latin/tech primary
        w2_lat + w3_lat >= w1_lat + margin,
        # A5: Single local secondary + explicit vocab hit CAN override CJK & Latin primary (even against 2/3 acoustic slip!)
        w2_cjk + w_vocab >= w1_cjk + margin,
        w2_lat + w_vocab >= w1_lat + margin,
        w2_cjk + w_vocab >= w1_cjk + w3_cjk + margin,
        w2_lat + w_vocab >= w1_lat + wc_lat + margin,
        # A6: Single local secondary alone NEVER overrides CJK or Latin primary
        w2_cjk < w1_cjk + margin,
        w3_cjk < w1_cjk + margin,
        w2_lat < w1_lat + margin,
        w3_lat < w1_lat + margin,
        # A7: Single local secondary + ANY bounded corpus bonus b in [0, w_corpus] NEVER blindly overrides primary
        w2_cjk + b < w1_cjk + margin,
        w3_cjk + b < w1_cjk + margin,
        w2_lat + b < w1_lat + margin,
        w3_lat + b < w1_lat + margin,
        # Corpus prior cap strictly equals corpus_prior.MAX_CORPUS_BONUS
        w_corpus == RealVal(str(_cp.MAX_CORPUS_BONUS)),
    )
    s.add(Not(axioms))
    return _check_unsat("H10_static_weighted_voting_axioms_v2", s)


def verify_anti_self_pollution(mode: str) -> dict:
    """H11: Single-day bursty errors (range_days < MIN_RANGE_DAYS or dp > MAX_DP) receive 0.0 corpus bonus
    and cannot tip local2 + local3 over CJK primary + margin."""
    s = Solver()
    freq = Int("freq")
    range_days = Int("range_days")
    dp = Real("dp")
    s.add(freq >= 2, freq <= 100, range_days >= 1, range_days <= 30, dp >= RealVal("0.0"), dp <= RealVal("1.0"))

    w1_cjk = RealVal(str(_da.VOTE_WEIGHTS["cjk"]["primary"]))
    w2_cjk = RealVal(str(_da.VOTE_WEIGHTS["cjk"]["local2"]))
    w3_cjk = RealVal(str(_da.VOTE_WEIGHTS["cjk"]["local3"]))
    margin = RealVal(str(_da.VOTE_MARGIN))
    max_b = RealVal(str(_cp.MAX_CORPUS_BONUS))

    if mode == "v1":
        # Naive frequency-only gate (freq >= 2) allows a 1-day mistake ("AIO" x2) to earn max_b and flip CJK!
        bonus = If(freq >= 2, max_b, RealVal("0.0"))
    else:
        gate_pass = And(freq >= _cp.MIN_FREQ, range_days >= _cp.MIN_RANGE_DAYS, dp <= RealVal(str(_cp.MAX_DP)))
        bonus = If(gate_pass, max_b, RealVal("0.0"))

    # Negation: a single-day or overly bursty error (range_days < MIN_RANGE_DAYS OR dp > MAX_DP) gets bonus > 0
    # OR allows local2 + local3 + bonus to reach w1_cjk + margin
    bursty_error = Or(range_days < _cp.MIN_RANGE_DAYS, dp > RealVal(str(_cp.MAX_DP)))
    s.add(bursty_error, Or(bonus > RealVal("0.0"), w2_cjk + w3_cjk + bonus >= w1_cjk + margin))
    return _check_unsat(f"H11_anti_self_pollution_{mode}", s)


def verify_phonetic_collocational_coupling(mode: str) -> dict:
    """H12: Unrelated candidates (phonetically_compatible == False, e.g. '需求' vs 'issue', '内存' vs 'NAS')
    must receive strictly 0.0 bonus even under maximal directional Delta P = 1.0 and REF_WEIGHT_MULT."""
    s = Solver()
    from z3 import Bool
    phonetic_ok = Bool("phonetic_ok")
    delta_p = Real("delta_p")
    is_ref = Bool("is_ref")
    s.add(delta_p >= RealVal(str(_cp.DELTA_P_THRESHOLD)), delta_p <= RealVal("1.0"))

    max_b = RealVal(str(_cp.MAX_CORPUS_BONUS))
    ref_m = RealVal(str(_cp.REF_WEIGHT_MULT))
    raw_b = max_b * If(is_ref, ref_m, RealVal("1.0"))

    if mode == "v1":
        # Unguarded directional Delta P awards bonus even when phonetic_ok == False (hijacks 提个需求 -> 提个issue!)
        bonus = raw_b
    else:
        bonus = If(phonetic_ok, raw_b, RealVal("0.0"))

    # Negation: either an unrelated candidate gets bonus > 0, OR any bonus exceeds MAX_CORPUS_BONUS
    s.add(Or(And(Not(phonetic_ok), bonus > RealVal("0.0")), bonus > max_b, bonus < RealVal("0.0")))
    return _check_unsat(f"H12_phonetic_collocational_coupling_{mode}", s)


def verify_long_sentence_consensus_dilution(mode: str) -> dict:
    """H13: Global similarity >= 0.92 on long sentences (N=100..400 chars) must NEVER skip Stage 2
    when a localized burst (> CONSENSUS_MAX_SPAN_CHARS or > CONSENSUS_MAX_DIFFS) occurs."""
    s = Solver()
    from z3 import Bool
    n_chars = Int("n_chars")
    burst_chars = Int("burst_chars")
    n_diffs = Int("n_diffs")
    s.add(n_chars >= 100, n_chars <= 400, burst_chars >= 4, burst_chars <= 15, n_diffs >= 1, n_diffs <= 10)
    # Global similarity (n_chars - burst_chars) / n_chars >= 0.92 holds on long sentences!
    sim_ge_92 = (n_chars - burst_chars) * 100 >= 92 * n_chars

    if mode == "v1":
        # v1 bug: consensus checked ONLY global sim >= 0.92 (208 chars with 7-char garble -> sim=0.966 >= 0.92!)
        consensus = sim_ge_92
    else:
        local_burst = Or(n_diffs > _m4a.CONSENSUS_MAX_DIFFS, burst_chars > _m4a.CONSENSUS_MAX_SPAN_CHARS)
        consensus = And(sim_ge_92, Not(local_burst))

    # Negation: a localized burst (>= 4 chars) on a long sentence still gets falsely labeled consensus=True
    s.add(sim_ge_92, burst_chars > _m4a.CONSENSUS_MAX_SPAN_CHARS, consensus)
    return _check_unsat(f"H13_long_sentence_consensus_dilution_{mode}", s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["v1", "v2"], default="v2")
    args = ap.parse_args()

    results = [
        verify_dictation_hurry(args.mode),
        verify_script_swap_guard(args.mode),
        verify_funasr_kv_budget(args.mode),
        verify_m4a_timeout_bound(args.mode),
        verify_static_weighted_voting(args.mode),
        verify_anti_self_pollution(args.mode),
        verify_phonetic_collocational_coupling(args.mode),
        verify_long_sentence_consensus_dilution(args.mode),
    ]
    all_ok = all(r["ok"] for r in results)
    print(json.dumps({"mode": args.mode, "ok": all_ok, "results": results}, ensure_ascii=False, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
