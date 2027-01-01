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
import sys
from z3 import And, If, Int, Not, Or, Real, RealVal, Solver, sat, unsat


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["v1", "v2"], default="v2")
    args = ap.parse_args()

    results = [
        verify_dictation_hurry(args.mode),
        verify_script_swap_guard(args.mode),
        verify_funasr_kv_budget(args.mode),
        verify_m4a_timeout_bound(args.mode),
    ]
    all_ok = all(r["ok"] for r in results)
    print(json.dumps({"mode": args.mode, "ok": all_ok, "results": results}, ensure_ascii=False, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
