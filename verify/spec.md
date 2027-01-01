# Blurt Dictation Cascade & Entity Guardrails — Formal Specification (`verify/spec.md`)

This document defines the machine-checkable feasible solution space for the critical ~10% of Blurt's custom dictation pipeline (`DictationHurry`, `polish._cloud_verdict` / `same_number`, `m4a_dual_asr` + M4a chunking, `cloud_privacy_gate` Track-B bridge, `entity_gazetteer` inverted index, and `ime_vocab_sync` PII firewall).

## 1. Hard Invariants

| ID | Subsystem | Property | Verdict Tier | Falsifier / Prover |
| :--- | :--- | :--- | :--- | :--- |
| **H1** | `DictationHurry.swift` | Whenever user raises `limit > 3.5` (e.g. `type_by_ms = 25000`), `2.0 <= standby < standbyType <= min(limit, 15.0)` and `t < 10.0 => step != .typeStandby` for `limit >= 10.0`. Default (`limit == nil`) remains `standby = 2.0, standbyType = 3.5`. | `PROVED_UNSAT` | `verify/verify_dictation_bounds.py` (`--mode v2`) |
| **H2** | `polish._cloud_verdict` | Converting any count of spoken Chinese numerals to ASCII digits — even alongside existing Latin tokens (e.g. `"WiFi 幺九二..." -> "WiFi 192.168..."`) — never triggers `script_swap` when zero novel Latin words are added; conversely, pure CJK -> pure Latin (or pure Latin -> pure CJK) translation ALWAYS triggers `script_swap`. | `PROVED_UNSAT` + `FUZZED_ZERO_VIOLATIONS` | `verify/verify_dictation_bounds.py` + `verify/test_props_blurt_invariants.py` |
| **H3** | M4a `server.py` Track B | Every silence-chunked slice of length `<= 18.0 s` satisfies `audio_tokens(sec) + prompt_tokens <= 512` (Fun-ASR-Nano KV capacity), preventing silent truncation/empty Track B. | `PROVED_UNSAT` | `verify/verify_dictation_bounds.py` |
| **H4** | `m4a_dual_asr.py` | Adaptive client timeout `max(12.0, min(30.0, 0.45 * sec + 6.0))` stays within `[12.0, 30.0]` and strictly exceeds worst-case chunked M4a runtime `0.25 * sec + 2.5` for all `0 <= sec <= 60.0`. | `PROVED_UNSAT` | `verify/verify_dictation_bounds.py` |
| **H5** | 4-Stage Privacy & Cascade Protocol | `(appPrivate \/ hasSecret) => cloudBytesSent == 0`; `stage1Consensus => cloudBytesSent == 0`; during `Stage1M4a` with `loading_since` set, `CPUWatch` never falsely kills `asr-serve` for `waitedSec <= 15`; cross-process Track B bridge is ONLY consumed when `trackBSourceId == rawTextId` and `trackBAgeSec <= 45`. | `FUZZED_ZERO_VIOLATIONS` (Quint 500 samples × 25 steps + v1 `[WITN]` + reachability witness) | `verify/dictation_cascade_v2.qnt` + `verify/dictation_cascade_v1.qnt` |
| **H6** | `entity_gazetteer` Inverted Index | Soft-pinyin bigram + Latin token inverted index has **0% recall loss** relative to brute-force scan over all seed entries, never triggers automatic 2-char CJK fuzzy hijack on everyday homophones (`未来/还是/自己/交付/...`), never fuzzy-matches protected common ASCII words (`super/strata/infer/...`), and enforces word boundaries on Latin aliases (`opus` never matches inside `Scopus`). | `FUZZED_ZERO_VIOLATIONS` | `verify/test_props_blurt_invariants.py` |
| **H7** | `ime_vocab_sync` & `cloud_privacy_gate` | Secrets (`sk-...`, `ghp_...`, `AKIA...`), URLs, emails, phone numbers, and private apps (`WeChat`, `1Password`, `Keychain Access`, `Messages`, `Signal`, `Telegram`) are ALWAYS blocked from outbound cloud ASR / Wikidata calls and IME vocab ingestion. | `FUZZED_ZERO_VIOLATIONS` | `verify/test_props_blurt_invariants.py` |
| **H8** | `m4a_dual_asr._clean_asr_text` | Special silence tokens (`/sil`, `<|sil|>`, `<|nospeech|>`, `<|endoftext|>`) are completely eliminated and cleaning is idempotent (`f(f(s)) == f(s)`). | `FUZZED_ZERO_VIOLATIONS` | `verify/test_props_blurt_invariants.py` |
| **H9** | `dual_asr` & `polish_cloud` Tri-ASR Arbitration | Two secondary recognizers sharing a pure-CJK non-vocab divergence never emit a forced `-> prefer` override over a non-empty primary transcript; local M4a Track B injected via `stage1-trackb.json` is always labeled `local3` / `Also heard (local 3):` and never mislabeled as `cloud=` / `Cloud heard:`. | `FUZZED_ZERO_VIOLATIONS` | `verify/test_props_blurt_invariants.py` |
| **H10** | `dual_asr.static_vote` Static Weighted ROVER | Unweighted 2/3 majority is refuted under correlated secondary errors (`v1 SAT`: `-7.03%` degradation); live `VOTE_WEIGHTS`/`PRIOR_WEIGHTS`/`VOTE_MARGIN` satisfy all 7 Static Voting Axioms (A1–A7: no dual-local CJK hijack without prior; dual-local + corpus prior or local + cloud CAN override; single-local + bounded corpus prior NEVER blindly overrides primary on CJK or Latin). | `PROVED_UNSAT` + `FUZZED_ZERO_VIOLATIONS` | `verify/verify_dictation_bounds.py` + `verify/test_props_blurt_invariants.py` |
| **H11** | `corpus_prior` Anti-Self-Pollution Gate | Any term occurring on `< MIN_RANGE_DAYS` (`2`) days or with Gries's `DP > MAX_DP` (`0.75`) receives strictly `0.0` corpus bonus and cannot tip `local2 + local3` over `primary + margin` (zero self-reinforcing hallucination loop). | `PROVED_UNSAT` + `FUZZED_ZERO_VIOLATIONS` | `verify/verify_dictation_bounds.py` + `verify/test_props_blurt_invariants.py` |
| **H12** | `corpus_prior` Phonetic-Collocational Coupling | Any non-primary candidate that is NOT `phonetically_compatible` with primary (e.g. `需求` vs `issue`, `内存` vs `NAS`) receives strictly `0.0` bonus even when directional $\Delta P = 1.0$ or Gries's $DP$ is strong; all bonuses (including Layer-2 Reference Corpus) remain strictly bounded in `[0.0, 0.35]`. | `PROVED_UNSAT` + `FUZZED_ZERO_VIOLATIONS` | `verify/verify_dictation_bounds.py` + `verify/test_props_blurt_invariants.py` |

## 2. Bounded Invariants

- **B1 (`polish.same_number`)**: Spoken digit-by-digit strings with `幺=1` and normalized IP/port separators (`192.168.101.191:8080`) preserve exact digit order (`seq_digits == b_digits`) and never drop spoken decimal points (`sep_count(b) >= dot_count(seq)`).
- **B2 (`entity_gazetteer` latency)**: Indexed lookup over the full 742-entity seed gazetteer stays bounded well below `15 ms` per call (empirically `~2.2 ms`).
- **B3 (`stage1-trackb.json` bridge)**: Ring buffer stores at most 5 recent divergent takes with `0600` file mode and 45 s TTL expiry.
- **B4 (`dual_asr._sttr`)**: Standardized Type-Token Ratio (chunk=24) is invariant to transcript length for diverse speech (`STTR == 1.0`), while stuck repetition loops collapse below `0.25`.
- **B5 (`corpus_prior.score_candidate`)**: Output bonus is strictly bounded to `[0.0, 0.35]` (`MAX_CORPUS_BONUS`), Log-Dice is clamped to `[0.0, 14.0]`, and Gries's `DP` is clamped to `[0.0, 1.0]`.

## 3. Explicit Assumptions

- **A1**: M4a `Fun-ASR-Nano-2512-int8` audio token rate is bounded by `<= 21 tokens/s` and static `DEFAULT_HOTWORDS` prompt overhead is bounded by `<= 80 tokens` (measured empirically from M4a `stderr.log`: `33.5 s -> 694 audio tokens`, `20.7 tokens/s`).
- **A2**: M4a chunked dual-ASR wall latency on 10-core Apple M4 CPU (6t) + Metal GPU is bounded by `<= 0.25 * sec + 2.5 s` under normal load (measured: `33.5 s -> 6.6 s`, `41.7 s -> 8.3 s`).
- **A3**: `WarmServer.swift` refreshes `asr-serve.json` `"loading_since"` every 0.25 s tick with `loadTrusted = 90.0 s` (`> 30.0 s` max M4a timeout).
- **A4**: Local LLM (`oMLX Qwen4-35B`) outputs are non-deterministic; formal verification proves the **deterministic guardrails, routing, privacy gates, and entity-index contracts** around the LLM, not the LLM's internal token probabilities.

## 4. Unverified Boundaries

- **U1 (Cross-language Swift mirror)**: `DictationHurry.swift` is modeled in Z3 (`verify_dictation_bounds.py`) rather than verified directly by a Swift solver; equivalence is guarded by the native `DictationHurryTests.swift` unit test and `blurt-recorder --selftest`.
- **U2 (Acoustic WER & LLM polish fluency)**: Real-world transcription accuracy and natural phrasing depend on speech acoustics and LLM weights — validated empirically via live audio replays and EDD history audits, not SMT proofs.
- **U3 (OS/filesystem atomicity)**: `os.replace` atomicity and `fcntl.flock` mutual exclusion rely on macOS APFS/POSIX kernel guarantees.
