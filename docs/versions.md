# Strata versions: 0.2.28-sycl vs 0.2.31–0.2.34-sycl on the Arc Pro B70 (Linux)

> Later releases: 0.2.37 brought the Qwen4 overhaul and DFlash2 (the 324.3 tok/s B70 Windows
> "peak" figure), 0.2.41/0.2.42 the Linux Intel Arc packages and the refreshed `0.2.42-sycl`
> Docker image. See [dflash2-0.2.42.md](dflash2-0.2.42.md) for DFlash2 setup, the Linux B70
> verify-window crash and its `STRATA_VERIFY_QDEDUP=0` workaround, and the measurements.

Measured 2026-12-18/19 on this machine: Intel Arc Pro B70 32 GB (30.3 GiB usable VRAM, `xe`),
AMD Ryzen 5 5500, 61 GB RAM, Ubuntu 26.04, Qwen4-35B-A3B `UD-Q4_K_XL`, the same `strata-data`
volume and model files throughout. Model args otherwise unchanged (`--stream-experts
--vram-reserve-mib 2048 --expert-cache auto --prefill 4096 --kv int8 --vision
--conversation-cache-slots 12`, plus MTP).

**Current setup stays on `0.2.28-sycl` (engine 0.1.74):** it is the only release tested here that
serves 256K context with 2 batch slots, MTP, pictures and full expert cache together, and it is
what `strata-qwen4` pins.

## Release map for Qwen4 on Intel

| Image | Qwen4 engine | Notes that matter here |
|---|---|---|
| `0.2.28-sycl` | 0.1.74 (`strata-q4-lite` shape component) | Our working setup. |
| `0.2.29-sycl` | 0.1.77 | Qwen replaced the Qwen4 MTP draft weights on 2026-12-07 (`HF_REVISION` `849378c8…` → `e45bb952…`); setup rebuilds `mtp-rt` once. DFlash2 opt-in. |
| (no `0.2.30-sycl`) | 0.1.79 | Control 0.1.78 changes (included from `0.2.31-sycl`): **no `--kv-resident` on SYCL** and the **Intel Auto drafter rule**. Qwen4 `.strata` tiers move to the main `strata` engine. |
| `0.2.31-sycl` | 0.1.79 | First SYCL image with the 0.2.30 changes; fixes, new GGUF quants, Terminal pictures on Intel. |
| `0.2.32-sycl` | 0.1.81 | Qwen4 on one engine on NVIDIA/Intel/Mac (standalone `strata-q4-lite` program gone from those packages; the `q4_lite` shape component still ships `strata` for the GGUF build); pictures on Intel main route; BF16 PLE option; calibrated STRP profile only on CUDA GGUF. Loop on Intel not yet. |
| `0.2.33-sycl` | 0.1.83 | AMD moves to the main engine; DFlash2 everywhere; RTX 30 work; B70 outputs unchanged from 0.1.81; Loop on Intel still not. |
| `0.2.34-sycl` | 0.1.84 | B70 SYCL W=64/128 + KQP kernels, but **KQP default is Windows-only** (`serve/kqp_default.py` `B70_WINDOWS_ONLY = True`): Linux Intel keeps W=8 packages and KQP off. `strata-vision` is bundled in the `q4_lite` package. |

Also: `latest-sycl` in GHCR was still pointing at an old Nov 25 image (no `q4_lite` engine at
all) at the time of these tests. Pin the version tag; `0.2.30-sycl` does not exist.

## Why the 0.2.28 config is slow on 0.2.33/0.2.34

1. **`--kv-resident 32768` is rejected by the new Control on Intel.**
   Commit `48db640eb` (in 0.2.30+, "Intel Arc: setup writes no `--kv-resident`") records
   GATE-INTEL on a B70 with `UD-Q4_K_XL` at 128K: `--kv-resident 32768` changed the answer from
   the first token (0/64 against the reference) and was 15% slower (137 vs 161 tok/s); without it
   the answers were 64/64. `qwen4_family.kv_resident_args()` returns `[]` for `sycl`.
   Our 0.2.28 launcher/config still passes it, so the new engine runs with a path its Control
   refuses to write.
2. **Drafting Auto disables MTP for UD builds on Intel.**
   Commit `e3e624859` (0.2.30+, "Auto drafter rule"): on Intel Arc, Auto = plain + lookup
   (`--spec 2`) for every Unsloth UD build, including `UD-Q4_K_XL`. Auto MTP is reserved for
   GSQ-RCO builds and Compact/Balanced when the card holds the whole build with the drafter. A
   drafter **named** (MTP by name / `qwen4_mtp_mode: "on"`, preset `"mtp": "on"`) still starts when
   the build fits with it — `sycl_drafter_need_gib("UD-Q4_K_XL", "mtp")` is 26.9 GiB, under this
   card's 30.3 GiB, so explicit MTP is allowed. (The upstream commit note says UD-Q4_K_XL on a B70
   measured MTP 86.7 vs plain 216.6 tok/s with the Dec-7 head; on this Linux 61 GB box with
   engine 0.1.84 our measurements were the other way round: named MTP 122–129 tok/s vs Auto plain
   76–84 at 128K, 1 slot.)
3. **K/V no longer streams on Intel, so each slot costs real VRAM.**
   With `--kv-resident` gone, the whole K/V of each slot lives in VRAM: 3.03 GiB per slot at 256K
   int8 (vs 0.77 GiB with `--kv-resident 32768` in 0.2.28). The engine automatically shrinks the
   expert cache: 256K with 2 slots → 8,160 of 10,240 expert slots (some experts over PCIe);
   128K with 2 slots → 9,055 slots; 256K with 1 slot → 9,672 slots; 128K with 1 slot → 10,240.
4. Secondary: the MTP runtime built in 0.2.28 came from the old (pre-Dec-7) weights. On 0.2.29+
   setup rebuilds `mtp-rt` once from revision `e45bb952`. Our 0.2.34 tests kept the old runtime
   and still saw 75–85% draft acceptance (0.2.34 also passes `--mtp-q4 proj --mtp-hnorm stream` on
   SYCL).

## Measurements

Tok/s decode (greedy, temperature 0), same prompts on both versions:

| Version / config | Short 60 tok | 300-tok prose |
|---|---:|---:|
| **0.2.28-sycl** (current): 256K, 1 slot (`PARALLEL=1`), `--kv-resident 32768`, MTP auto (on) | 115.6 | 123.9–124.6 |
| **0.2.28-sycl**: 256K, `--batch 2`, `--kv-resident 32768`, MTP auto (short replies, `PARALLEL=2` runs) | 126.3 (150 tok) | 87.2* |
| 0.2.34-sycl, **unchanged 0.2.28 config** (256K, `--batch 2`, `--kv-resident 32768`, `qwen4_mtp_mode: auto` → server turns MTP off) | 43.9 | 41.2–47.0 |
| 0.2.34-sycl, remove `--kv-resident`, 256K, `--batch 2`, Auto plain | 52.5 | 60.2–65.8 |
| 0.2.34-sycl, remove `--kv-resident`, 256K, `--batch 2`, `qwen4_mtp_mode: on` (MTP named, old `mtp-rt`) | 22.4 (first, cold) | 70.0 (cold) / 103.5 |
| 0.2.34-sycl, remove `--kv-resident`, 128K, 1 slot, Auto plain | 83.7 | 76.2–79.3 |
| 0.2.34-sycl, remove `--kv-resident`, 128K, 1 slot, MTP named | 111.1 | 122.5–128.3 |
| 0.2.34-sycl, remove `--kv-resident`, 256K, 1 slot, MTP named | 111.7 | 123.3–128.8 |
| 0.2.34-sycl, remove `--kv-resident`, 128K, 2 slots, MTP named | solo 108.0 | 2 concurrent: 48.8 and 52.5 each, 6.5 s wall for 300 tokens each |

\* The 87.2 figure was measured at 128K before the context was raised, and on 0.2.28 the 300-token
prose at 256K was 123.9–124.6 with `--batch 2` in the args (solo requests do not use batch slots).

Other 0.2.28 measurements (current setup): 4,050-token prompt 1,854 tok/s prefill, needle correct;
12,900-token prompt 2,638 tok/s prefill, needle correct, follow-up reused 12,896 cached tokens in
0.83 s (107.6 tok/s decode). With `PARALLEL=2`: two 150-token requests at once ran ~49 and ~57
tok/s each, both finished in 3.5 s wall (solo 1.5 s) — but see the long-prompt stall in the README
Caveats; `PARALLEL` therefore defaults to 1 now.

## Getting comparable (slightly slower) speed on 0.2.34-sycl

Two example run configs are in `configs/`:

- `configs/run-config-0.2.34-256k-1slot.json` — **fastest single chat**: 256K context, 1 slot,
  `--kv-resident` removed, MTP named (`qwen4_mtp_mode: "on"`). Measured 111.7 / 123.3–128.8 tok/s;
  expert cache 9,672 slots.
- `configs/run-config-0.2.34-128k-2slots.json` — **keep 2 parallel requests**: 128K per slot,
  `--batch 2`, `"parallel": 2`, `--kv-resident` removed, MTP named. Measured 108 tok/s solo and
  ~49–53 tok/s each for two concurrent 300-token requests; expert cache 9,055 slots.

What must change, relative to the 0.2.28 config:

1. Remove `--kv-resident 32768` (and its value) from the run config's `args`.
2. Set `"qwen4_mtp_mode": "on"` in the run config (and keep `"qwen4_mtp"` /
   `"qwen4_mtp_spec": 3`). Auto will otherwise turn MTP off on Intel for this UD build.
3. Set the preset's `"mtp": "on"` too, or the launcher rewrites the state config back to Auto:
   - 256K 1-slot: preset `"context": 262144`, `"parallel": 1`.
   - 128K 2-slots: preset `"context": 131072`, `"parallel": 1` (the preset's own `parallel` stays 1
     on purpose — the Terminal only offers `--parallel` for `.strata` builds and would print a
     misleading "answers one request at a time" warning; the run config's `"parallel": 2` plus
     `--batch 2` are what actually give two slots).
4. Keep `--stream-experts`, `--vram-reserve-mib 2048`, `--expert-cache auto`, `--prefill 4096`,
   `--kv int8`, `--vision`, `--conversation-cache-slots 12`. Remove `--batch 2` for 1 slot.
5. Optional: rebuild `mtp-rt` once from the Dec-7 weights (`e45bb952`) — a normal 0.2.29+ setup
   does this automatically; our tests used the old 0.2.28 runtime.
6. The current `strata-qwen4` launcher cannot do this with `VERSION=0.2.34-sycl` alone: it pins
   0.2.28, re-patches `qwen4_mtp_mode` to `"auto"` on every start, and leaves `--kv-resident` in the
   args. Until the launcher is made version-aware, switching means installing one of the example run
   configs (and editing the preset), or updating the launcher patch first.

Expected result at the newest release: single chat with named MTP is comparable to 0.2.28
(111–129 vs 116–126 tok/s, roughly equal); two slots means 128K per slot instead of 256K and about
49–53 tok/s per stream instead of 49–57 — comparable, slightly slower, with fewer cached experts
(9,055 vs 10,240). 256K with 2 slots on 0.2.34 works but drops to 8,160 expert slots and
70–104 tok/s. Long prompts inside a 0.2.34 batch slot were not tested here (only short concurrent
requests and single-slot prompts), so keep 1 slot if long prompts and batch slots matter.

## Known issues

- **0.2.28-sycl, engine 0.1.74:** `--batch 2` stalls a long prompt that resumes in a batch slot
  (observed 12.7K–13.6K tokens): `reading the prompt (batched), done up to token 4096`, then
  `verify: the GPU stopped waiting for the plan ... flag A ... window 4 ...` and the server kills
  the engine after 60 s (`issue #29`), leaving the container unhealthy with the model unloaded.
  Single-slot works (12,900-token prompt + follow-up tested). Default `PARALLEL=1` for this reason.
- **0.2.33/0.2.34-sycl on Intel:** keep `--kv-resident` out and name MTP; Auto intentionally runs
  UD builds plain, and `--kv-resident` is a known wrong-answer / slower path on this backend.
- **B70 KQP defaults are Windows-only** in 0.2.34; the Linux SYCL package is the W=8 build, so the
  Windows 16-chat/KQP numbers in the release notes do not apply here.
- `latest-sycl` image tag can lag (it was pre-`q4_lite` here); always pin `0.2.28-sycl` or
  `0.2.34-sycl` explicitly.
- The paragraph above about the upstream Auto rule (MTP slower than plain on a B70) and our Linux
  measurements disagree in direction; we report both, not a reconciled rule. Measurements above are
  what this one machine produced.


## Since 0.2.34: 0.2.37–0.2.42 and DFlash2

- 0.2.37: Qwen4-35B-A3B engine overhaul; DFlash 2 on by default; B70 (Win SYCL) `UD-Q4_K_XL`
  "324.3 tok/s peak" at 32K TG; BF16 selector on >= 16 GB cards. 0.2.38–40 mostly other models
  and fixes.
- 0.2.41: Qwen4 engine 0.1.93 everywhere; Linux B70 GGUF prompt reading +20.6–27.4%.
- 0.2.42: engine 0.1.94; native Linux x86_64 Intel Arc SYCL packages + refreshed
  `ghcr.io/niko1221/strata:0.2.42-sycl`; Qwen4 installs on Intel Arc automatically; DFlash2 pack
  (`RadixArk/Qwen4-35B-A3B-Dflash2`, pinned `e2d5734…`) is fetched by `strata drafting fetch`.
  On this Linux B70, DFlash2 with default engine flags hits a GPU verify-window fault
  (`UR_RESULT_ERROR_DEVICE_LOST`); `STRATA_VERIFY_QDEDUP=0` avoids it. Measured with that:
  142–240 tok/s decode depending on text, 4,146 tok/s prefill at 4K. See
  [dflash2-0.2.42.md](dflash2-0.2.42.md).
