# Qwen4-35B-A3B + DFlash2 on the Arc Pro B70: Strata 0.2.42-sycl (Linux)

Tested 2026-12-24 on the same machine as the rest of this repo: Intel Arc Pro B70 32 GB (30.3 GiB
usable, `xe`), Ryzen 5 5500, 61 GB RAM, Ubuntu 26.04, Docker, Qwen4-35B-A3B **UD-Q4_K_XL**.
The 0.2.28-sycl setup is unchanged and stays the fallback (`strata-qwen4`); the DFlash2 test is a
separate launcher: `strata-qwen4-dflash`.

## The 324.3 tok/s figure

The screenshot's row (`UD-Q4_K_XL — Official peak TPS 324.3`) is the Intel Arc Pro B70 row from
the **Strata 0.2.37** release notes (Dec 21, 2026):

- 0.2.37: Qwen4-35B-A3B engine overhaul; DFlash 2 drafting on by default; `UD-Q4_K_XL` decode
  "hits 324.3 tok/s peak" on an **Arc Pro B70 (32 GB, Xe2 bmg-g31, Windows SYCL)** at "32K TG
  Peak"; 1,754/1,754 bit-exact lossless DFlash 2 parity across 5 models. Same note: Qwen4 defaults
  to DFlash2 `--spec 6 --draft-conf 0.35`, BF16 selector codebooks on >= 16 GB cards (#10459).
- 0.2.41 (Dec 23): Qwen4 engine 0.1.93 everywhere; Linux Intel Arc GGUF prompt reading
  +20.6% to +27.4%; Windows Arc B70 Qwen4 prompt +~9%.
- 0.2.42 (Dec 24, latest at time of writing): engine 0.1.94; **native Linux x86_64 Intel Arc SYCL
  packages** (Ubuntu 22.04+ / GLIBC 2.35+) and the refreshed Docker image
  `ghcr.io/niko1221/strata:0.2.42-sycl`; B70 Qwen4 (`Q4_K_S` + DFlash-2) 4K Prompt / Decode is
  listed as **5,504.2 / 244.9 tok/s** (Win SYCL). So 324.3 is a 0.2.37 Windows "peak" metric, not
  what 0.2.42's own table reports as steady decode; our Linux numbers below land near the 0.2.42
  figure (~230-240 tok/s on high-acceptance structured output).

## What 0.2.42 does differently (good news)

The 0.2.42-sycl image installs and starts Qwen4 on Intel Arc by itself now (the old 0.2.28
prepared-files/adopt workaround is not needed for this path). With `MODE_PATH=/models` and the
prepared `trunk40.gguf` + shard 2 + `mmproj` + profile in the model folder, it wrote:

```
strata --serve --pack /data/Strata-data/packs/qwen4-35b-a3b-ud-q4_k_xl \
  --native /models/trunk40.gguf --native-dense-gguf /models/trunk40.gguf \
  --ple-gguf /models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --expert-profile /models/expert-profile-40x256.bin --expert-cache auto \
  --prefill 4096 --vram-reserve-mib 512 --kv int8 --spec 2 \
  --max-context 131072 --kv-resident 32768
```

(no `--stream-experts`, reserve 512 MiB, `--kv-resident 32768` is written again since 0.2.37's
64/64 parity fix; the q4_lite component ships `strata` + `strata-vision`, engine 0.1.94 AOT
`bmg-g31,bmg-g21`, `verify_max_t: 128`, `kqp_fix: 1`; the engine's own B70 KQP default is on).

For DFlash2, the DRAFTING choice is enough:

```sh
strata drafting fetch --data-dir /data/Strata-data --mode dflash2 \
  --family qwen4-35b-a3b --model UD-Q4_K_XL
```

downloads **RadixArk/Qwen4-35B-A3B-Dflash2** (pinned revision `e2d573467f835d61d460885e34eb2b0fdd52f187`,
Apache-2.0; 0.79 GB safetensors, packed to `qwen4-35b-a3b-dflash2.q4_0.pack` 405,419,008 bytes,
SHA-256 `b7db0283...d0476`) into `<data>/Strata-data/dflash2/` and copies `draft_vocab.bin` beside
it (425 KB). `DRAFTING=dflash2` / `--drafting dflash2` then makes the server add:

```
--draft dflash2 --draft-model <pack> --draft-fallback none \
--mtp-draft-vocab <draft_vocab.bin> --spec 6 --draft-conf 0.35 --draft-tap block-input
```

(no MTP layer loaded; the drafter takes ~594 MiB VRAM, the draft head is 106,299 x 2048 rows /
170.3 MiB, windows up to 8 tokens). DFlash2 is one card and one request at a time: the engine
refuses `--batch` with it. No `--conversation-cache-slots 12` is written by the 0.2.42 installer
(engine default 4) unless added to the config.

## The Linux B70 bug we hit, and the workaround

With DFlash2 on 0.2.42-sycl (engine 0.1.94, Linux AOT package), the first request crashes the
GPU in the verify window:

```
strata verify: captured the 8-token window (upload no error, sync no error)
strata verify: window sync: the queue wait failed on verifier device 0 ...:
  level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)
```

dmesg at the same moment:

```
xe 0000:03:00.0: Tile0: GT0: Faulted Address: 0x0000000000130000
xe 0000:03:00.0: Tile0: GT0: Engine memory CAT error [18]: class=ccs ...
xe 0000:03:00.0: Tile0: GT0: Engine reset ... Timedout job ... in strata
```

So it is a GPU memory fault inside the verify job (not a preemption timeout): the highlight
"preempt_timeout_us / root xpu-smi monitor" hint is generic for `DEVICE_LOST`, and no monitor was
running; it also reproduced with gdm3 stopped and with/without `--stream-experts`,
`--kv-resident`, `STRATA_KQP_B70=0`, and `--spec 4`.

Which switches avoided it (all with DFlash2):

| Setting | Result |
|---|---|
| default (`STRATA_SYCL_QWEN4_VERIFY` on, `STRATA_VERIFY_QDEDUP` default on) | GPU fault / device lost at first verify window |
| `STRATA_SYCL_QWEN4_VERIFY=0` | works, slower (disables the resident Qwen4 verify kernel groups) |
| `STRATA_SYCL_QWEN4_HC=0`, `QSA=0`, `MOE_DOWN=0`, `IQ4=0` | HC/QSA still fault; **`MOE_DOWN=0` works** (disables fused router planning / resident Q8_0 shared projection / ordered combine) |
| `STRATA_LFUSE_PAIR=0`, `STRATA_SH_STREAM=0`, `STRATA_RESIDENT_PLAN_COMPACT=1` | still fault |
| **`STRATA_VERIFY_QDEDUP=0`** | **works and is the fastest workaround** (keeps the resident verify groups; only the activation-dedup pre-quantize path is off) |

So the fault is in the resident Qwen4 verify path's **activation dedup** (`STRATA_VERIFY_QDEDUP`,
default on when `qwen4_bmg::moe() && verify()`); turning it off keeps `--kv-resident`, KQP, the
resident HC/Q8/MoE projections and DFlash2 all on. The launcher sets `STRATA_VERIFY_QDEDUP=0` in the
container environment. This is worth reporting upstream (Linux x86_64 SYCL AOT package, engine
0.1.94); it is not the stock Windows path the 324.3 figure was measured on.

## Measured here (Linux, Docker, 0.2.42-sycl, UD-Q4_K_XL, 128K context)

All with the 0.2.42 installer's flags (`--kv int8 --kv-resident 32768 --expert-cache auto
--prefill 4096 --vram-reserve-mib 512 --max-context 131072`, engine 0.1.94, `--draft dflash2 ...
--spec 6 --draft-conf 0.35 --draft-tap block-input`, `STRATA_VERIFY_QDEDUP=0`). Warmed runs; the
host also runs other services (load average ~6), so numbers vary a few percent.

| Workload (300 tokens unless noted) | Decode tok/s | Drafts accepted |
|---|---:|---:|
| short reply (60 tokens) | 142-156 | 38/65 |
| 10 facts prose | 148-156 | ~192/315 |
| Python merge function | 198-211 | ~232/285 |
| JSON array of integers 1..300 (900 tokens) | 230-240 | ~731/780 |
| 4K-token prompt, then answer | 140 decode, **4,146 prompt tok/s** | 184/323 |
| 0.2.42 plain (no drafter, Auto plain) | ~103 | 0/0 |

Compare with our 0.2.28-sycl MTP setup (256K, 1 slot): short 115.6, prose 123.9-124.6, 4K prompt
1,854 tok/s prefill (earlier measurement). DFlash2 on 0.2.42 is roughly 1.2-1.9x faster on decode
depending on text predictability (high-acceptance structured output reaches ~232-240; ordinary
prose ~150), and ~2.2x faster on 4K prompt reading. It is not 324 on this Linux build; the 0.2.42
release notes' own Arc Pro B70 Qwen4+DFlash2 figure is 244.9 tok/s decode (Win SYCL, 4K prompt),
which is where our structured-output numbers sit. The 324.3 "32K TG Peak" number is from 0.2.37,
Windows SYCL, and a different measurement.

Spot checks: 17*23 answered 391; outputs coherent. DFlash2's 100% lossless parity is upstream's
claim (1,754/1,754 tests) — we did not rerun the golden suite here.

## Testing with the script

`strata-qwen4-dflash` (installed at `~/bin/strata-qwen4-dflash`) is a separate test launcher:

- image `ghcr.io/niko1221/strata:0.2.42-sycl`, container `strata`, port `8123`, key `test`
- its own Docker volume `strata-data-dflash` (the 0.2.28 volume `strata-data` is not touched);
  it copies the prepared pack/tokenizer from `strata-data` on first use, fetches the DFlash2
  drafter once when DFlash2 is selected (needs internet for that one-off container), and starts
  the server on `strata-lan` (no outbound internet).
- since 2026-12-26 the default is **vision on, 2 parallel requests with MTP + `STRATA_BATCH_MTP=1`,
  conversation cache 12 slots / 8192 MiB / persistent SSD spill** (see
  [0.2.42-vision-parallel.md](0.2.42-vision-parallel.md)). **DFlash2 is opt-in:**
  `DRAFTING=dflash2` forces `PARALLEL=1` and uses the DFlash2 settings above
  (`CONTEXT=128k`, `KV=int8`, `STRATA_VERIFY_QDEDUP=0`); vision stays on.
- first start of an empty volume runs a bootstrap on the default bridge so the 0.2.42 installer can
  prepare the config; later starts need no internet.
- the engine environment also carries `NEOReadDebugKeys=1` and `EnableRecoverablePageFaults=0`
  (the issue #2157 swap/GPU-page-fault device-loss workaround; see
  [0.2.42-vision-parallel.md](0.2.42-vision-parallel.md)).
- prints the drafter line, effective flags, `/health`, and (unless `BENCH=0`) four short
  decode-timing requests.

```sh
~/bin/strata-qwen4-dflash                       # 0.2.42 default: vision + 2 parallel (MTP) + cache
DRAFTING=dflash2 ~/bin/strata-qwen4-dflash      # start / restart the 0.2.42 DFlash2 solo server
VISION=off DRAFTING=dflash2 ~/bin/strata-qwen4-dflash   # DFlash2 text-only as measured above
BENCH=0 ~/bin/strata-qwen4-dflash               # skip the timing requests
CONTEXT=64k ~/bin/strata-qwen4-dflash           # other context
~/bin/strata-qwen4                              # back to 0.2.28 (stops this container, starts strata-data)
```

Covered by the 2026-12-26 tests (in [0.2.42-vision-parallel.md](0.2.42-vision-parallel.md)):
pictures on 0.2.42, parallel requests with MTP, conversation cache 12 slots and persistent SSD
spill. Not covered: 256K context on 0.2.42, other quant builds, DFlash2 combined with anything
that batches (the SYCL engine refuses `--batch` with DFlash2).
