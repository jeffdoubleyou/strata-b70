# Strata + Qwen4-35B-A3B on Intel Arc Pro B70 (SYCL, Docker)

Tooling and configs for serving **Qwen4-35B-A3B** (Unsloth `UD-Q4_K_XL` GGUF) on an **Intel Arc
Pro B70 32 GB** (Battlemage, `xe` driver) with [Strata](https://github.com/Niko1221/Strata) in
Docker, on its SYCL engine. Pictures (CPU reader), the MTP draft layer, 12 conversation-cache slots
and 256K context are enabled. Parallel requests (`--batch N`) are opt-in and default to 1: the
0.1.74 engine stalls long prompts in a batch slot (see Caveats).

Tested 2026-12-06/18 with:

| | |
| --- | --- |
| GPU | Intel Arc Pro B70 32 GB (30.3 GiB usable VRAM), PCI `8086:e223`, `xe` driver |
| Host | AMD Ryzen 5 5500, 61 GB RAM, Ubuntu 26.04, Docker with `/dev/dri` passthrough |
| Image | `ghcr.io/niko1221/strata:0.2.28-sycl` (engine 0.1.74, `strata-q4-lite` component) |
| Model | [Unsloth Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `UD-Q4_K_XL` + `mmproj-BF16.gguf` |
| Reader | `strata-vision` built from the same Strata source tree (`terminal/tools/vision`) |

Pin the image tag (`0.2.28-sycl`). At the time of writing `latest-sycl` still pointed at an
older release whose image had no `q4_lite` (Qwen4) SYCL engine.

## Files

| Path | What it is |
| --- | --- |
| `strata-qwen4` | The launcher: prepares missing files, starts the container, keeps the run config in sync. Install to `~/bin/strata-qwen4`. |
| `configs/run-config.json` | The run config the container's server starts from (copied from `/data/install/` of the volume; container paths only). |
| `configs/launch-preset.json` | The launcher preset (`docker-qwen4`) saved in the volume. The `api_key` there is the placeholder `test`; change it if you want a real key. |
| `configs/run-config-0.2.34-256k-1slot.json`, `configs/run-config-0.2.34-128k-2slots.json` | Example run configs for `0.2.34-sycl` that give comparable (slightly slower) speed: no `--kv-resident`, MTP named (`qwen4_mtp_mode: "on"`), 1 slot at 256K or 2 slots at 128K. |
| [`docs/versions.md`](docs/versions.md) | 0.2.28-sycl vs 0.2.31–0.2.34-sycl: what changed, why the old config is much slower on the newer engine, measurements, and the config needed to get comparable speed on the newest release. |
| `strata-qwen4-dflash` | Test launcher for the latest `0.2.42-sycl` image: separate volume `strata-data-dflash`; defaults to **vision on, 2 parallel requests (MTP + batch-mtp), 12 parked conversations with persistent SSD spill**, built-in timing check. `DRAFTING=dflash2` gives the fast single-request DFlash2 mode. |
| `configs/run-config-0.2.42-128k-2slots.json`, `configs/launch-preset-0.2.42.json` | Saved run config and preset of the 0.2.42-sycl default setup (128K, vision, 2 slots, MTP, conversation cache 12 slots / 8192 MiB / persistent spill). |
| [`docs/dflash2-0.2.42.md`](docs/dflash2-0.2.42.md) | The 324.3 tok/s figure explained (0.2.37 B70 Windows SYCL "32K TG Peak"), 0.2.42 DFlash2 setup and flags, the Linux B70 verify-window crash and the `STRATA_VERIFY_QDEDUP=0` workaround, measured numbers (142–240 decode tok/s, 4,146 prompt tok/s at 4K). |
| [`docs/0.2.42-vision-parallel.md`](docs/0.2.42-vision-parallel.md) | 0.2.42-sycl with vision, 2 parallel requests (MTP + `STRATA_BATCH_MTP=1` instead of DFlash2, which cannot batch on SYCL), conversation cache 12 slots / 8 GiB + persistent SSD spill, measurements, and what Strata does and does not store for conversation history. |
| `.gitignore` | Keeps model weights, binaries, logs and secrets out of git. |

## Quick start

1. **Model files** in a folder (`MODEL_DIR`; default `~/src/Strata-data/models/qwen4-files/UD-Q4_K_XL`):
   `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`, `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`
   (the PLE table) and `mmproj-BF16.gguf`. They may be symlinks/hard links to a Hugging Face cache.

   ```sh
   hf download unsloth/Qwen4-35B-A3B-GGUF --local-dir "$MODEL_DIR" \
     --include "UD-Q4_K_XL/*.gguf" --include "mmproj-BF16.gguf"
   ```

2. **Build the picture reader** once, from a Strata source tree (it is not in the SYCL image; a
   build older than 0.2.25 fails on this model's `qwen4` tokenizer):

   ```sh
   cmake -S terminal/tools/vision -B build-vision-q4 -G Ninja \
     -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF
   cmake --build build-vision-q4 --target strata-vision -j 8
   ```

   The launcher expects it at `~/src/Strata/build-vision-q4/bin/strata-vision`; point `VISION_BIN`
   elsewhere if needed.

3. **Install and start:**

   ```sh
   cp strata-qwen4 ~/bin/strata-qwen4 && chmod +x ~/bin/strata-qwen4
   ~/bin/strata-qwen4
   ```

The first run prepares the engine files (several minutes; needs ~27 GB free in the Docker volume)
and takes ~1–2 minutes to load the model. Later starts skip preparation and load in ~45 s.

## Use

```sh
~/bin/strata-qwen4                # start / restart (pulls the image first)
CONTEXT=512k ~/bin/strata-qwen4   # another context length
KV=q4_0 ~/bin/strata-qwen4        # int8 (default), fp16, k8v4, q4_0
CONV_SLOTS=4 ~/bin/strata-qwen4   # conversation-cache slots (default 12; engine default 4)
PARALLEL=2 ~/bin/strata-qwen4     # two batch slots, opt-in (default 1: one request at a time)
docker stop strata                # stop
docker exec -it strata strata monitor
docker exec strata strata launch --show-key --preset docker-qwen4
```

Client settings:

| Setting | Value |
| --- | --- |
| OpenAI base URL | `http://127.0.0.1:8123/v1` |
| Anthropic base URL | `http://127.0.0.1:8123` (no `/v1`) |
| API key | `test` by default — set `API_KEY=...` on the launcher |
| Model id | `qwen4-35b-a3b-ud-q4_k_xl` |

The container publishes `0.0.0.0:8123` on the host and uses the `strata-lan` bridge network
(`enable_ip_masquerade=false`): published ports work for LAN clients, while the container itself has
no outbound internet route. With the default key `test`, treat the port as LAN-trusted only; use a
long key and/or bind to localhost if that is not acceptable.

### Launcher environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `API_KEY` | `test` | Server API key (stored in the preset and the volume). |
| `PORT` | `8123` | Host port mapped to the container's 8080. |
| `VERSION` | `0.2.28-sycl` | Strata image tag. |
| `CONTEXT` | `256k` | `--max-context` **per slot** (preset and run config are kept in step). |
| `KV` | `int8` | `int8`, `fp16`, `k8v4` or `q4_0` (`fp8` is CUDA-only). |
| `CONV_SLOTS` | `12` | `--conversation-cache-slots` (engine default 4). |
| `PARALLEL` | `1` | Requests served at once via `--batch N` (1..8; 1 = one at a time). 2 is opt-in; read Caveats first. |
| `MODEL_DIR` | `~/src/Strata-data/models/qwen4-files/UD-Q4_K_XL` | Folder holding the two shards + `mmproj-BF16.gguf`. Mounted at `/models`. |
| `VISION_BIN` | `~/src/Strata/build-vision-q4/bin/strata-vision` | CPU picture reader, copied into the volume. |
| `PRESET` | `docker-qwen4` | Saved preset name in the volume. |
| `NETWORK` | `strata-lan` | Docker network (created with NAT off if missing). |
| `VOLUME` | `strata-data` | Docker volume for `/data`. |
| `SHM_SIZE` | `2g` | Shared memory for the container. |

## How it works

### The Intel Qwen4 gap

The released Terminal refuses `setup.py --backend sycl` for Qwen4-35B-A3B ("not offered on Intel
Arc cards in this release"), even though the SYCL image ships the `q4_lite` engine. The supported
Intel route in `docs/DOCKER.md` is "prepared model files": the launcher prepares them with the same
tools `setup.py` uses and lets `strata launch` adopt them (`strata_cli/launch/adopt.py`).

What `strata-qwen4` prepares once (in the `strata-data` volume unless noted):

| Prepared item | Tool | Where |
| --- | --- | --- |
| `trunk40.gguf` — 40-block trunk view | `tools/qwen4_split_gguf.py` | beside the model files |
| pack + tokenizer | `tools/iq_pack.py --compat-bf16` | volume `Strata-data/packs/qwen4-35b-a3b-ud-q4_k_xl/` |
| `expert-profile-40x256.bin` | `qwen4_family.write_uniform_profile` | beside the model files |
| MTP draft runtime (`mtp-rt`, ~0.9 GB) | `tools/mtp_fetch.py` → `mtp_pack.py --experts q8_0` → `mtp_rt.py` | volume `Strata-data/models/qwen4-35b-a3b/mtp-rt/` (fetches from HF at the pinned Qwen revision) |
| `strata-vision` picture reader | copied from the host build | volume `Strata-data/bin/strata-vision` |

### Adopted run config and the Intel extras

The adopt path writes a minimal Qwen4 run config. The launcher patches it on every start
(idempotently) with the things this card needs, and keeps the preset and config agreeing so the
launcher does not re-adopt on restart:

- `--stream-experts` — on `xe` the GPU faults on pageable host memory; the engine streams experts
  from the GGUF into the expert cache. `--vram-reserve-mib 2048`.
- MTP drafter key (`qwen4_mtp`, mode `auto`, K=3): the server adds `--mtp <rt> --spec 3 --spec-min-p 0.5`.
- `--vision` plus the run config's `vision` section (CPU reader, `gpu: false`, 8 threads).
- `--conversation-cache-slots 12`; the RAM budget stays automatic (`--conversation-cache-mib`, sized
  from free RAM at every start; 8–9 GiB on this PC).
- `--batch N` only when `PARALLEL` is above 1 (default 1). The preset's own `parallel` stays 1
  because the Terminal only offers `--parallel` for `.strata` builds and would print a misleading
  "answers one request at a time" warning; the qwen4exp engine's flag is `--batch N`.

The effective engine command line is in `configs/run-config.json` plus the server-added flags:

```
strata --serve --pack /data/Strata-data/packs/qwen4-35b-a3b-ud-q4_k_xl \
  --native /models/trunk40.gguf --native-dense-gguf /models/trunk40.gguf \
  --ple-gguf /models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --expert-profile /models/expert-profile-40x256.bin --expert-cache auto \
  --prefill 4096 --vram-reserve-mib 2048 --kv int8 --max-context 262144 \
  --kv-resident 32768 --stream-experts --vision --conversation-cache-slots 12 \
  --conversation-cache-mib <auto> \
  --mtp /data/Strata-data/models/qwen4-35b-a3b/mtp-rt --spec 3 --spec-min-p 0.5
```

### Context and parallel requests

With `PARALLEL=1` (the default) the engine runs one request at a time and has no batch slots.

With `PARALLEL=N` above 1, each batch slot gets its **own full session at `--max-context`**;
context is not divided between slots. At 256K and 2 slots, `/slots` reports `n_ctx: 262144` for
both. What grows is memory:

- VRAM: 0.77 GiB per slot session (1.54 GiB for two), taken from the expert cache; all 10,240
  experts still fit and ~4.2 GiB VRAM stays free.
- RAM: each slot's streamed K/V is pinned (~2.58 GiB per slot at 256K int8).

MTP drafts run while a single request is active; inside a 2-slot batch window the engine decodes
one token per slot per window without drafts, and a request left alone returns to the solo path
with drafts. Requests beyond `PARALLEL` wait for a free slot. **On engine 0.1.74, the batched prompt
path is not safe for long prompts** — see Caveats.

### Conversation cache

`--conversation-cache-slots 12` lets up to 12 finished conversations stay parked in RAM for reuse
on the next turn (the engine's default is 4). The memory budget is automatic; a full 256K
conversation is ~2.3 GB, so with an ~8–9 GiB budget the oldest long conversations are evicted (or
spilled to the SSD tier under `Strata-data/conversation-spill/`). Raising `CONV_SLOTS` only raises
the cap, not the RAM budget.

## Measured on this machine

Arc Pro B70 32 GB, Ryzen 5 5500, 61 GB RAM; 256K context, int8 KV, MTP on, `PARALLEL=1` unless noted.

| Test | Result |
| --- | --- |
| short reply, 60 tokens | 115.6 tok/s decode |
| 300-token prose continuation | 123.9–124.6 tok/s, drafts 150/193 and 163/214 accepted |
| 4,050-token prompt | 1,854 tok/s prefill, needle correct, 101 tok/s decode |
| 12,900-token prompt + follow-up | 2,638 tok/s prefill, needle correct; follow-up reused 12,896 cached tokens, 0.83 s wall, 107.6 tok/s decode |
| VRAM free after load | 5.8–6.0 GiB (1 slot) / 4.2 GiB (2 slots, opt-in) |
| `PARALLEL=2` (opt-in): two 150-token requests | ~49 and ~57 tok/s each, both done in 3.5 s wall (solo 1.5 s) |
| `PARALLEL=2` (opt-in): `/slots` | 2 slots, each `n_ctx: 262144`; `concurrency.serving` 2 |

Without MTP and `--stream-experts` the same 300-token reply ran at 44.5 tok/s.

Pictures: the green-square test answered "Green"; a 1024-wide screenshot took 0.5–4 s for encode +
answer (CPU reader, 8 threads, `images: true` in `/health`).

## Strata versions (0.2.28-sycl vs 0.2.31–0.2.34-sycl)

The launcher pins `0.2.28-sycl` (engine 0.1.74). Control 0.2.30+ stopped writing
`--kv-resident` on Intel (upstream gate: wrong answers from the first token and 15% slower on a B70)
and gave Intel its own Drafting Auto rule: Auto = plain + lookup (no MTP) for every Unsloth UD
build, so our old config starts plain there. With the unchanged 0.2.28 config, `0.2.34-sycl`
measured 41–47 tok/s decode against 116–125 on 0.2.28; removing `--kv-resident` gave 52–66, and
naming MTP explicitly (`qwen4_mtp_mode: "on"`, preset `"mtp": "on"`) restored 112–129 tok/s at 1
slot. Because the new engine keeps the whole K/V in VRAM per slot, 2 slots means 128K per slot
(solo 108, two concurrent ~49–53 each) to keep nearly all experts cached. `latest-sycl` was stale
(pre-`q4_lite`) at the time of testing; pin the tag.

Full release map, measurements, the required preset/run-config edits and caveats are in
[docs/versions.md](docs/versions.md); the resulting example run configs are
`configs/run-config-0.2.34-256k-1slot.json` and `configs/run-config-0.2.34-128k-2slots.json`.
The current launcher is not version-aware: `VERSION=0.2.34-sycl` alone re-applies the old tuning
(MTP auto, keeps `--kv-resident`), so use the examples/manual edits until it is.

## Newer release: 0.2.42-sycl (test launcher)

The 324.3 tok/s figure is the Arc Pro B70 (32 GB, Windows SYCL) `UD-Q4_K_XL` "32K TG Peak" row
from the Strata 0.2.37 release notes; the latest image at time of writing is `0.2.42-sycl`
(engine 0.1.94, native Linux x86_64 Intel SYCL packages). 0.2.42 installs Qwen4 on Intel by
itself. Its own volume `strata-data-dflash` and container `strata` are separate from the 0.2.28
setup.

`strata-qwen4-dflash` now defaults to **vision on, 2 parallel requests (MTP + `STRATA_BATCH_MTP=1`),
12 parked conversations in an 8 GiB RAM cache with persistent SSD spill**. MTP is fetched once on
first start (~882 MiB in `$MODEL_DIR/mtp-rt`), and the conversation cache must be enabled
explicitly on this engine (the installer writes no cache flags; engine 0.1.94 starts with parking
off). DFlash2 cannot batch on SYCL (`--draft dflash2` + `--batch` is refused), so DFlash2 is now
the opt-in single-request fast mode (`DRAFTING=dflash2` forces `PARALLEL=1`).

Measured on this Linux B70 (128K, vision on): MTP solo 132–136 tok/s; two concurrent requests with
`--batch 2` + `STRATA_BATCH_MTP=1` finish in 2.57 s wall (~79 and 66 tok/s each) versus 3.17 s
without slot drafts; a 14K-token prompt in one slot alongside a short request reads at 3,752 tok/s
without the 0.2.28 long-prompt stall. Two concurrent picture requests finished in 1.95 s (green
square "Green" in 1.08 s, dashboard screenshot described in 1.94 s). The conversation cache
restored 1,890 tokens from RAM in 27 ms, spilled 3 of 14 evicted chats to disk, adopted them
again after restart, and restored 1,359 tokens from SSD in 169 ms.

DFlash2 single-request mode still uses `RadixArk/Qwen4-35B-A3B-Dflash2` (0.79 GB fetched once by
`strata drafting fetch`; flags `--draft dflash2 --draft-model … --draft-fallback none
--mtp-draft-vocab … --spec 6 --draft-conf 0.35 --draft-tap block-input`). On this Linux B70 the
default engine path crashes on the first verify window with DFlash2 (`UR_RESULT_ERROR_DEVICE_LOST`,
xe `Engine memory CAT error` / `Faulted Address 0x130000`); the fastest workaround is
**`STRATA_VERIFY_QDEDUP=0`** (kept in the launcher for every mode). Measured with it: 142–156 tok/s
on prose, 198–211 on code, 230–240 on high-acceptance structured output, 4,146 tok/s reading a 4K
prompt — not 324 (the 0.2.42 notes' own B70 Qwen4+DFlash2 decode is 244.9 tok/s).

A second, longer-standing crash also hit this machine during agent workloads (concurrent
~11K–12.5K-token prompts every minute): the GPU faulted in prefill (`UR_RESULT_ERROR_DEVICE_LOST`,
dmesg `Faulted Address: 0x0000d...`, new Xe coredump). The Level Zero keys
`NEOReadDebugKeys=1` / `EnableRecoverablePageFaults=0` and `--stream-experts` reduced memory
pressure (RSS 21 GiB -> 2.7 GiB) but did not stop the fault. `STRATA_PROMPT_ATTN_ESIMD=0`
(disables the packed Qwen4 QSA / int8-DPAS ESIMD prompt attention path) still crashed under live
traffic. Adding **`STRATA_BMG_GGUF_DEV_I8=0`** (disables the new BMG device-grouped INT8 XMX GGUF
prompt-expert kernel) passed 60 cold long prompts including 16 at ~58.5K tokens in concurrent
pairs, plus live traffic: 129 requests, no new fault or coredump. `--stream-experts`,
`STRATA_PROMPT_ATTN_ESIMD=0` and `STRATA_BMG_GGUF_DEV_I8=0` are now launcher defaults. Evidence,
logs and measurements are in [docs/0.2.42-vision-parallel.md](docs/0.2.42-vision-parallel.md).

```sh
~/bin/strata-qwen4-dflash                       # 0.2.42: vision + 2 parallel (MTP) + 12-history cache/spill
DRAFTING=dflash2 ~/bin/strata-qwen4-dflash      # 0.2.42 DFlash2 solo mode (PARALLEL=1, vision on)
BENCH=0 ~/bin/strata-qwen4-dflash               # skip the built-in timing requests
CONV_CACHE_MIB=0 ~/bin/strata-qwen4-dflash      # turn conversation parking off
~/bin/strata-qwen4                              # back to the 0.2.28 setup
```

Details, measurements and the conversation-history notes:
[vision/parallel/cache](docs/0.2.42-vision-parallel.md) and
[DFlash2 and the Linux B70 bug](docs/dflash2-0.2.42.md).

## Caveats

- **`PARALLEL=2` stalls long prompts on engine 0.1.74 (why the default is 1).** With `--batch 2`,
  every long prompt observed here (12.7K–13.6K tokens) that was parked and then resumed in a batch
  slot hung: the engine log shows `reading the prompt (batched), done up to token 4096`, then 60 s
  with no progress, then the server kills the engine (`issue #29`). The log's last message before
  the stall is `verify: the GPU stopped waiting for the plan for its GPU share (flag A) ... window 4
  at position 13604 ... the window was discarded (50 waits ran out)`; the container went unhealthy
  with the model unloaded. It repeated six times across two runs. With `PARALLEL=1` the same
  12,900-token prompt and its follow-up complete normally (measured above). Use `PARALLEL=2` only
  if short prompts are all you send, or after verifying long prompts in a batch slot on a newer
  engine (long prompts in 0.2.34 batch slots were not tested here).
- Strata prints: "The Arc Pro B70 is a B-series Arc card. It is new to Strata and we have not tested
  it ourselves, so pictures or long answers may fail on it." Besides the `--batch 2` stall above,
  no failures were seen in the single-slot tests on this one machine.
- This workaround depends on the 0.2.28 layout: the image pin, the `q4_lite` component id, the
  adopt path, the preset/config JSON paths. Re-check after a Strata upgrade; the upstream fix would
  be to allow `--backend sycl` for Qwen4 in `setup.py`, at which point `strata launch` alone should
  work and the patch step (including vision/MTP/stream-experts/batch) can be revisited.
- The MTP runtime is fetched from Hugging Face on first preparation (the launcher's one-off
  container uses the default Docker network for that; the serving container is on `strata-lan` with
  no outbound internet). A wiped volume needs internet again for that step.
- The `strata-vision` build must match the model's `qwen4` tokenizer (0.2.25 or newer). Build it
  from the same Strata tree as the image tag when possible.
- The API key defaults to `test` so existing local clients keep working. Change `API_KEY` before
  exposing the port beyond a trusted LAN.

## Credits and licenses

- [Strata](https://github.com/Niko1221/Strata) — MIT License (Niko1221 and the Strata contributors).
- Qwen4-35B-A3B — Qwen's base model terms (see the model card of `Qwen/Qwen4-35B-A3B` at revision
  `849378c8db0d4537b7c6731738147378729d8920`).
- Unsloth `Qwen4-35B-A3B-GGUF` — the `UD-Q4_K_XL` quant used here, plus the model's
  `mmproj-BF16.gguf` picture tower.
