# Multi-GPU mode: staged design

2026-11-14. Target machine: RTX 5060 Ti 16 GB plus RTX 4060 Ti 16 GB under WSL. The design is written so it also works for other mixed-generation NVIDIA pairs.

Revised 2026-11-30 after a review of outside multi-GPU projects (Comfy-H3-MultiStream, comfyui-mesh, Raylight) and a literature search: new verdicts in §2, the order of work at the top of §4, and Stages 6-8 for H3 speed. Sources are in §6.

## Decisions

- **Usage:** mostly single interactive images and long video jobs, so per-run time comes first. The core of the mode is placement and residency (which model lives on which card). Sampling is split across cards only where the work allows it.
- **Queues:** two ComfyUI processes (one per GPU) are acceptable. There is no cross-prompt pipelining in the executor. The benchmark runner measures the two-worker setup.
- **Reference workflows:** Qwen Image 2.1 Edit at 4 MP, MiniMax H3 image t2i, MiniMax H3 t2v.
- **Cross-card results:** work may move to the 4060 Ti automatically. Because the same seed gives a different image there, every such move logs a warning and is flagged in benchmark reports.

## 1. Starting point

### Hardware (measured in earlier sessions)

| | RTX 5060 Ti | RTX 4060 Ti |
|---|---|---|
| Architecture | Blackwell, sm_120 | Ada, sm_89 |
| Link | PCIe 3.0 x8 (CPU slot) | PCIe 3.0 x4 (chipset slot) |
| Pinned RAM to GPU | 5.8-6.0 GB/s | 2.5 GB/s |
| Native formats | bf16, fp8, int8, NVFP4, MXFP8 | bf16, fp8, int8 (NVFP4 emulated, 2-3.6x slower per layer) |
| Qwen Image 2.1, 4 MP, int8 + Sage | 4.5-4.75 s/step | 5.71 s/step |
| Klein 9B upscale, 33k tokens | 6.5 s/step (NVFP4 + Sol) | 10.8 s/step (int8 + Sol) |
| MiniMax H3 int8, 4 MP | 1.86 s/step | 2.72 s/step |

- No P2P. Card-to-card copies go through RAM at about 1.9 GB/s.
- On real models the 5060 Ti is 1.2-1.46x faster at the same format, not the 1.1x a synthetic block shows. Placement therefore uses per-workflow measurements, not one fixed speed ratio.
- Torch and nvidia-smi number the cards in opposite orders. The mode names GPUs by device name, never by bare index.
- The 4060 Ti loads weights at well under half the 5060 Ti's rate. It is a good home for models that load once and stay resident, and a poor one for models that are swapped in every run.
- The 4060 Ti's chipset link probably shares the chipset uplink with any chipset-attached NVMe. Check which M.2 slot holds the models drive.
- On 2026-11-29 the 4060 Ti's link had trained down to PCIe 3.0 x1 (both `nvidia-smi -q` and Windows `DEVPKEY_PciDevice_CurrentLinkWidth` agreed, under load). After a hardware fix it read x4 again on 2026-11-30. At idle `nvidia-smi` shows Gen1; that is power saving. Check the width before any benchmark that moves data to that card (see "Checks for every stage").
- MiniMax H3 has 50 DiT blocks with 56 heads of 128 (`comfy/ldm/minimax/model.py`), hidden size 5376.

### Your reference workflows

| Workflow | Prompt enhancer | Text encoder | Diffusion | Notes |
|---|---|---|---|---|
| Qwen Image 2.1 Edit, 4 MP | Qwen Image 2.1 PE, w4a8, 6.1 GB, through WAS Generate Text (the Qwen to Klein variant uses llama-server instead) | `qwen3vl_8b_nvfp4`, 7.5 GB, fast only on the 5060 Ti | Qwen Image 2.1 int8 with NVFP4 MLP layers, 5.8 GB (NVFP4 layers native only on the 5060 Ti) | 8 steps, CFG 1 |
| H3 image t2i | Same PE through Generate Text | `qwen3vl_32b_minimax_h3_nvfp4_awq`, 15.7 GB, fast only on the 5060 Ti | `minimax_h3_image_pruned_int8_convrot`, 21 GB, partly streamed | 6 steps, CFG 1 |
| H3 t2v | Same PE through WAS Generate Text | Same NVFP4 TE | `minimax_h3_fl2va_pruned_int8_convrot`, 21 GB, partly streamed | 73 frames at 1344x768, 4 steps, plus audio VAE |

On one 16 GB card the stages evict each other (PE → TE → DiT → VAE). The two workflows also pose different problems:
- **Qwen:** everything is small. PE plus TE (13.6 GB) could stay resident on the 4060 Ti, and the DiT plus VAE on the 5060 Ti, so nothing would be swapped. The cost is running the NVFP4 TE emulated on the 4060 Ti for one encode per run.
- **H3:** the TE alone nearly fills a card and the DiT does not fit at all, so some model is reloaded on every run. The question is which one, and over which link. In earlier H3 runs the sampler was about 15% of a 60-100 s run, a prompt enhancer with thinking on took about 60 s of a 92 s run, and H3 "sampling including load" was 21-23 s against about 11 s of step compute. The biggest wins are fewer swaps and the right card for each model. Splitting one image's sampling comes second.

### What the fork already has

- `--default-device` and `--cuda-device` control which GPUs are visible and which is the default.
- Select Model / CLIP / VAE Device nodes (`comfy_extras/nodes_multigpu.py`) move a component to `gpu:N`. They reload it there through the loader's `cached_patcher_init` and pick a supported compute dtype per device.
- MultiGPU CFG Split clones the model onto the other GPU and splits **conds** across devices with one thread per GPU (`comfy/multigpu.py`, `_calc_cond_batch_multigpu` in `comfy/samplers.py`). At CFG 1 there is one cond, so it gives nothing.
- `load_balance_devices()` and the MultiGPU Options node (relative speed) exist but are unused: the node is unregistered and the scheduler ignores speed.
- Dynamic VRAM (comfy-aimdo) already initializes every visible device.
- Loaders already accept `model_options["load_device"]` (`comfy/sd.py`), so placement can be chosen at load time without a reload.
- Generate Text (`TextGenerateV2`) has a `system_prompt` input, and Preview as Text returns text through the API, so the LLM advisor can run on core nodes.
- `evaluate_context_windows()` in `comfy/context_windows.py` already takes unused `device` and `first_device` parameters, a sign that someone upstream planned to run context windows on multiple GPUs.

Missing: batch and context-window splitting, automatic placement, thread safety in model management (`current_loaded_models` has no lock), and any device awareness in the executor.

## 2. Feasibility verdicts

| Idea | Verdict | Reason |
|---|---|---|
| Placement: PE, TE, VAE on the 4060 Ti, diffusion model on the 5060 Ti | **Yes, Stage 2** | Stops swaps on the 5060 Ti. The Select nodes can already do it per workflow, but there is no mode or plan. |
| Second GPU instead of a swap | **Yes, Stage 3** | Depends on the workload (worked examples in Stage 3), so it needs a cost model. |
| Batch split (batch ≥ 2) | **Yes, Stage 4** | Speedup is about 2/r, where r is the 4060 Ti/5060 Ti step-time ratio: Qwen ~1.6x, H3 ~1.37x. A second candidate image costs about 25-45% more time instead of 100%. |
| Context-window split (long video) | **Yes, Stage 4** | Windows are independent within a step and currently run one after another. Only applies to videos long enough to use Context Windows; your 73-frame H3 video runs as a single window. |
| CFG split | **Exists** | For CFG > 1 workflows only. |
| Tiled VAE decode across both GPUs | **Reuse upstream, Stage 5** | Worth it only if video decode is a large share of a run (it is at 25 s: about a third). Upstream PR #18032 (open, 2026-11-27) adds multi-GPU H3 temporal-chunk decode with a parity test; test it rather than build our own. |
| Tiled low-denoise refine/upscale | **Maybe, Stage 5** | Full-generation tiling duplicated subjects (2026-11-05). At low denoise the layout is already fixed. |
| Model prefetch while the other card runs PE/TE | **Maybe, Stage 5** | Helps cold loads only. Once Stage 2 keeps models resident, there is little left to hide. |
| Two workers for queues | **Yes, no code** | Measured 1.80x on Krea 2 when each worker takes the next job when it is free. |
| Parallel branches within one prompt ("lanes") | **Not planned** | Your workflows are single chains. It is a large executor change that upstream merges would keep conflicting with. |
| Cross-prompt pipelining | **Not planned** | Queues are rare and two workers cover them. |
| Layer (pipeline) split for models > 16 GB | **Marginal** | No speedup at batch 1. It only removes weight streaming, which already mostly overlaps compute on the 5060 Ti, and half the layers would run on the slower card. |
| Tensor or sequence parallel (Ulysses) | **No for images and short clips; measure for long dense clips, Stage 7** | The 2026-11-14 estimate (about 100 MB per block, 3 s per step) holds for a 4 MP image. Long clips differ: attention grows with the square of the tokens while the exchange grows linearly. Comfy-H3-MultiStream measured 1.33x at 192 frames and 1.70x at 243 frames (75,794 tokens) on 2x RTX 5060 Ti, PCIe 3.0 x8 each, moving about 67 GB per step at 192 frames. Scaled to the 4060 Ti's 2.5 GB/s link and r ≈ 1.4, the estimate is about break-even to 1.15x at about 40k tokens and slower on the 73-frame clip. |
| DistriFusion / PipeFusion (stale-activation patch or pipeline parallel) | **No** | They need warm-up steps; the authors say DistriFusion may fail at extremely few steps and PipeFusion is less effective for few-step models. Tested at 20-50 steps. |
| AsyncDiff (stage split, each stage uses the previous step's input) | **Unlikely, gate first, Stage 8** | One crossing per stage per step suits a slow link, but every published result uses 25-100 steps, and its speedup falls as steps drop. No few-step or distilled test exists. A cheap probe decides. |
| Step-parallel sampling (ParaDiGMS) | **No** | Spends 2-3x the compute to save time with many GPUs. Two GPUs and 4-8 step schedules gain nothing. |
| 4-bit DiT resident on the 5060 Ti | **Yes, test first, Stage 6** | The pruned int8 file (21 GB) streams on a 16 GB card. Public pruned NVFP4 files are 12.5 GB. Gain comes from less streaming, not FP4 math: where both formats fit in VRAM, NVFP4 measured only 5-12% faster than int8 ConvRot, and attention is about 70% of an H3 step. NVFP4 is native on the 5060 Ti only. |
| Step caching (TeaCache, MagCache, EasyCache) at 4-8 steps | **Small or none** | Adjacent steps differ most in short distilled schedules. Community guides put the start of a gain at about 7-10 steps. The Stage 8 probe measures it for H3. |
| NVENC-compressed transfers (comfyui-mesh) | **No** | The codec round trip is about 95 ms per 25 MB (about 0.26 GB/s), slower than either PCIe link. comfyui-mesh is also a sequential layer split with no H3 support. |
| Raylight (Ray + xDiT Ulysses / FSDP) | **No for one render** | Same Ulysses split over NCCL, measured 1.45x slower than one GPU on 2x 5060 Ti at 192 frames (MultiStream docs, older Raylight). Its data-parallel mode duplicates the two-worker queue. Its installer replaces NCCL and pins older torch, so never install it into the live venv. |
| Using 4060 Ti VRAM as weight storage for the 5060 Ti | **No** | 4060 Ti → 5060 Ti runs at 1.9 GB/s through RAM, while pinned RAM → 5060 Ti runs at 5.8 GB/s. |

## 3. Design rules

- Opt-in with `--multigpu`. With it off, behavior matches upstream.
- GPUs are named by device name (unique substring allowed) in plan files, logs and reports.
- Capability first: a model goes only to devices that run its weight formats natively (for example NVFP4 only on sm_120), unless the plan forces otherwise.
- Keep models resident and move the small data (latents, conditioning), not the weights.
- Running a diffusion model, or any batch items, on a card other than the primary logs one warning per model per session, for example: `Sampling MiniMaxH3 on RTX 4060 Ti: the same seed gives a different image than on RTX 5060 Ti.`
- Most new code lives in `comfy/multigpu.py` and `comfy_extras/nodes_multigpu.py`, with small hooks in shared files, so upstream merges stay cheap. `execution.py` is not touched.
- Every stage can be switched off and is measured with the Stage 1 runner before and after.
- No network code. The runner talks only to the local server, and an outside LLM is used through an exported file.

## 4. Stages

### Order of work (2026-11-30)

Cheapest first, and measure before building. Steps 1-3 need no code, but each needs a GPU (ask first) and steps 2-3 need both servers stopped.

1. **Stage 6.0**, NVFP4 on the 5060 Ti: profile the int8 run, then try a public pruned NVFP4 file.
2. **Stage 8.0**, step-similarity probe: one hook script on one GPU. It decides Stage 8, step caching, and residual compression in Stage 7.
3. **Stage 7.0**, stock Comfy-H3-MultiStream on a long dense clip in a separate test server, compared with the best single-GPU setup from step 1.
4. **Stage 5**, VAE decode: test upstream PR #18032 on a 25 s clip.
5. **Stage 4b**, then **4a**: context-window split, then batch split.
6. **Stage 7.1**: MultiStream changes, only if Stage 7.0 passes its gate.
7. **Stage 8.1**: AsyncDiff simulation, only if Stage 8.0 passes its gate.

Stages 2 and 3 (placement) stay parked: Stage 1 found placement changes run time by less than the enhancer's noise.

### Stage 1: Benchmark runner and advisor export (no core changes)

**Goal:** measure the three reference workflows under different placements, using the nodes that already exist, before building anything else.

- `script_examples/multigpu_benchmark.py <workflow>`, where the workflow is an API-format `.json` or a `.png`/video saved by ComfyUI (they carry the prompt). Uses aiohttp, which is already a dependency, against `127.0.0.1`. The server must see both GPUs: launch it with `--default-device 1`, not `--cuda-device 1`. `--list` shows the GPUs, loaders and variants without running anything.
- **Variants** are made by rewriting the API graph: Select Model / CLIP / VAE Device is inserted after each loader (any node that loads a model file and outputs a MODEL, CLIP or VAE), including loaders inside subgraphs. The default sweep:
  - baseline: everything on the primary, as today;
  - each text encoder on its own on the other GPU (the PE loads through CLIPLoader, so it counts as one);
  - all text encoders on the other GPU;
  - all VAEs on the other GPU;
  - text encoders and VAEs on the other GPU;
  - diffusion model on the other GPU, to measure r for this workflow.

  `--variant "clip:*PE*=gpu:1,vae:*=gpu:1"` (repeatable, glob patterns over loader names) runs explicit placements instead. The llama-server enhancer is an outside process and cannot be moved per run.
- **Runs:** `/free` (unload models and clear the cache), 1 cold run, then N warm runs. Run k sets every seed input to the workflow's seed + k, so whatever depends on a seed re-runs while loaders stay cached, and run k of every variant is directly comparable. In the H3 workflows the enhancer's seed is linked to the seed node, so warm runs cover PE → TE → sampler → VAE. `--set NODE.INPUT=VALUE` changes inputs first, for example fewer steps for a long video job; placement costs do not depend on the step count.
- **Measurements:** start and end of each node from `progress_state` websocket events; prompt total; peak VRAM per GPU from polling `/system_stats`; output file paths for side-by-side comparison. Variants that sample on the 4060 Ti carry the cross-card note.
- **Two-worker mode:** `--servers 127.0.0.1:8191,127.0.0.1:8192 --jobs K` runs K jobs on the first server alone, then K jobs across all servers, each server taking the next job when it is free. Start one single-GPU instance per card (`--cuda-device 1` is the 5060 Ti, `--cuda-device 0` the 4060 Ti) with separate output directories. It reports wall time, the median job time per server, and the long-queue rate from those medians.
- **Output:** `output/multigpu_bench/<name>-<time>/` with `report.json`, `report.md` (ranked table with speedup over baseline) and `advisor_prompt.md` (system prompt, hardware profile, results and plan schema, ready to paste into any LLM). The reports are rewritten after every variant, so a stopped sweep still leaves one. `--notes` adds hardware facts the server cannot report, such as PCIe links.
- **Local LLM:** `--advisor <clip file> --advisor-type <type>` sends a small graph to the server (CLIPLoader → Generate Text with `system_prompt` → Preview as Text) and saves the reply. No new nodes are needed. Passing a report directory instead of a workflow asks again without re-running the benchmark.
- The runner ranks variants itself. The LLM is optional: it explains trade-offs and suggests combinations that were not measured.

**Test:** baseline all three workflows. Warm-run spread should be below 5%. Check that the GPU names in the report match the actual cards.
**Size:** one new script and no changes to core files.

**Status:** built and tested, except that the advisor's no-speculation rule is untested. Not yet run: Qwen Image 2.1 Edit and H3 image t2i (no saved output with an embedded prompt was found), and the H3 sweep with `--runs 3`.

#### Results

- **Krea 2 T2I + 2x iterative upscale, 1 warm run (2026-11-14):** baseline 84.3 s warm, 161 s cold. Text encoder and VAE on the 4060 Ti: 82.5 s warm, 140 s cold. The 4060 Ti peaked at 3.7 GiB, which confirms the move.
- **H3 t2v at 8 steps (`--set 160.value=8`), re-run with the Select CLIP Device fix (2026-11-18):** `user/default/workflows/video_minimax_h3_t2v.json`, converted to API format by hand. Each run is about 51 s of TE encode, sampler and decode, plus the PE, which took 21-58 s depending on output length. With 3 warm runs, the time outside the PE was the same for every placement: baseline 51.0 s, H3 TE + VAEs on the 4060 Ti 51.2 s, both text encoders on the 4060 Ti 51.9 s. The sampler took 38-42 s and the TE encode 5-7 s in all three. The H3 TE on the 4060 Ti is no longer slower: the old 9 → 22 s was the bug. The PE is about 6 s slower on the 4060 Ti (43 vs 37 s with the same seeds). The first warm run after moving a text encoder to the 4060 Ti costs about 25 s more (sampler ~51 s, TE ~14 s); later runs don't. **Conclusion:** no placement beats everything on the 5060 Ti for this workflow. The DiT stays mostly resident either way. The diffusion model on the 4060 Ti was not re-run (the bug did not affect it; r ≈ 1.38 on 2026-11-14).
- **Qwen Image 2.1 Edit 4 MP (2026-11-18):** the workflow from the user's last 8189 run (API prompt taken from `/history`): int8 + NVFP4 gate_up DiT, `qwen3vl_8b_nvfp4` TE, w4a8 PE with thinking on, 8 steps, CFG 1. 3 warm runs per variant. Time outside the PE was the same for the baseline (47.0 s), the PE on the 4060 Ti (46.7 s), the TE on the 4060 Ti (47.7 s), both text encoders there (48.2 s) and the VAE there (47.9 s). The sampler took 26.3-26.8 s in every one of them, so nothing was being evicted to begin with. The NVFP4 TE encode took 15.6 s on the 4060 Ti vs 14.9 s on the 5060 Ti, despite running emulated. The PE took 33-58 s depending on output length. Text encoders + VAE on the 4060 Ti (58.7 s) and a second baseline run last (54.2 s) were slower because of a `/free` race, since fixed (below); with the fix, a baseline after that variant matches the first one (85.5 vs 84.4 s warm). **Conclusion:** no placement beats everything on the 5060 Ti for this workflow either.
- **Stage 1 summary:** on all three measured workflows (Krea 2, H3 t2v, Qwen Edit), placement changes per-run time by less than the PE's run-to-run noise. Dynamic VRAM already keeps the DiT resident enough that moving the other models saves nothing. The one large win is two workers for queues (1.80x). Before building Stage 2, decide whether a placement mode is still worth it. Select nodes keep a second RAM copy of each moved model, so the RAM pressure cache often drops their outputs and the next run reloads them.
- **Run order:** the first variant's cold run includes reading the files from disk (180 s vs 103-159 s for later cold runs), because `/free` does not clear the OS page cache. Compare warm runs only. The 9 GiB "left over" on the 4060 Ti after some variants was a `/free` race: when `/free` arrived while the worker was finishing a prompt, `set_flag`'s notify was lost and the unload waited until after the next prompt. `PromptQueue.get` now returns for pending flags before waiting (2026-11-18), and the runner waits until every GPU is back near its idle VRAM.
- **Noise:** PE time varied 13-48 s on the same GPU because MTP "auto" makes the output length vary. Use `--runs 3` and compare the node table.
- **Two workers, Krea 2 (2026-11-16):** 5 jobs on the 5060 Ti alone took 395 s (median 78 s per job). 5 jobs across both servers, each taking the next job when free, took 220 s: **1.80x**, or about 1.89x for a long queue. While both ran, the median job took 72 s on the 5060 Ti and 97 s on the 4060 Ti; an earlier run measured 127 s on the 4060 Ti, so r on this workflow is somewhere between 1.3 and 1.6. Round-robin dispatch of 4 jobs gave only 1.33x, because the slower card set the wall time.

#### Fixed: text encoders on the second GPU ran the old model (2026-11-18)

Text generation on the non-default GPU through Select CLIP Device crashed in `cuMemcpyHtoDAsync` (`Unable to access operand ... in the specified context`) or stalled at 60-90 s per token. Cause: the node replaced `clip.patcher` with a deepclone loaded on the new device but left `clip.cond_stage_model` pointing at the original model, which `CLIP.encode` and `CLIP.generate` run. The node now points `cond_stage_model` at the clone's model, as Select VAE Device already did.

- Qwen3.5 PE w4a8 on the 4060 Ti, 64 tokens warm: 125 s before, 3.2 s after (2.0 s on the 5060 Ti; 2.2 s when loaded directly on `cuda:1`).
- PE (128 tokens) plus Krea TE encode, `--runs 3`: baseline 3.0 s; PE on the 4060 Ti 4.9 s (generate 2.4 → 4.0 s); Krea TE on the 4060 Ti 4.3 s; both 6.5 s.
- Every earlier text-encoder-on-the-4060-Ti result ran the stale model. H3 has been re-measured (above); the Krea TE + VAE variant has not.

### Stage 2: `--multigpu` and a placement plan

**Goal:** both GPUs always available, with every component placed by a plan instead of per-workflow Select nodes.

- `--multigpu` in `comfy/cli_args.py`. It needs both GPUs visible (`--default-device 1`).
- Plan file at `user/default/multigpu.json` (format in §5). `main.py` reads it and passes a plain dict to `comfy.multigpu`, so the app-level file handling stays out of `comfy/`.
- Default plan when no file exists: diffusion → primary, text encoders (which includes the PE, since it loads through CLIPLoader) and CLIP vision → aux, VAE → primary. Stage 1 results replace this default.
- Hooks: in multigpu mode, the default `load_device` in the `comfy/sd.py` loaders comes from `comfy.multigpu` by role and file name. `text_encoder_device()` and `vae_device()` follow the plan. Offload stays on CPU. Select nodes still override per workflow.
- The cross-card warning from §3 is added here.
- Device combo tooltips show the mapping (`gpu:0 = RTX 5060 Ti, gpu:1 = RTX 4060 Ti`). The saved values stay `gpu:N`, so existing workflows keep working.
- llama-server (Qwen to Klein workflow): in this mode it inherits both GPUs and by default spreads layers across them, adding card-to-card traffic for every token. Pin it to one card: llama.cpp reads `LLAMA_ARG_*` env vars for most flags (to verify for `--device`), or add a one-line device option to the third-party enhancer node.

**Test:** all three workflows against the Stage 1 baseline. The log should show no PE or TE load on the 5060 Ti, and the diffusion model's resident part should not be evicted between runs. A TE on the other card can change embeddings slightly, so check images side by side.
**Size:** small. Touches `cli_args.py`, `main.py`, `comfy/multigpu.py`, a few lines in `sd.py` and `model_management.py`, and the node tooltips.

### Stage 3: Capability-aware automatic placement and residency

**Goal:** choose devices automatically, including "use the 4060 Ti instead of swapping on the 5060 Ti" and the reverse.

- **Device profile at startup:** name, UUID, compute capability, VRAM, native formats (from the existing `supports_*_compute` functions), and measured pinned upload bandwidth (about 0.2 s to measure).
- **Model descriptor at load time:** role, file, size, and weight formats from quant metadata.
- **Step-time history** per (model, device, resolution bucket), imported from benchmark reports and updated after each sampler run. The app layer saves it as JSON in the user directory.
- **Decision** among devices with native support: `cost = time to load the non-resident bytes over that card's link + estimated compute + time to reload anything it would evict that was used in the last run`. Pick the lowest cost and log one short line with the numbers.
- **Worked examples:**
  - Qwen Edit → Klein upscale, 4 Klein steps: on the 5060 Ti (NVFP4 + Sol) 26 s, on the 4060 Ti (int8 + Sol) 43 s. Even if the 5060 Ti has to swap Qwen and Klein, a swap of these 6-8 GB files costs about 1-1.5 s each way, so the 5060 Ti wins by over 10 s.
  - H3 TE (NVFP4, 15.7 GB): on the 4060 Ti it runs emulated, and it cannot stay resident there alongside the PE, so one of them crosses the x4 link every run (15.7 GB ≈ 6 s). On the 5060 Ti it pushes out part of the DiT, which streams back at about 5.8 GB/s (≈ 2.7 s). The likely answer is TE on the 5060 Ti and PE on the 4060 Ti, but Stage 1 numbers decide.
- The decision is made at load time. A model is moved to the other card later only when the estimated saving exceeds the cost of reloading it there.

**Test:** the three workflows plus Qwen Edit → Klein, and a session that alternates H3 and Qwen runs, against the Stage 2 static plan.
**Size:** medium, mostly in `comfy/multigpu.py`, called from the Stage 2 hooks.

### Stage 4: Splitting sampling where the work allows it

Both parts reuse the existing per-GPU threads and model clones from MultiGPU CFG Split. The existing node keeps its id and gets the display name "MultiGPU Work Split". Under `--multigpu`, Stage 3 applies it automatically when a second copy fits.

**Upstream status (checked 2026-11-30).** The work-unit system (PR #7063, merged 2026-05-26) is what MultiGPU CFG Split runs on; its work unit is a conditioning, so it does nothing at CFG 1. H3 context windows (PR #17425, merged 2026-10-30) still run one window at a time, and no upstream PR splits windows or batches across GPUs, so 4a and 4b duplicate nothing. Check whether `_calc_cond_batch_multigpu` applies `relative_speed` or divides evenly before relying on it. For three or more windows per step, a pull queue (each GPU takes the next window when free, as PR #18031 does for VAE tiles) balances an unequal pair without a speed ratio.

**Interaction with Stage 6.** NVFP4 runs only on the 5060 Ti, so a window split would put NVFP4 windows and int8 windows in the same video. Either run int8 on both cards for a split, or add a seam test (frame sheets around each window start) for the mixed case. RAM: a 12.5 GB NVFP4 copy plus a 21 GB int8 copy, under WSL's ~40% pinned limit.

**4a. Batch split (batch ≥ 2).** In `_calc_cond_batch_multigpu`, when there are fewer work units than devices and the cond batch is > 1, split along dim 0: `input_x`, `mult`, and the batch-aligned conditioning tensors. Add a batch-narrowing helper to `comfy/conds.py` for the cond types that repeat to batch size. List-type conds such as reference latents need checking per model. Weight the split with the existing `load_balance_devices()`, using speeds from the plan or benchmark history. Expected at batch 2: Qwen ~1.6x (int8 file), H3 ~1.37x. Your current Qwen file has NVFP4 MLP layers that the 4060 Ti emulates, so for that file Stage 3 decides whether a split still pays.

**4b. Context-window split (long video).** `IndexListContextHandler.execute()` evaluates windows one by one. Hand each GPU a share of the windows per step, weighted by speed, with its own copy of `transformer_options` (it currently writes `context_window` into a shared dict). Then combine the results on the main thread in window order, so output does not depend on thread timing. Expected ≈ 2/r for an even window count, about 1.37x at H3's ratio. Check upstream first, given the unused `device` parameters.

**Long H3 video measurements (2026-11-18), single GPU (5060 Ti).** `video_minimax_h3_t2v.json` as text-to-video with a neutral prompt, 4-step turbo LoRA (v1.3, strength 1.0), 0.25 MP (448x576), Spectrum off. H3's trained range is 124-362 frames (5-15 s). Context windows use the existing MiniMax H3 Context Windows node (upstream #17425); upstream has no multi-GPU window work.

| Length | Sampler | VAE decode | CreateVideo | Notes |
|---|---|---|---|---|
| 5 s | 28.1 s | 5.1 s | 9.1 s | |
| 10 s | 51.0 s | 4.1 s | 4.8 s | |
| 15 s | 81.8 s | 7.2 s | 15.5 s | clean: same person and clothes throughout |
| 25 s, single pass | 166.2 s | 38.8 s | 58.4 s | consistent identity, but smeared, melting clothing in many frames |
| 25 s, windows 243 / overlap 39 (3 windows) | 161.8 s | 26.7 s | 72.0 s | sharp, but clothing changes at the window starts (dark trousers → jeans near 10 s) |

- Sampler time grows about linearly with length (5.1-6.6 s per second of video). With sparse attention at 0.25 MP, windows save no time over a single pass; their value is quality past 15 s.
- Audio is continuous across window starts (no dropouts in the loudness trace); speech quality not yet judged.
- At 25 s, VAE decode plus CreateVideo take 85-100 s, about a third of the run. That is a single-GPU target worth checking before splitting windows.
- Window split estimate: 3 windows per step split 2 + 1 (the 4060 Ti takes one) gives step time 2w instead of 3w, about 1.5x on the sampler only. It needs a second 21 GB DiT copy in RAM, and WSL can pin only ~40% of RAM.

**Window drift (2026-11-30).** Same setup, 25 s, seeds 7 and 11, judged on one-frame-per-second sheets. ref2va used MiniMax H3 Reference To Video with one reference image (a full-body frame from the fl2va seed 7 run) and `<Picture 1>` in the prompt; the 4-step turbo LoRA (trained on fl2va) works on ref2va.

| Model | Windows (frames / overlap) | Seed 7 | Seed 11 |
|---|---|---|---|
| fl2va, text only | 243 / 39 | trousers turn to jeans at ~10 s, coat lengthens at ~19 s | consistent (selfie close-up) |
| fl2va, text only | 362 / 124 | trousers turn to jeans at ~13 s | hood and beanie gone at ~11 s |
| ref2va + reference | 243 / 39 | consistent throughout | consistent throughout |
| ref2va + reference | 362 / 124 | consistent, white shoes appear at ~20 s | consistent identity, coat smears from ~5 s |

- Drift is attributes the prompt leaves open changing where a new window takes over. Longer windows only move it. The seams themselves blend smoothly: no frame-to-frame jump above 2.7x the median, none at a window edge.
- Reference images are passed to every window (`_window_payload` crops only keyframes), so ref2va plus a reference anchors identity with no code change. First/last-frame guides on fl2va reach only the windows they fall in.
- Use ref2va with a character reference and 243 / 39 windows (MiniMax H3 Context Windows, pyramid, FreeNoise on). The reference holds only what it shows (shoes it did not show still changed), so it or the prompt must cover whatever should stay fixed.
- Limits: the reference showed the same scene the prompt describes, and both ref2va seeds came out nearly the same shot, so this is closer to one sample per setting. Untested: ref2va without a reference, audio across seams, and the real workflow (character LoRA, 50-step base, 2560x1440 refine).
- Character-only reference (2026-11-30): a head-and-shoulders crop of another generated woman on a grey canvas, with the prompt moved to a rainy city street at night, 243 / 39 windows, seeds 7 and 11. The scene followed the prompt (no beach carried over) and the woman, hair and coat stayed the same for all 25 s in both seeds; seed 7 dims between ~10 and 16 s (lighting, not clothing). So the reference anchors identity without fixing the shot.
- Sampler time was 1:55-2:10 per warm run for every configuration. The first run after server start spent ~16 min in its first sampling step; cause not identified (the first ref2va run, also a fresh 21 GB file, was normal).

**Test:** Qwen and H3 at batch 2 and 4; a long H3 video with Context Windows. Work done on the primary must be bit-identical to single-GPU output. Also check VRAM and RAM with two model copies, interrupt during a split, and the patch nodes (Spectrum, BlockSparseAttention, Qwen cache, RulZ sparse) on the cloned model.
**Size:** medium, in `samplers.py`, `conds.py`, `context_windows.py` and `multigpu.py`.

### Stage 5: Experiments, each gated by Stage 1-4 data

- **VAE decode across both GPUs** for video: at 25 s, decode plus CreateVideo take 85-100 s, about a third of the run, so this now qualifies. Do not build our own: upstream PRs #18031 (MultiGPUVAE node, tiled decode with a pull queue) and #18032 (H3 temporal-chunk decode, sequential overlap blend, parity max_diff 0.0) were both open on 2026-11-30 with no timings. Cherry-pick #18032 into a test branch and time a 25 s ref2va decode on both GPUs against one. Comfy-H3-MultiStream's split decode measured 19.3 → 12.3 s for 90 frames on two equal cards, and saved about 8% of a 243-frame job on three. Measure CreateVideo separately: it is not GPU work.
- **Model prefetch:** warm the diffusion model on the 5060 Ti while PE/TE run on the 4060 Ti. Needs a model-management lock, and a check that aimdo can fill VRAM outside a forward pass. Build only if cold-load time is still more than about 10% of a run after Stage 3.
- **Tiled low-denoise refine/upscale:** a helper node that builds overlapping, feathered area conds for the existing scheduler, for a Klein upscale at denoise 0.2-0.4. Use ConditioningSetArea, not ...Percentage, which crashes on 3D latents.
- **Layer split** for models above 16 GB: only if streaming stalls take more than about 20% of a step on the 5060 Ti.

### Stage 6: 4-bit H3 DiT resident on the 5060 Ti

**Goal:** stop streaming the DiT every step on the 5060 Ti by using a 4-bit file that mostly fits in 16 GB, with quality checked against int8.

**6.0 Measure first (no code).**
- Profile the current int8 run on the 5060 Ti: sampler s/step, and how much of each step waits on weight streaming (aimdo logs, PCIe RX throughput during sampling, or a step with weights forced resident on a short clip). This gives the most that ending streaming can save before anything is downloaded. Rough ceiling from earlier numbers: the 73-frame t2v runs about 5 s/step; if about 8 GB streams per step at 5.8 GB/s and does not overlap, ending that saves up to about 1.4 s/step (≈ 25%); with the overlap dynamic VRAM already gets, less.
- Then download one public pruned NVFP4 file (ask first: 12.5 GB). `lilcheaty/MiniMax-H3-NVFP4` has `minimax_h3_fl2va_pruned_nvfp4.safetensors` and `minimax_h3_ref2va_pruned_nvfp4.safetensors` (12,528,636,800 bytes each), quantized in one pass from bf16 with no calibration (qkv, out_proj, fc1, fc2 of all 50 blocks in NVFP4; AdaLN, norms and embedders kept). `coolthor/MiniMax-H3-pruned-NVFP4` is a second source.
- Check the file uses the same pruned layout (AdaLN lookup table) the turbo LoRA expects, and whether a runtime LoRA on NVFP4 weights falls back to a slower path.
- Run with the runner, `--runs 3`: H3 t2v 73 frames 1344x768, H3 image 4 MP, and a 25 s ref2va with 243 / 39 windows. Record s/step, peak VRAM, and bytes still streamed. A similar 12.8 GB file (pottokao FastH3) peaked at 13.7 GB on a 16 GB card at 480p and did not fit at 768p, so expect some streaming at 1344x768.
- **Quality:** fixed seeds, frame sheets side by side with int8, plus PSNR/SSIM against the int8 render (a consistency measure, not ground truth). Listen to the audio. No public H3 4-bit file has a quality benchmark; PulseQuant measured simulated W4A4 H3 at only 12.6-14.2 dB PSNR against bf16, so judge by eye.

**Gate:** keep NVFP4 if it is at least 10% faster per run on the 73-frame clip and passes the side-by-side check.

**6.1 Own conversion, only if the public files are double-lossy or fail quality.** Convert from the pruned bf16 checkpoint (about 40 GB download, ask first), not from the int8 file. comfy-kitchen's NVFP4 layout quantizes in seconds without calibration. Recipes to compare: all four linears per block in NVFP4, or NVFP4 only in the MLPs of blocks 2-46 with int8 qkv/out (the rockerBOO recipe).

**6.2 SVDQuant / W4A4, only if 6.0 shows FP4 math would matter.** Official Nunchaku supports image models only. The closest H3 build is pottokao's FastH3 (rotated NVFP4 W4A4, 4-step distilled), at about 5.7 s/step at 480p on a 16 GB 5070 Ti. A community calibration found text and audio rows (1.4% of tokens) take up to 12.7x more error when calibrated on video rows only. Treat as research.

**Consequences:** the 4060 Ti cannot run NVFP4 natively (2-3.6x slower per layer emulated). From here on, the "best single-GPU setup" every multi-GPU stage is compared with is NVFP4 on the 5060 Ti if 6.0 passes. A resident file on the 4060 Ti would be int8 or W4A8; int4 gives residency but no compute gain.
**Test:** as 6.0. **Size:** no code for 6.0 and 6.1 beyond a conversion script.

### Stage 7: Sequence split with Comfy-H3-MultiStream (long dense clips only)

**Goal:** find out whether splitting one long render across both cards beats the best single-GPU setup, and improve it only if it is close.

**7.0 Stock pack, measured (no code).**
- Install `martonsagi/Comfy-H3-MultiStream` (GPL-3.0) only into a separate test server's `--base-directory` with both GPUs visible, never into the live `custom_nodes`. Stop both servers first. Bypass `h3-optimizations`, whose wrappers and object patches will likely conflict.
- Workloads: 243 frames 1344x768 dense, 8 steps (MultiStream's reference job), and 25 s at 0.25 MP with sparse attention.
- Variants: single GPU without the pack (int8, and NVFP4 if Stage 6 passed); split with `shares 1,0.7`, `exchange host`, `exchange_chunks 8`; the same with `vram_block_cache` (needs `dynamic_vram` off) to stop the 4060 Ti re-copying weights each step; the same with `sparse_attention`. Record the per-rank exchange time from the step log line.
- Set the weight caches' `cache_ram_reserve_gb`: they pin with `cudaHostRegister` outside ComfyUI's 40% WSL cap.
- Output from mixed cards is not bit-identical to single-GPU output.

**Gate:** go to 7.1 only if the split is at least 1.15x faster than the best single-GPU setup on the 243-frame dense job.

**7.1 Changes, in a private fork of the pack (separate repo, GPL-3.0), in this order.**
- **A. Overlap the exchange with compute.** Start the next all-to-all while the current chunk computes, on separate copy streams; CoCoDiff overlaps V's all-to-all with the Q/K projection, norm and RoPE. Today `exchange_chunks` overlaps upload with download only. Datacenter-PCIe results hide about 40% of communication, so expect about 4-5 s of a 9-13 s exchange to disappear.
- **B. FP8 exchange with per-row scales**, opt-in. Halves the bytes. FastUSP states under 0.1% relative error on K/V but gives no end-to-end quality metric, so measure PSNR against the bf16 exchange.
- **C. Weights on the slow card.** Keep part of the DiT resident on the 4060 Ti, or shard each block's weights between the ranks, so it stops re-copying 15-18 GB per step over 2.5 GB/s.
- **D. Attention-only offload** to the 4060 Ti (it computes a share of heads; the 5060 Ti keeps every projection and MLP). Prototype only if C leaves weight copies as the bottleneck. No DiT work on this exists.
- Set the 4060 Ti's share by the lower of its compute speed and its link speed, measured, not 1/r alone.
- CompactFusion's compressed step-to-step residuals (2-bit, about 8x less traffic) were shown for ring and patch parallelism at many steps; consider them only if the Stage 8.0 probe shows small step-to-step changes.

**Expected:** A + B together, about 1.2-1.35x over the best single-GPU setup on long dense clips (estimate, unmeasured). Nothing for the 73-frame clip or images.
**Test:** 7.0 workloads before and after each change; PSNR against stock output for B. **Size:** medium, in the forked pack's `multistream/split.py`.

### Stage 8: Few-step asynchronous parallelism (AsyncDiff), gate first

**Goal:** decide cheaply whether a stage split that uses the previous step's activations can work at H3's 4-8 steps.

**8.0 Step-similarity probe (no core code).** A script that hooks the 50 blocks, runs the 73-frame t2v and a 25 s 0.25 MP clip at 4 and 8 turbo steps on one GPU, and records for each block boundary the relative change `‖h_t − h_{t−1}‖ / ‖h_t‖` and the cosine between adjacent steps. The same numbers answer whether step caching or CompactFusion-style residual compression could work.

**Gate:** AsyncDiff is worth simulating only if the change at a candidate stage boundary (for example after block 29, about a 59/41 split) stays small after the first step. Prior evidence points against it: AsyncDiff's speedup on SD2.1 fell from 4.3x at 100 steps to 3.4x at 25, with 3-11 warm-up steps out of 50, and no test exists below 25 steps or on a distilled model.

**8.1 Single-GPU simulation, only if 8.0 passes.** Run the stale-input schedule on one GPU (stage 2 fed with stage 1's output from the previous step) and compare frames with the normal render. Only then build a two-GPU prototype with an uneven layer split. AsyncDiff's code (`czg1225/AsyncDiff`, Apache-2.0) has no DiT support and no update since September 2024.
**Size:** small for 8.0 and 8.1.

### Checks for every stage

- Runner baseline before the change and comparison after, using the stage's on/off switch.
- Before any benchmark that moves data to the 4060 Ti, check its link width: `nvidia-smi --query-gpu=name,pcie.link.width.current --format=csv` should show x4 while the card is busy.
- Paths that stay on the same card must give bit-identical images with fixed seeds. Paths that move to the other card get a side-by-side check and the warning.
- Unit tests in `tests-unit/` for the pure logic: plan parsing, the placement cost model, batch and window slicing.
- WSL: watch for more frequent transient aimdo `cuMemSetAccess` errors with two devices.

## 5. Plan file

Illustrative only; Stage 1 results produce the real one.

```json
{
  "primary": "RTX 5060 Ti",
  "roles": {
    "diffusion": "primary",
    "text_encoder": "RTX 4060 Ti",
    "clip_vision": "RTX 4060 Ti",
    "vae": "primary"
  },
  "models": {
    "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors": {"device": "RTX 5060 Ti"},
    "minimax_h3_image_pruned_int8_convrot.safetensors": {"relative_speed": {"RTX 5060 Ti": 1.0, "RTX 4060 Ti": 0.68}}
  },
  "batch_split": true
}
```

The runner reports in this format and the advisor is asked to answer in it, so a recommendation can be saved directly as the plan.

## 6. Sources (2026-11-30 review)

Figures marked as measured come from the source named; the outside papers and model cards were not re-measured here.

- Comfy-H3-MultiStream, `docs/performance.md` and README: https://github.com/martonsagi/Comfy-H3-MultiStream
- comfyui-mesh: https://github.com/shootthesound/comfyui-mesh; codec: https://github.com/shootthesound/torch-nvenc-compress
- Raylight: https://github.com/komikndr/raylight (issues #108 WSL OOM, #117 mixed GPUs)
- Upstream ComfyUI PRs #7063, #17425 (merged), #18031, #18032 (open): https://github.com/Comfy-Org/ComfyUI/pulls
- H3 NVFP4 files: https://huggingface.co/lilcheaty/MiniMax-H3-NVFP4, https://huggingface.co/coolthor/MiniMax-H3-pruned-NVFP4, https://huggingface.co/pottokao/MiniMax-H3-FastH3-NVFP4-rotated, https://huggingface.co/rockerBOO/minimax-h3-nvfp4-convrot
- PulseQuant, 4-bit video DiTs incl. H3: https://arxiv.org/abs/2609.33384
- CompactFusion, residual compression for parallel diffusion: https://arxiv.org/abs/2507.17511
- FastUSP: https://arxiv.org/abs/2602.10940
- CoCoDiff, Ulysses communication for DiTs: https://arxiv.org/abs/2604.14561
- STADI, heterogeneous multi-GPU diffusion: https://arxiv.org/abs/2509.04719
- AsyncDiff: https://github.com/czg1225/AsyncDiff (NeurIPS 2024)
- Few-step caching targets: https://arxiv.org/abs/2610.03577
- DualParal: https://arxiv.org/abs/2505.21070; Video-Infinity: https://arxiv.org/abs/2406.16260

## 7. Advisor system prompt (draft)

> You configure a ComfyUI multi-GPU placement plan. You get a hardware profile (GPU names, compute capability, VRAM, native weight formats, host link bandwidth, whether P2P exists) and benchmark results: per-variant total time, per-node times, peak VRAM per GPU, cold and warm runs. Rules: prefer measured numbers to assumptions; never place a model on a GPU without native support for its weight format unless the results show it is still faster; a model that does not fit in VRAM is streamed over the host link each step, so link bandwidth matters for it; a GPU with a slow link is a good home only for models that stay resident; card-to-card copies go through system RAM; the same seed gives different images on different GPUs, so say when a choice moves sampling to another card. Output (1) a JSON plan in the given schema, (2) for each choice, the measured numbers behind it, (3) at most three extra variants worth benchmarking, with the expected gain. Do not recommend splitting one image's sampling across GPUs except through batch or context-window splitting.
