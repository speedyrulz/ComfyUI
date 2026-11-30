# Multi-GPU and long video: plan

Updated 2026-11-30 (first written 2026-11-14). Target machine: RTX 5060 Ti 16 GB plus RTX 4060 Ti 16 GB under WSL, 78 GB RAM visible to WSL.

The first plan was a placement mode: decide which model lives on which card. Measurements showed placement saves nothing on the reference workflows, so that work is shelved. The plan now centres on long H3 video, which is what the user wants to explore, and on the two-GPU options that still pay.

## Where things stand

| Item | Status | PR |
|---|---|---|
| Benchmark runner `script_examples/multigpu_benchmark.py` (placement sweeps, two-worker mode) | Done | #8, #13 |
| Select CLIP Device ran the original model (text generation on the second GPU crashed or ran at 60-90 s per token) | Fixed | #10 |
| `/free` applied only after the next prompt (lost notify in `PromptQueue.get`) | Fixed in the fork; upstream PR waiting on review (one unread comment) | #13, Comfy-Org/ComfyUI#17833 |
| Placement on Krea 2, H3 t2v, Qwen Image 2.1 Edit | Measured: no placement beats everything on the 5060 Ti | #11, #12 |
| Two workers for queues | Measured 1.80x on Krea 2, no code needed | #8 |
| Long H3 video, single pass vs context windows | Measured | #15 |
| Context-window drift | Solved without code: ref2va + character reference | #23, #24 |

## Key findings

- **Placement saves nothing on the reference workflows.** With dynamic VRAM the diffusion model stays mostly resident, so moving the prompt enhancer, text encoder or VAE to the 4060 Ti changes per-run time by less than the enhancer's own run-to-run noise. The enhancer itself is ~6 s slower on the 4060 Ti.
- **Two ComfyUI servers, one per card, give 1.80x on a queue** when each takes the next job as soon as it is free. Round-robin gives only 1.33x, because the slower card sets the wall time.
- **H3 single pass is fine up to 15 s** (its trained range is 124-362 frames). Sampler time grows about linearly with length: 5.1-6.6 s per second of video at 0.25 MP and 4 steps.
- **Past 15 s, context windows at 243 / 39 keep the image sharp.** A 25 s single pass smears, and so did one 362 / 124 run. At 0.25 MP, windows save no time.
- **Drift at window starts comes from what nothing pins down.** On fl2va, clothing the prompt leaves open changes where a new window takes over, whatever the window size. Reference images reach every window (first/last-frame guides reach only the windows they fall in), so ref2va with a character reference holds identity across windows, and the prompt still sets the scene.
- **Video encode is slow.** With a codec set, CreateVideo encodes the whole clip in memory (SaveVideo then mostly copies it). A 25 s clip at 448x576 took 55.6 s on a `--cpu` server (2026-11-30); the same steps outside ComfyUI took 23.4 s: 8.1 s turning each frame tensor into uint8, 13.5 s in libx264 (crf 18, default preset), 1.2 s converting to yuv420p. On 2026-11-18 decode plus encode measured 85-100 s per 25 s clip; on 2026-11-30 everything outside sampling (text encode, decode, encode) took 36-47 s, so re-measure per node before fixing. At the real 2560x1440 output the frames are ~14x larger.

## Decisions

- **Usage:** single interactive images, and long video. Queues are rare; two servers cover them.
- **Long-video recipe:** `minimax_h3_ref2va_pruned_int8_convrot`, MiniMax H3 Reference To Video with a character-only reference and `<Picture 1>` in the prompt, MiniMax H3 Context Windows at 243 / 39 (pyramid, FreeNoise on). The fl2va 4-step turbo LoRA works on ref2va. The reference or the prompt must cover whatever should stay fixed. Avoid 362-frame windows: one run smeared.
- **Same-seed results differ between cards.** Anything that samples on the 4060 Ti is flagged as such.
- **No network code;** the runner talks only to local servers.
- **GPU tests:** ask the user first, use a separate server, and check the card is not in use by the user's server or another session.

## Plan from here

### Phase A: long-video output speed (single GPU)

**Goal:** cut decode and encode time on long clips. It helps every video, on either card, before any two-GPU work, and grows with resolution.

1. Encode (CPU only): in `VideoFromComponents.save_to` (`comfy_api/latest/_input_impl/video_types.py`), convert frames to uint8 in one batched step instead of per frame, and check libx264 threading. Explain the gap between 23.4 s standalone and 55.6 s inside ComfyUI. Measure at 448x576 and 2560x1440.
2. Decode (GPU): per-node times for the H3 video VAE decode at 5, 15 and 25 s, with peak VRAM and whether it falls back to tiling.
3. Fix the largest cost with the narrowest change, in the helper that owns it.

**Gate:** a PR if it saves at least 20 s on a 25 s clip at the real output size, with identical decoded frames.
**Needs a GPU:** only for step 2 (short runs).

### Phase B: the recipe on the real workflow

**Goal:** confirm the long-video recipe holds in the user's full workflow, not just the 4-step 0.25 MP test.

The workflow is `user/default/workflows/Minimax H3 Video - T2I.json`: a 50-step er_sde base pass at 0.25 MP, MiniMax H3 Latent Upscale With Model (2560x1440 in its widgets), then a refine with the 4-step turbo LoRA at 0.7 (6 steps, denoise 0.5) through the custom `UltimateSDUpscaleH3TiledSampling2GPU` node, which tiles the refine (512 tiles) and sends tiles to the second server on `:8189`. So the user already runs a two-GPU tiled refine.

1. Build the 25 s version on ref2va with the user's reference, plus one clip of ref2va without a reference as a control.
2. Run the refine as the workflow does, through the tiled two-GPU node. Check whether windows or tiling in the refine bring back drift, and the refine's time and VRAM at 25 s.
3. Listen for voice changes across window seams (around 8.5-10 s and 15-18.5 s with 243 / 39 windows).
4. Record time per stage (base, upscale, refine, decode, encode) for Phase C.

Unverified: the character LoRA has never run on ref2va; 2560x1440 is a widget value on a 3:4 portrait base. At ~6 s per sampling step for 25 s, the 50-step base alone is about 25 min; the refine is unmeasured.
**Needs a GPU:** both cards and the second server; ask first.

### Phase C: two-GPU speedups for long video (gated)

Pick from these only once Phases A and B give the real time split.

- **C1. Two servers for batches of videos.** Already measured at 1.80x for images. For long video each process holds its own DiT and text encoder; one H3 server already used about 45 GB of the 78 GB WSL has, and a second big load has crashed WSL before. Check RAM headroom before recommending it.
- **C2. VAE decode split across both cards.** Tiles of the existing tiled decode on both GPUs, with a VAE copy on each. Only if decode is still more than ~10% of a run after Phase A.
- **C3. Context windows split across both cards.** `IndexListContextHandler.execute()` runs windows one after another. Give each GPU a share of the windows per step (3 windows: 2 on the 5060 Ti, 1 on the 4060 Ti), each with its own copy of `transformer_options` (it writes `context_window` into a shared dict), then combine results on the main thread in window order. Expected ~1.5x on the sampler only. Prerequisites: measure RAM with a second 21 GB DiT copy (WSL can pin only ~40% of RAM, so the 4060 Ti copy may stream unpinned), and decide whether results computed on the 4060 Ti are acceptable (same seed differs between cards). Upstream has no multi-GPU window work; `evaluate_context_windows()` has unused `device` and `first_device` parameters.

**Checks for any Phase C change:** work that stays on the 5060 Ti is bit-identical to single-GPU output; RAM and VRAM peaks with two model copies; interrupting mid-step; the patch nodes (Spectrum, BlockSparseAttention) on the cloned model.

### Phase D: leftovers

- Upstream Comfy-Org/ComfyUI#17833: read and answer the review comment when the user asks; delete the `fix-free-flags-lost-notify` branch (fork and local) once it merges.
- H3 image t2i benchmark (the one reference workflow not measured; its 15.7 GB text encoder plus 21 GB DiT is where placement is most likely to matter).
- Re-measure the Krea text encoder + VAE variant, last measured before the Select CLIP Device fix (~2 s gain then).
- The first prompt after a server start once took 12:39 (765 s) against ~151 s warm, nearly all in the first sampling step; the first ref2va run, also a fresh 21 GB model, was normal. Cause unknown; investigate if it recurs.
- For the user: the stray `\mnt\f\output` folder in `/home/jeff/ComfyUI`, and the old `comfyui-multigpu-design-f1184f` worktree.

## Shelved

| Idea | Why shelved | Reopen if |
|---|---|---|
| `--multigpu` mode with a placement plan file, and automatic capability-aware placement (old Stages 2-3) | Placement saved nothing on Krea 2, H3 t2v or Qwen Edit | A workflow shows models being swapped every run (H3 image t2i is the candidate) |
| Batch split across cards | Batches of 2+ are rare | Usage changes |
| Model prefetch on the other card | Models already stay resident | Cold loads become a large share of runs |
| Layer (pipeline) split for models over 16 GB | No speedup at batch 1; streaming already overlaps compute | Streaming stalls exceed ~20% of a step |
| Tensor, sequence or patch parallel; step-parallel sampling; 4060 Ti VRAM as weight storage | No: card-to-card traffic goes through RAM at ~1.9 GB/s, more than the compute saved | Never on this hardware (no P2P) |

The full design of the shelved placement mode (plan file format, cost model, advisor prompt) is in commit 544b66ad, the last version of this file before this rewrite. Tiled refine across cards is not shelved: the user's workflow already does it through a custom node (Phase B).

## Appendix

### Hardware

| | RTX 5060 Ti | RTX 4060 Ti |
|---|---|---|
| Architecture | Blackwell, sm_120 | Ada, sm_89 |
| Link | PCIe 3.0 x8 (CPU slot) | PCIe 3.0 x4 (chipset slot) |
| Pinned RAM to GPU | 5.8-6.0 GB/s | 2.5 GB/s |
| Native formats | bf16, fp8, int8, NVFP4, MXFP8 | bf16, fp8, int8 (NVFP4 emulated, 2-3.6x slower per layer) |
| Qwen Image 2.1, 4 MP, int8 + Sage | 4.5-4.75 s/step | 5.71 s/step |
| MiniMax H3 int8, 4 MP | 1.86 s/step | 2.72 s/step |

- No P2P; card-to-card copies go through RAM at about 1.9 GB/s.
- On real models the 5060 Ti is 1.2-1.6x faster at the same format.
- Torch (`--cuda-device`) numbers the 4060 Ti as 0 and the 5060 Ti as 1; nvidia-smi numbers them the other way round.

### Benchmark runner

`script_examples/multigpu_benchmark.py <workflow>`: the workflow is an API `.json` or a `.png`/video saved by ComfyUI. The server must see both GPUs (`--default-device 1`).

- Variants insert Select Model / CLIP / VAE Device after each loader, including inside subgraphs. Default sweep: baseline, each text encoder alone on the other GPU, all text encoders, all VAEs, text encoders + VAEs, diffusion model. `--variant "clip:*PE*=gpu:1,vae:*=gpu:1"` runs explicit placements; `--set NODE.INPUT=VALUE` changes inputs first; `--list` shows GPUs, loaders and variants.
- Each variant: `/free` (waiting until every GPU is back near idle VRAM), 1 cold run, `--runs` warm runs with seed + k. Timing from `progress_state` events, peak VRAM from `/system_stats`. Reports `report.json`, `report.md`, `advisor_prompt.md`; `--advisor <text encoder>` asks a local LLM for a plan.
- `--servers A,B --jobs K`: one server alone vs all servers taking jobs from a shared queue.

### Placement measurements (2026-11-14 to 11-18)

- **Krea 2 T2I + 2x iterative upscale:** baseline 84.3 s warm, 161 s cold; text encoder + VAE on the 4060 Ti 82.5 s warm, 140 s cold (measured before the Select CLIP Device fix).
- **H3 t2v at 8 steps, 3 warm runs:** time outside the prompt enhancer 51.0 s baseline, 51.2 s with the H3 text encoder + VAEs on the 4060 Ti, 51.9 s with both text encoders there; sampler 38-42 s and text encode 5-7 s in all three. The enhancer is ~6 s slower on the 4060 Ti (43 vs 37 s). Diffusion model on the 4060 Ti: sampler 1.38x slower.
- **Qwen Image 2.1 Edit 4 MP, 3 warm runs:** time outside the enhancer 46.7-48.2 s in every placement; sampler 26.3-26.8 s throughout. The NVFP4 text encoder took 15.6 s on the 4060 Ti vs 14.9 s on the 5060 Ti.
- **Two workers, Krea 2:** 5 jobs on the 5060 Ti alone 395 s; across both servers with a shared queue 220 s (1.80x, ~1.89x for a long queue). Median job 72 s on the 5060 Ti and 97 s on the 4060 Ti while both ran.
- **Noise:** enhancer time varies 13-58 s on the same card because its output length varies. Use 3 warm runs and compare node times; compare warm runs only (the first cold run includes reading files from disk).
- **Select CLIP Device fix:** Qwen3.5 enhancer on the 4060 Ti, 64 tokens warm: 125 s before, 3.2 s after (2.0 s on the 5060 Ti).
- **`/free` fix:** a baseline run after a text encoders + VAE on gpu:1 variant took 96-102 s with 8.7-9.3 GiB still held on the 4060 Ti; after the fix 85.5 s, matching a fresh baseline (84.4 s).

### Long H3 video (2026-11-18), single GPU (5060 Ti)

`video_minimax_h3_t2v.json` as text-to-video, 4-step turbo LoRA (v1.3, strength 1.0), 0.25 MP (448x576), Spectrum off.

| Length | Sampler | VAE decode | CreateVideo | Result |
|---|---|---|---|---|
| 5 s | 28.1 s | 5.1 s | 9.1 s | |
| 10 s | 51.0 s | 4.1 s | 4.8 s | |
| 15 s | 81.8 s | 7.2 s | 15.5 s | clean throughout |
| 25 s, single pass | 166.2 s | 38.8 s | 58.4 s | smeared, melting clothing in many frames |
| 25 s, windows 243 / 39 (3 windows) | 161.8 s | 26.7 s | 72.0 s | sharp; clothing changes at window starts |

Windows for 600 frames (177 latents): 243 / 39 gives latents 0-71, 60-131, 105-176 (overlaps at 8.5-10.0 s and 14.9-18.5 s); 362 / 124 gives 0-106 and 70-176 (overlap at 9.9-14.9 s). Audio stays continuous across window starts (loudness trace); voice consistency not yet judged.

### Window drift (2026-11-30)

Same setup, 25 s, seeds 7 and 11, judged on one-frame-per-second sheets. ref2va used one reference image and `<Picture 1>` in the prompt.

| Model | Windows | Seed 7 | Seed 11 |
|---|---|---|---|
| fl2va, text only | 243 / 39 | trousers turn to jeans at ~10 s, coat lengthens at ~19 s | consistent (selfie close-up) |
| fl2va, text only | 362 / 124 | trousers turn to jeans at ~13 s | hood and beanie gone at ~11 s |
| ref2va, reference with the scene | 243 / 39 | consistent throughout | consistent throughout |
| ref2va, reference with the scene | 362 / 124 | consistent; white shoes appear at ~20 s | consistent identity; coat smears from ~5 s |
| ref2va, character-only reference, city prompt | 243 / 39 | consistent; lighting dims at ~10-16 s | consistent throughout |

- Seams blend smoothly: no frame-to-frame jump above 2.7x the median, none at a window edge.
- A reference that includes the scene also copies the shot (both seeds came out alike); a character-only reference on a grey canvas left the scene to the prompt.
- Sampler time was 1:55-2:10 per warm run in every configuration.
