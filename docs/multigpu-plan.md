# Multi-GPU and long video: plan

Updated 2026-11-30 (first written 2026-11-14). Target machine: RTX 5060 Ti 16 GB plus RTX 4060 Ti 16 GB under WSL, 78 GB RAM visible to WSL.

The first plan was a placement mode: decide which model lives on which card. Measurements showed placement saves nothing on the reference workflows, so that work is shelved. The plan now centres on long H3 video, which is what the user wants to explore: single-GPU speed first, then the two-GPU options that still pay. A review of outside multi-GPU projects (Comfy-H3-MultiStream, comfyui-mesh, Raylight) and a literature search on 2026-11-30 set the verdicts and Stages 6-8 below; sources are at the end.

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
| Outside projects and literature reviewed; Stages 6-8 planned | Planned, nothing measured yet | #25 |
| Phase A1: faster video encode (batched uint8 conversion; h264 defaults to preset faster, crf 17) | Done | PR_NUMBER |

## Key findings

- **Placement saves nothing on the reference workflows.** With dynamic VRAM the diffusion model stays mostly resident, so moving the prompt enhancer, text encoder or VAE to the 4060 Ti changes per-run time by less than the enhancer's own run-to-run noise. The enhancer itself is ~6 s slower on the 4060 Ti.
- **Two ComfyUI servers, one per card, give 1.80x on a queue** when each takes the next job as soon as it is free. Round-robin gives only 1.33x, because the slower card sets the wall time.
- **H3 single pass is fine up to 15 s** (its trained range is 124-362 frames). Sampler time grows about linearly with length: 5.1-6.6 s per second of video at 0.25 MP and 4 steps.
- **Past 15 s, context windows at 243 / 39 keep the image sharp.** A 25 s single pass smears, and so did one 362 / 124 run. At 0.25 MP, windows save no time.
- **Drift at window starts comes from what nothing pins down.** On fl2va, clothing the prompt leaves open changes where a new window takes over, whatever the window size. Reference images reach every window (first/last-frame guides reach only the windows they fall in), so ref2va with a character reference holds identity across windows, and the prompt still sets the scene.
- **Video encode is slow.** With a codec set, CreateVideo encodes the whole clip in memory (SaveVideo then mostly copies it). A 25 s clip at 448x576 took 55.6 s on a `--cpu` server (2026-11-30); the same steps outside ComfyUI took 23.4 s: 8.1 s turning each frame tensor into uint8, 13.5 s in libx264 (crf 18, default preset), 1.2 s converting to yuv420p. On 2026-11-18 decode plus encode measured 85-100 s per 25 s clip; on 2026-11-30 everything outside sampling (text encode, decode, encode) took 36-47 s, so re-measure per node before fixing. At the real 2560x1440 output the frames are ~14x larger.
- **Splitting one render across both cards only has a chance on long dense clips.** Attention grows with the square of the tokens while the card-to-card exchange grows linearly, so a sequence split that loses on images and short clips may pay at 243 frames and up (Stage 7). Approaches that rely on many sampling steps (DistriFusion, PipeFusion, AsyncDiff, step caching) are unlikely to help at H3's 4-8 steps.

## Decisions

- **Usage:** single interactive images, and long video. Queues are rare; two servers cover them.
- **Long-video recipe:** `minimax_h3_ref2va_pruned_int8_convrot`, MiniMax H3 Reference To Video with a character-only reference and `<Picture 1>` in the prompt, MiniMax H3 Context Windows at 243 / 39 (pyramid, FreeNoise on). The fl2va 4-step turbo LoRA works on ref2va. The reference or the prompt must cover whatever should stay fixed. Avoid 362-frame windows: one run smeared.
- **Measure before building,** cheapest first. Every multi-GPU stage is compared with the best single-GPU setup (NVFP4 on the 5060 Ti if Stage 6 passes, int8 otherwise).
- **Reuse before building:** test upstream PRs and outside packs in a separate test server before writing our own.
- **Same-seed results differ between cards.** Anything that samples on the 4060 Ti is flagged as such.
- **No network code;** the runner talks only to local servers. Downloads (model files, packs) need the user's yes.
- **GPU tests:** ask the user first, use a separate server, and check the card is not in use by the user's server or another session. Never install outside packs into the live `custom_nodes`.

## Order of work

Cheapest first; each step needs a GPU unless marked CPU, and every GPU step needs the user's yes.

1. **Phase A1**, video encode (CPU): explain and fix the slow CreateVideo path.
2. **Stage 6.0**, NVFP4 on the 5060 Ti: profile the int8 run, then try a public pruned NVFP4 file.
3. **Stage 8.0**, step-similarity probe: one hook script on one GPU. It decides Stage 8, step caching, and residual compression in Stage 7.
4. **Stage 7.0**, stock Comfy-H3-MultiStream on a long dense clip in a separate test server (both of the user's servers stopped), compared with the best single-GPU setup from step 2.
5. **Stage 5**, VAE decode: profile it (Phase A2) and test upstream PR #18032 on a 25 s clip.
6. **Phase B**, the long-video recipe on the user's real workflow, with the best single-GPU setup.
7. **Stage 4b**, context-window split, if steps 2-6 leave sampling as the bottleneck.
8. **Stage 7.1** and **8.1**, only if their gates pass. **Stage 4a** (batch split) last, only if batches become common.

## Phase A: long-video speed on one GPU

### A1. Video encode (CPU only)

**Done (2026-11-30).** Per-frame torch conversion in `VideoFromComponents.save_to` competed with the encoder's threads: a 25 s 448x576 clip took 9-36 s to save depending on load, with the conversion alone taking 2 s. It now converts 8 frames at a time (encoded packets unchanged for 8-bit and 10-bit h264 and ProRes with alpha); in a harness replicating the loop with the medium preset, batched conversion was steady at 7.7-8.5 s against 9-31 s per frame. libx264's default preset (medium) was the rest. Measured in yuv420p on native 25 s clips, veryfast at crf 18 lost 1.4-1.8 dB PSNR against medium at crf 18, so the user chose **faster at crf 17**, which matched medium's PSNR (46.6/44.4 vs 46.5/44.5 dB luma) with files ~10% bigger. At 2560x1440 (upscaled frames, speed only) faster encoded 96 frames in 5.0 s against 6.6-8.2 s for medium, about 15 s saved per 25 s clip; the 20 s gate was set before measuring on a quiet machine and is not met by the preset alone. An explicit preset or crf still wins, and SaveVideo's re-encode crf default moved to 17. The faster/crf 17 default is fork-only in an upstream-owned function: keep it through upstream merges. NVIDIA's hardware encoders (`h264_nvenc`, `hevc_nvenc`) are in the PyAV build but untested.

### A2. VAE decode (GPU)

Per-node times for the H3 video VAE decode at 5, 15 and 25 s, with peak VRAM and whether it falls back to tiling. Feeds Stage 5.

**Gate for A1 and A2:** a PR if it saves at least 20 s on a 25 s clip at the real output size, with identical decoded frames.

### Stage 6: 4-bit H3 DiT resident on the 5060 Ti

**Goal:** stop streaming the DiT every step on the 5060 Ti by using a 4-bit file that mostly fits in 16 GB, with quality checked against int8.

**6.0 Measure first (no code).**
- Profile the current int8 run on the 5060 Ti: sampler s/step, and how much of each step waits on weight streaming (aimdo logs, PCIe RX throughput during sampling, or a step with weights forced resident on a short clip). This gives the most that ending streaming can save before anything is downloaded. Rough ceiling from earlier numbers: the 73-frame t2v runs about 5 s/step; if about 8 GB streams per step at 5.8 GB/s and does not overlap, ending that saves up to about 1.4 s/step (≈ 25%); with the overlap dynamic VRAM already gets, less.
- Then download one public pruned NVFP4 file (ask first: 12.5 GB). `lilcheaty/MiniMax-H3-NVFP4` has `minimax_h3_fl2va_pruned_nvfp4.safetensors` and `minimax_h3_ref2va_pruned_nvfp4.safetensors` (12,528,636,800 bytes each), quantized in one pass from bf16 with no calibration (qkv, out_proj, fc1, fc2 of all 50 blocks in NVFP4; AdaLN, norms and embedders kept). `coolthor/MiniMax-H3-pruned-NVFP4` is a second source. The ref2va file matters most, since the long-video recipe uses ref2va.
- Check the file uses the same pruned layout (AdaLN lookup table) the turbo LoRA expects, and whether a runtime LoRA on NVFP4 weights falls back to a slower path.
- Run with the runner, `--runs 3`: H3 t2v 73 frames 1344x768, H3 image 4 MP, and a 25 s ref2va with 243 / 39 windows. Record s/step, peak VRAM, and bytes still streamed. A similar 12.8 GB file (pottokao FastH3) peaked at 13.7 GB on a 16 GB card at 480p and did not fit at 768p, so expect some streaming at 1344x768.
- **Quality:** fixed seeds, frame sheets side by side with int8, plus PSNR/SSIM against the int8 render (a consistency measure, not ground truth). Listen to the audio. No public H3 4-bit file has a quality benchmark; PulseQuant measured simulated W4A4 H3 at only 12.6-14.2 dB PSNR against bf16, so judge by eye.

**Gate:** keep NVFP4 if it is at least 10% faster per run on the 73-frame clip and passes the side-by-side check.

**6.1 Own conversion, only if the public files are double-lossy or fail quality.** Convert from the pruned bf16 checkpoint (about 40 GB download, ask first), not from the int8 file. comfy-kitchen's NVFP4 layout quantizes in seconds without calibration. Recipes to compare: all four linears per block in NVFP4, or NVFP4 only in the MLPs of blocks 2-46 with int8 qkv/out (the rockerBOO recipe).

**6.2 SVDQuant / W4A4, only if 6.0 shows FP4 math would matter.** Official Nunchaku supports image models only. The closest H3 build is pottokao's FastH3 (rotated NVFP4 W4A4, 4-step distilled), at about 5.7 s/step at 480p on a 16 GB 5070 Ti. A community calibration found text and audio rows (1.4% of tokens) take up to 12.7x more error when calibrated on video rows only. Treat as research.

**Consequences:** the 4060 Ti cannot run NVFP4 natively (2-3.6x slower per layer emulated). If 6.0 passes, NVFP4 on the 5060 Ti becomes the best single-GPU setup. A resident file on the 4060 Ti would be int8 or W4A8; int4 gives residency but no compute gain.
**Size:** no code for 6.0 and 6.1 beyond a conversion script.

## Phase B: the recipe on the real workflow

**Goal:** confirm the long-video recipe holds in the user's full workflow, not just the 4-step 0.25 MP test.

The workflow is `user/default/workflows/Minimax H3 Video - T2I.json`: a 50-step er_sde base pass at 0.25 MP, MiniMax H3 Latent Upscale With Model (2560x1440 in its widgets), then a refine with the 4-step turbo LoRA at 0.7 (6 steps, denoise 0.5) through the custom `UltimateSDUpscaleH3TiledSampling2GPU` node, which tiles the refine (512 tiles) and sends tiles to the second server on `:8189`. So the user already runs a two-GPU tiled refine.

1. Build the 25 s version on ref2va with the user's reference, plus one clip of ref2va without a reference as a control.
2. Run the refine as the workflow does, through the tiled two-GPU node. Check whether windows or tiling in the refine bring back drift, and the refine's time and VRAM at 25 s.
3. Listen for voice changes across window seams (around 8.5-10 s and 15-18.5 s with 243 / 39 windows).
4. Record time per stage (base, upscale, refine, decode, encode) for Phase C.

Unverified: the character LoRA has never run on ref2va; 2560x1440 is a widget value on a 3:4 portrait base. At ~6 s per sampling step for 25 s, the 50-step base alone is about 25 min; the refine is unmeasured.
**Needs:** both cards and the second server; ask first.

## Phase C: two GPUs for long video (gated)

### C1. Two servers for batches of videos

Already measured at 1.80x for images. For long video each process holds its own DiT and text encoder; one H3 server already used about 45 GB of the 78 GB WSL has, and a second big load has crashed WSL before. Check RAM headroom before recommending it.

### Stage 5: VAE decode across both GPUs

At 25 s, decode is a large share of a run, so this qualifies (re-check against A2). Do not build our own: upstream PRs #18031 (MultiGPUVAE node, tiled decode with a pull queue) and #18032 (H3 temporal-chunk decode, sequential overlap blend, parity max_diff 0.0) were both open on 2026-11-30 with no timings. Cherry-pick #18032 into a test branch and time a 25 s ref2va decode on both GPUs against one. Comfy-H3-MultiStream's split decode measured 19.3 → 12.3 s for 90 frames on two equal cards, and saved about 8% of a 243-frame job on three. CreateVideo is CPU work and belongs to A1.

### Stage 4b: context windows split across both GPUs

`IndexListContextHandler.execute()` runs windows one after another. Give each GPU a share of the windows per step, each with its own copy of `transformer_options` (it writes `context_window` into a shared dict), then combine results on the main thread in window order, so output does not depend on thread timing. With 3 windows (25 s at 243 / 39), 2 on the 5060 Ti and 1 on the 4060 Ti gives about 1.5x on the sampler only. For three or more windows per step, a pull queue (each GPU takes the next window when free, as PR #18031 does for VAE tiles) balances an unequal pair without a speed ratio.

- **Upstream status (2026-11-30):** the work-unit system (PR #7063, merged 2026-05-26) is what MultiGPU CFG Split runs on; its work unit is a conditioning, so it does nothing at CFG 1. H3 context windows (PR #17425, merged 2026-10-30) still run one window at a time, and no upstream PR splits windows or batches across GPUs. `evaluate_context_windows()` has unused `device` and `first_device` parameters. Check whether `_calc_cond_batch_multigpu` applies `relative_speed` or divides evenly before relying on it.
- **Interaction with Stage 6:** NVFP4 runs only on the 5060 Ti, so a window split would put NVFP4 windows and int8 windows in the same video. Either run int8 on both cards for a split, or add a seam test (frame sheets around each window start) for the mixed case.
- **RAM:** a second DiT copy (12.5 GB NVFP4 plus 21 GB int8, or two int8 copies) under WSL's ~40% pinned limit, so the 4060 Ti copy may stream unpinned. Measure before building.

### Stage 7: sequence split with Comfy-H3-MultiStream (long dense clips only)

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

### Stage 8: few-step asynchronous parallelism (AsyncDiff), gate first

**Goal:** decide cheaply whether a stage split that uses the previous step's activations can work at H3's 4-8 steps.

**8.0 Step-similarity probe (no core code).** A script that hooks the 50 blocks, runs the 73-frame t2v and a 25 s 0.25 MP clip at 4 and 8 turbo steps on one GPU, and records for each block boundary the relative change `‖h_t − h_{t−1}‖ / ‖h_t‖` and the cosine between adjacent steps. The same numbers answer whether step caching or CompactFusion-style residual compression could work.

**Gate:** AsyncDiff is worth simulating only if the change at a candidate stage boundary (for example after block 29, about a 59/41 split) stays small after the first step. Prior evidence points against it: AsyncDiff's speedup on SD2.1 fell from 4.3x at 100 steps to 3.4x at 25, with 3-11 warm-up steps out of 50, and no test exists below 25 steps or on a distilled model.

**8.1 Single-GPU simulation, only if 8.0 passes.** Run the stale-input schedule on one GPU (stage 2 fed with stage 1's output from the previous step) and compare frames with the normal render. Only then build a two-GPU prototype with an uneven layer split. AsyncDiff's code (`czg1225/AsyncDiff`, Apache-2.0) has no DiT support and no update since September 2024.
**Size:** small for 8.0 and 8.1.

### Checks for any Phase C change

- Runner or per-node baseline before the change and comparison after.
- Before any benchmark that moves data to the 4060 Ti, check its link width: `nvidia-smi --query-gpu=name,pcie.link.width.current --format=csv` should show x4 while the card is busy.
- Work that stays on the 5060 Ti is bit-identical to single-GPU output; work that moves to the other card gets a side-by-side check.
- RAM and VRAM peaks with two model copies; interrupting mid-step; the patch nodes (Spectrum, BlockSparseAttention) on the cloned model.
- WSL: watch for more frequent transient aimdo `cuMemSetAccess` errors with two devices.

## Phase D: leftovers

- Upstream Comfy-Org/ComfyUI#17833: read and answer the review comment when the user asks; delete the `fix-free-flags-lost-notify` branch (fork and local) once it merges.
- H3 image t2i benchmark (the one reference workflow not measured; its 15.7 GB text encoder plus 21 GB DiT is where placement is most likely to matter). Stage 6.0 covers its speed.
- Re-measure the Krea text encoder + VAE variant, last measured before the Select CLIP Device fix (~2 s gain then).
- The first prompt after a server start once took 12:39 (765 s) against ~151 s warm, nearly all in the first sampling step; the first ref2va run, also a fresh 21 GB model, was normal. Cause unknown; investigate if it recurs.
- For the user: the stray `\mnt\f\output` folder in `/home/jeff/ComfyUI`, and the old `comfyui-multigpu-design-f1184f` worktree.

## Verdicts

| Idea | Verdict | Reason |
|---|---|---|
| Placement mode: `--multigpu`, a plan file, automatic capability-aware placement (old Stages 2-3) | **Shelved** | Placement saved nothing on Krea 2, H3 t2v or Qwen Edit. Reopen if a workflow shows models swapped every run (H3 image t2i is the candidate). The design is in commit 544b66ad, the last version of this file before the 2026-11-30 rewrite. |
| Two workers for queues | **Yes, no code** | Measured 1.80x on Krea 2 with a shared job queue. |
| Video encode speed | **Yes, Phase A1** | 23-56 s per 25 s clip at 448x576, growing with resolution. |
| 4-bit DiT resident on the 5060 Ti | **Yes, test first, Stage 6** | The pruned int8 file (21 GB) streams on a 16 GB card; public pruned NVFP4 files are 12.5 GB. Gain comes from less streaming, not FP4 math: where both formats fit in VRAM, NVFP4 measured only 5-12% faster than int8 ConvRot, and attention is about 70% of an H3 step. NVFP4 is native on the 5060 Ti only. |
| VAE decode across both GPUs | **Reuse upstream, Stage 5** | Upstream PR #18032 adds multi-GPU H3 temporal-chunk decode with a parity test; test it rather than build our own. |
| Context-window split (long video) | **Yes, gated, Stage 4b** | Windows are independent within a step and run one after another today. About 1.5x on the sampler for 3 windows. |
| Tensor or sequence parallel (Ulysses) | **No for images and short clips; measure for long dense clips, Stage 7** | The 2026-11-14 estimate (about 100 MB per block, 3 s per step) holds for a 4 MP image. Long clips differ: attention grows with the square of the tokens while the exchange grows linearly. Comfy-H3-MultiStream measured 1.33x at 192 frames and 1.70x at 243 frames (75,794 tokens) on 2x RTX 5060 Ti, PCIe 3.0 x8 each, moving about 67 GB per step at 192 frames. Scaled to the 4060 Ti's 2.5 GB/s link and r ≈ 1.4, the estimate is about break-even to 1.15x at about 40k tokens and slower on the 73-frame clip. |
| AsyncDiff (stage split, each stage uses the previous step's input) | **Unlikely, gate first, Stage 8** | One crossing per stage per step suits a slow link, but every published result uses 25-100 steps, and its speedup falls as steps drop. No few-step or distilled test exists. A cheap probe decides. |
| Step caching (TeaCache, MagCache, EasyCache) at 4-8 steps | **Small or none** | Adjacent steps differ most in short distilled schedules. Community guides put the start of a gain at about 7-10 steps. The Stage 8 probe measures it for H3. |
| Tiled low-denoise refine across cards | **In use** | The user's workflow already does it through the custom `UltimateSDUpscaleH3TiledSampling2GPU` node (Phase B measures it). Full-generation tiling duplicated subjects (2026-11-05). |
| Batch split (batch ≥ 2) | **Last** | Speedup about 2/r (Qwen ~1.6x, H3 ~1.37x), but batches are rare. |
| CFG split | **Exists** | For CFG > 1 workflows only. |
| Model prefetch on the other card | **Not now** | Models already stay resident; helps cold loads only. |
| Layer (pipeline) split for models > 16 GB | **Marginal** | No speedup at batch 1; streaming already mostly overlaps compute, and half the layers would run on the slower card. Stage 6 attacks streaming directly. |
| DistriFusion / PipeFusion (stale-activation patch or pipeline parallel) | **No** | They need warm-up steps; the authors say DistriFusion may fail at extremely few steps and PipeFusion is less effective for few-step models. Tested at 20-50 steps. |
| Step-parallel sampling (ParaDiGMS) | **No** | Spends 2-3x the compute to save time with many GPUs. Two GPUs and 4-8 step schedules gain nothing. |
| NVENC-compressed transfers (comfyui-mesh) | **No** | The codec round trip is about 95 ms per 25 MB (about 0.26 GB/s), slower than either PCIe link. comfyui-mesh is also a sequential layer split with no H3 support. |
| Raylight (Ray + xDiT Ulysses / FSDP) | **No for one render** | Same Ulysses split over NCCL, measured 1.45x slower than one GPU on 2x 5060 Ti at 192 frames (MultiStream docs, older Raylight). Its data-parallel mode duplicates the two-worker queue. Its installer replaces NCCL and pins older torch, so never install it into the live venv. |
| Parallel branches within one prompt ("lanes"); cross-prompt pipelining | **Not planned** | Single-chain workflows; two workers cover queues. |
| Using 4060 Ti VRAM as weight storage for the 5060 Ti | **No** | 4060 Ti → 5060 Ti runs at 1.9 GB/s through RAM, while pinned RAM → 5060 Ti runs at 5.8 GB/s. |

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
- On 2026-11-29 the 4060 Ti's link had trained down to PCIe 3.0 x1 (both `nvidia-smi -q` and Windows `DEVPKEY_PciDevice_CurrentLinkWidth` agreed, under load). After a hardware fix it read x4 again on 2026-11-30. At idle `nvidia-smi` shows Gen1; that is power saving.
- The 4060 Ti's chipset link probably shares the chipset uplink with any chipset-attached NVMe.
- MiniMax H3 has 50 DiT blocks with 56 heads of 128 (`comfy/ldm/minimax/model.py`), hidden size 5376.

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

### Sources (2026-11-30 review)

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
