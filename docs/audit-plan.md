# Bug, optimization and speed plan (audit of 2026-11-28)

Scope: the fork's own changes since upstream a2103ae6, the hot paths of the reference workflows (Qwen Image 2.1 edit at 4 MP, MiniMax H3 image/video, the Qwen3.5 prompt enhancer, Krea 2), and the server logs from 2026-11-27/28. Every item below was read in the code; "measured" means seen in the logs, everything else is an estimate.

The fork's own diff is in good shape: the 14 text-encoder prefix tests pass, the causal-mask change is correct (checked against a full forward with padding and a cache), and the new locks cannot deadlock. Most findings are upstream code.

## Where the time goes today

A logged Qwen edit run with the prompt enhancer (2026-11-28 15:36, 313 s):

| Stage | Time | Main cause found |
|---|---|---|
| Prompt enhancer (Qwen3.5 9B w4a8 + MTP) | 95 s, 33 tok/s | MTP acceptance (item 2.3), g32 layers miss the packed kernel (M3) |
| Qwen TE encode with reference images | 55 s | the whole encode runs in fp32, NVFP4 weights dequantized (item 2.4) |
| Sampler, 8 steps | 94 s wall, 6.5-7 s/it | Sage missing (0.1), 44 GB bf16 K/V cache pushing the DiT out of VRAM (1.1, 2.1) |
| VAE decode + save | 15 s | not investigated further |

## Phase 0: environment, no code

- **0.1 Reinstall SageAttention 2.2.0.** `sageattention` is missing from the venv, so the RulZ sparse node logs "running dense" on every run. Steps were 3.5-4.5 s with it on 2026-11-08 and are 6-7 s now. Install from `~/sageattention-install-20261030/wheels/` with `--no-deps`, restart both servers, confirm the log line is gone.
- **0.2 Workaround until 2.1 lands:** add the Qwen Image 2.1 Cache node with dtype int8. That halves the K/V cache, and with one 4 MP reference it then fits next to the int8 DiT.

## Phase 1: bugs

Status 2026-11-28: items 1-4, 7 and 8 are fixed, and 9 for H3 (Qwen's `img_in` is never 4-bit, so it stays). Sage 2.2.0 is back in the venv; the servers need a restart to load it.
- Item 5 is fixed with a fixed draft/verify cost ratio of 0.08 when sampling. Two other approaches failed. Costing the tree by bytes picked a shallower tree, (7,) instead of the timed (4,3): the measured ratio is 0.07-0.10, the byte ratio 0.19. A uniform per position did not make the text tree-independent: auto and fixed trees diverged at token 7-232, so rows of a verify batch do not compute independently. With 0.08, two 1200-token sampled runs match, and they make the same (4,3) -> (3,2,2) switch a timed greedy run makes on the 4060 Ti. Not yet checked on the 5060 Ti.
- Item 6 waits for M4: no registration failure has been seen below the cap.

Each item is one small commit. "Upstream" marks code the fork does not own: fix it here and open the same fix upstream, so later merges do not conflict.

1. **Qwen Image 2.1 K/V cache gets a slot for the negative at CFG 1.** `comfy/samplers.py:1237` passes all conds to `writable_models`, and `model_base.QwenImage21.get_writable_model` sizes a slot for each one, although CFG 1 never evaluates the negative. The unused slot takes no RAM, but it doubles the size the admission check sees, which evicts other models' pins or rejects the cache. Fix: pass only the evaluated conds from `CFGGuider.inner_sample`. Upstream.
2. **OFT and BOFT apply strength twice.** `comfy/weight_adapter/oft.py:233-249` scales `r - I` by strength and then the diff by strength again; `boft.py:88-129` interpolates each stage and then scales again. Strength 0.5 applies 0.25. Fix: drop the outer `strength *`. Upstream (a97c9806). The fork's float32 Cayley fix (b60adb0b) is correct and stays.
3. **SAM3 Detect runs out of VRAM on large images.** Logged twice, asking for 14.9 and 16.9 GiB: `comfy/ldm/sam3/detector.py:486` upsamples all 200 query masks to the full image before `nodes_sam3.py` keeps the few above the threshold. Fix: call the detector without `orig_size`, scale the boxes in the node, and upsample only the kept masks (`_refine_mask` already accepts masks at any resolution). Upstream.
4. **H3 crashes on guide or keyframe latents with an odd height or width.** `comfy/ldm/minimax/model.py:574` patchifies condition latents without padding, while the target is padded at :719. Reproduced on CPU with a 1080p guide (67-row latent). Fix: `pad_to_patch_size` on each condition latent and round `PackedLayout`'s reference size up the same way. Upstream.
5. **Auto MTP with sampling is not reproducible for a fixed seed.** `comfy/text_encoders/qwen35.py:1159-1168` changes the draft tree width from measured GPU times, and the tree shape decides which sample lands on which position. Timing noise changes the enhanced prompt and so the image. Fix: when sampling, pick widths from acceptance counts only, or key each row's sample to (seed, position). Upstream.
6. **A failed pin registration is retried, with a device sync, on every access.** `comfy/pinned_memory.py:66-68` returns without recording the failure, so every later `get_pin` calls `cudaHostRegister` again and `discard_cuda_async_error` syncs. Fix: mark the pin as failed until the next eviction. Upstream.
7. **Decode relayout is skipped for good after a full-precision pin.** `comfy/model_prefetch.py:142-153` sets `_v_relayout` before `CombinedLinear.prepare` returns early for `_full_precision_mm`. A Qwen3-VL TE that ran a prefix-cache encode then generates without combined q/k/v or packed w4a8 until evicted. Fix: set the flag only when the relayout ran. Upstream.
8. **Image To Mask with channel alpha on an RGB image raises IndexError** (logged twice, `comfy_extras/nodes_mask.py:149`). Fix: return an opaque mask when the image has no alpha channel. Upstream.
9. **Detection reads second weight dimensions** (`comfy/model_detection.py:419` H3 `text_dim`, `:999` Qwen 2.1 `in_channels`). Both break only on 4-bit quantized files, against the AGENTS.md rule. Fix: use the defaults or first dimensions. Upstream, low.

## Phase 2: speed

Ordered by expected gain on the reference workflows. Items that need a measurement first point to the M list below.

1. **Qwen Image 2.1 K/V cache admission and traffic** (`comfy/model_base.py:2763-2790`, `comfy/ops.py:541-581`, `comfy/model_patcher.py:1886-1899`). The bf16 cache is about 8 GB per cond for one 4 MP reference and 22 GB for three, logged at 16-45 GB. It loads before the DiT, so 2-3 GB of int8 weights stream and get LoRA-repatched every step with one reference, and with three the cache itself cycles over PCIe. Fixes, one commit each:
   - admit bf16 only when it fits in free VRAM next to the weights, else int8, else recompute; count only evaluated conds (1.1) and respect `MAX_PINNED_MEMORY`;
   - in `pageout`, write back only slots written since they were loaded, and replace the per-writeback `synchronize()` with an event (the FIXME);
   - skip the read on the fill step (`read_before_write` is a class constant; about 4.4 GB of useless traffic on step 1).
   Expected: seconds per step with 2-3 references; at one reference the DiT stays resident and the per-step LoRA repatch disappears. Upstream. Measure M1 first.
2. **Qwen int8 files run the unfused MLP and three q/k/v GEMMs.** `fused_mlp` is only set for files saved with `gate_up` (`model_detection.py:1005-1011`), and the "fuse at load" comment was never implemented. Fix: `CombinedLinear` over `to_q/to_k/to_v` and `(gate_layer, proj)` with `linear_input_act(..., "swiglu")`, as `comfy/ldm/sensenova/model.py:165-205` does; or a conversion script that writes `gate_up` (exact for per-row scales). About 0.15-0.25 s/step.
3. **Prompt enhancer MTP acceptance.** The MTP layer's cache starts empty at the first draft (`qwen35.py:934`), so drafts never see the prompt or images; vLLM fills it at prefill. Fix: one MTP pass over the prompt after prefill (needs a causal mask, and `embeds` cloned because the prefill overwrites it). First add one debug line with steps, tokens/step, draft_ms and verify_ms (M2), since the gain is unmeasured. Upstream.
4. **TE encode in fp32.** Quantized TEs encode with `full_precision_mm=True` and fp32 activations (`comfy/sd1_clip.py:115`, `qwen3vl.py:76`), for both Qwen3-VL 8B and the H3 32B TE. Also, plain encodes do not prefetch layers (`llama.py:1068` only enables it with a KV cache). Try TF32 for the TE GEMMs first, then bf16, each with an SSIM check on the final images, since the H3 bf16 vision change was reverted for quality (31037a2c). Measure M5 first.
5. **LoRA merge temporaries** (`comfy/weight_adapter/lora.py:268-283`). `mm`, scale and add make two full-size temporaries per streamed weight per step. Fix: `weight.addmm_(mat1, mat2, alpha=strength * alpha)` when there is no DoRA, function or reshape (`comfy/lora.py:501` turns a missing function into an identity lambda; keep it None). About 3-4% of a Qwen step plus about 400 MB less peak VRAM. Upstream.
6. **H3 DiT per-step waste** (`comfy/ldm/minimax/model.py`):
   - `_mod_row` indexes the fp32 table before casting (:256), about 477 MB fp32 per call, 300 calls per step, on masked video runs. Fix: `vecs.to(dtype)[row]`. About 0.5-0.7 s/step there.
   - Modulation is norm, then `mul_`, then `add_` (:259-263). Fix: `torch.addcmul(..., out=)`, or `ck.rms_adaln` with the norm weight folded in (seedvr pattern; cast scale/shift to x's dtype, see the kitchen adaln NaN trap). About 3-5% of a step.
   - Condition rows are re-patchified and re-noised on the CPU every step (:567-593). Fix: build once through `extra_conds`.
   Upstream.
7. **H3 TE prefix cache memory (fork code).** The fp32 KV is about 0.4 MB per prefix token, allocated for all 50 layers on the GPU during a miss and kept in RAM afterwards: about 0.4 GB for one 1024² reference, 6.6 GB for a 15 s ref2va video. Fix: fall back to the plain path above a size budget (about 2 GB) at the existing fallback check (`minimax.py:268`). Also decide whether a cache that lives across executions should stay, since AGENTS.md forbids that pattern.
8. **WSL pin cap (fork code).** 0.4 x 78 GB = 31 GB, per process. H3 TE + DiT need about 37 GB, so pins churn on every prompt change, and two servers can together pin 62 GB. Measure the real ceiling (M4), then size the cap from it and leave room for the second server.
9. **Krea 2** (`comfy/ldm/krea2/model.py`): no `comfy.model_prefetch` in the block loop; the text adapter (`txtfusion`, `txtmlp`) runs every step although it depends only on the prompt (move it to `extra_conds`); a custom fp32 RMSNorm (:24-35, about 0.3 s/step at 4 MP); `repeat_interleave` GQA instead of `enable_gqa`; einops. Upstream.
10. **Smaller ones:** one `.item()` host sync per token in `BaseGenerate` (`llama.py:1294`, 3-5% for the non-MTP int8 enhancer); cached Qwen steps `torch.cat` the whole prefix K/V per block (`qwen_image21/model.py:218-225`, 0.1-0.2 s/step); the MTP verify recomputes RoPE although `ftab` exists (`qwen35.py:1091`); the linear-attention prefill runs a Python loop per row (`qwen35.py:298`, under 0.3%).

## Phase 3: cleanup

- `free_model_pins` (fork, `model_management.py:677`) syncs all offload streams on every call once a second GPU has been used, even when nothing is freed. Sync only right before the first pin is actually freed.
- `LowVramPatch` stores `convert_func` and `set_func` and never reads them (`model_patcher.py:178-182`).
- SAM3 checkpoints log "No VAE weights detected, VAE not initalized" on every load.
- Multi-GPU only: `ensure_pin_budget`, `free_registrations` and `HostWriter` pin calls run outside `PIN_LOCK`, and the lock spans whole casts, so two GPUs take turns. Only worth doing if multi-GPU Stage 2 goes ahead.
- Not doing: removing `BaseGenerate`'s unused `min_tokens` parameter, because RulZ Generate Text passes it.

## Measurements to take first

- **M1** Qwen sampler: timestamps at `writable_models` entry, the first `_forward` and each step, to explain the 27-40 s before the first counted step (likely the fill step plus K/V pinning) and to size item 2.1.
- **M2** Enhancer: steps, tokens/step, draft_ms and verify_ms at the end of `_generate_mtp`.
- **M3** Enhancer: per-layer time of the 16 group-size-32 w4a8 layers vs the group-size-16 ones; kitchen only packs g16 for the small-M kernel. If they are slow, re-quantize those layers at g16.
- **M4** WSL: register 1 GB chunks until `cudaHostRegister` fails, and time it.
- **M5** Qwen TE encode: vision tower vs LM time per reference, and the effect of TF32.

## Suggested order

1. Phase 0 (minutes), then re-time one Qwen edit run as the new baseline.
2. Phase 1 items 1-4 and 8: small, user-visible, each its own PR.
3. M1 and M2, then Phase 2 items 1 and 3, which are the biggest wins for these workflows.
4. Phase 2 items 2, 5 and 6 (contained changes with benchmarks), then 4 once M5 says it is worth the quality check.
5. The rest as time allows.
