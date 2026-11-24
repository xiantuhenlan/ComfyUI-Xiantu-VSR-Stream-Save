"""Frame-at-a-time RelayVSR Flash orchestration, without a full IMAGE output.

Keeps the core decoder's keyframe conditioning, overlap and causal history.
Uses only ComfyUI core model APIs, never another custom node/plugin.
"""
from __future__ import annotations


def validate_decoder(vae, samples, images):
    vae.throw_exception_if_invalid()
    decoder = vae.first_stage_model
    required = ("grid_rope", "prepare_condition", "decode_frame", "decode_output_shape")
    if not all(callable(getattr(decoder, name, None)) for name in required) or not hasattr(decoder, "latent_stride"):
        raise ValueError("请连接 RelayVSR Flash x2/x4 解码器，与 RelayVSR 采样模型的放大倍数保持一致；不是 H3 视频 VAE。")
    if not isinstance(samples, dict) or "samples" not in samples:
        raise ValueError("请连接 RelayVSR 采样后的 Latent")
    latent = samples["samples"]
    if (latent.ndim != 5 or images.ndim != 4 or images.shape[0] < 1 or images.shape[-1] < 3
            or latent.shape[0] < 1 or latent.shape[2] < 1):
        raise ValueError("RelayVSR Latent 或原始视频帧形状无效")
    # Shape check is the core decoder's own check, including x2/x4 matching.
    shape = tuple(decoder.decode_output_shape(latent.shape, lq_images=images))
    if len(shape) != 5 or shape[1] != 3:
        raise ValueError("RelayVSR 解码器输出形状无效")
    return shape


def rgb8(frame, contiguous=True):
    import torch
    # Same SDR 8-bit quantization as CreateVideo/SaveVideo. Only one frame
    # crosses to CPU; no FP32 full-video host tensor ever gets allocated.
    image = (frame * 255).clamp(0, 255).to(dtype=torch.uint8).to(device="cpu")
    return (image.contiguous() if contiguous else image).numpy()


def iter_relay_frames(vae, samples, images, detail, guard, telemetry=None):
    import torch
    import torch.nn.functional as F
    from comfy import model_management as mm
    from comfy.ldm.wan.model_vsr import relay_keyframes
    from contextlib import nullcontext
    from .video_writer import encoder_reserve_bytes
    def phase(label, key=None, announce=True):
        return telemetry.phase("解码", label, key, announce) if telemetry else nullcontext()

    shape = validate_decoder(vae, samples, images)
    batches, _, frames, out_h, out_w = shape
    decoder = vae.first_stage_model
    latent = samples["samples"]
    # The encoder has a bounded 8-frame lookahead and two worker threads.
    # Budget for that queue plus RGB conversion, AVFrame and scratch space.
    encoder_reserve = encoder_reserve_bytes(out_w, out_h)
    if str(vae.device).split(":")[0] == "cpu":
        encoder_reserve += int(vae.memory_used_decode(latent.shape, vae.vae_dtype))
    guard.checkpoint(encoder_reserve, "加载 VSR 解码器")
    device_context = getattr(mm, "cuda_device_context", None)
    if device_context is None:
        from contextlib import nullcontext
        context = nullcontext()
    else:
        context = device_context(vae.device)
    with torch.inference_mode(), context:
        memory = vae.memory_used_decode(latent.shape, vae.vae_dtype)
        from contextlib import nullcontext
        try:
            from comfy.model_prefetch import pause_malloc_graph
        except ImportError:
            pause_malloc_graph = nullcontext
        with phase(f"加载 Flash 解码器到 {vae.device} · {vae.vae_dtype} · 预计工作显存 {memory / 1024 ** 3:.2f} GiB", "模型加载"):
            with pause_malloc_graph():
                mm.load_models_gpu([vae.patcher], memory_required=memory, force_full_load=vae.disable_offload)
        guard.checkpoint(encoder_reserve, "解码并保存")
        output_dtype = vae.vae_output_dtype()
        keys = relay_keyframes(frames)
        completed = 0
        if telemetry:
            telemetry.note(f"解码器就绪 · 关键帧 {len(keys)} 个 · 输出 {out_w}×{out_h}"
                           f" · 单批 {frames} 帧 · 批数 {batches} · RGB 队列最多 2 帧")
        for batch in range(batches):
            with phase(f"批次 {batch + 1}/{batches}：传输 Latent 并准备位置编码", "Latent与位置编码"):
                x = latent[batch:batch + 1].to(device=vae.device, dtype=vae.vae_dtype)
                height, width = x.shape[-2:]
                freqs = decoder.grid_rope(0, height, width, x.device)
                freqs_past = decoder.grid_rope(-1, height, width, x.device)
            with phase("准备首个关键帧条件（首次调用可能需要初始化）", "关键帧条件"):
                start = decoder.prepare_condition(x[:, :, 0], freqs)
            for window, (first, last) in enumerate(zip(keys, keys[1:] or keys)):
                # The codec queue is already counted in process memory once
                # initialized. Reserve only new window/frame work here, not a
                # second copy of the entire encoder budget every window.
                reserve = out_h * out_w * 6
                if str(vae.device).split(":")[0] == "cpu":
                    reserve += (last - first + 1) * images.shape[1] * images.shape[2] * 3 * 4 * 3
                guard.checkpoint(reserve, "解码并保存")
                with phase(f"窗口 {window + 1}/{max(1, len(keys) - 1)} · 原始帧 {first}～{last}：准备相邻关键帧条件", "关键帧条件"):
                    end = decoder.prepare_condition(x[:, :, min(window + 1, len(keys) - 1)], freqs)
                condition = list(zip(start, end))
                history = [None] * len(decoder.backbone.blocks)
                with phase(f"窗口 {window + 1}：传输低清帧与边缘对齐", "低清帧传输", False):
                    lr_window = images[first:last + 1].to(device=vae.device)[..., :3].movedim(-1, 1) * 2.0 - 1.0
                    lr_window = F.pad(lr_window, (0, width * decoder.latent_stride - images.shape[2],
                                                 0, height * decoder.latent_stride - images.shape[1]), mode="replicate")
                for offset, frame_index in enumerate(range(first, last + 1)):
                    guard.checkpoint(out_h * out_w * 6, "解码并保存")
                    with phase(f"窗口 {window + 1} · 原始帧 {frame_index}：Flash 解码调用", "逐帧解码调用", False):
                        decoded, history = decoder.decode_frame(lr_window[offset:offset + 1], x.dtype,
                                                                freqs, freqs_past, condition, history, detail)
                    # Decode overlapping keyframes to seed history, just as the
                    # core does; write each output frame exactly once.
                    if window == 0 or frame_index > first:
                        with phase(f"第 {completed + 1} 帧：像素归一化", "像素归一化", False):
                            pixels = decoded[..., :out_h, :out_w].add_(1.0).div_(2.0).clamp_(0.0, 1.0).to(output_dtype)
                        completed += 1
                        if telemetry:
                            telemetry.mark_decoded(completed)
                        yield pixels[0].movedim(0, -1)
                        del pixels
                    del decoded
                start = end
                del lr_window, history, condition
            del x, start, end, freqs, freqs_past
