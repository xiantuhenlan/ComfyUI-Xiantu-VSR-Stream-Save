from __future__ import annotations

import logging

from .memory_guard import MemoryGuard
from .run_log import RunLog
from .stream_decode import iter_relay_frames, validate_decoder
from .video_writer import OutputFile, write_video, encoder_reserve_bytes

LOG = logging.getLogger(__name__)


class XiantuVSRDecodeStreamSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae": ("VAE", {"tooltip": "RelayVSR Flash x2/x4 解码器，须与采样模型倍数一致"}),
            "samples": ("LATENT",),
            "images": ("IMAGE", {"tooltip": "与 RelayVSR Conditioning 相同的原始视频帧"}),
            "detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": .01}),
            "fps": ("FLOAT", {"default": 24.0, "min": .001, "max": 120.0, "step": .01}),
            "filename_prefix": ("STRING", {"default": "VSR/闲兔VSR"}),
            "内存保护": (["自动（85%）", "关闭"], {"default": "自动（85%）", "tooltip": "只检查当前 ComfyUI 进程。按物理总内存的 85% 控制本节点新增分配，接近阈值暂停，持续 30 秒不能回落则停止本节点。"}),
        }, "optional": {"audio": ("AUDIO",)},
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "save"
    CATEGORY = "闲兔/VSR"
    OUTPUT_NODE = True
    DESCRIPTION = "RelayVSR Flash 边解码边编码保存，避免整段高清 IMAGE 缓存；独立插件，不调用其他自定义节点。"

    def save(self, vae, samples, images, detail=1.0, fps=24.0, filename_prefix="VSR/闲兔VSR",
             memory_protection="自动（85%）", audio=None, prompt=None, extra_pnginfo=None, **kwargs):
        import folder_paths
        from comfy import model_management as mm
        from comfy.utils import ProgressBar
        from comfy.cli_args import args
        try:
            from comfy_api.input_impl import VideoFromFile
        except ImportError:
            from comfy_api.latest import InputImpl
            VideoFromFile = InputImpl.VideoFromFile

        memory_protection = kwargs.get("内存保护", memory_protection)
        shape = validate_decoder(vae, samples, images)
        count, height, width = int(shape[0] * shape[2]), int(shape[-2]), int(shape[-1])
        progress = ProgressBar(count)
        def status(text):
            LOG.info("[闲兔 VSR 流式解码保存] %s", text)
        guard = MemoryGuard(memory_protection != "关闭", interrupt=mm.throw_exception_if_processing_interrupted, status=status)
        guard.checkpoint(encoder_reserve_bytes(width, height), "准备保存")
        directory, name, counter, subfolder, _prefix = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory(), width, height)
        target = OutputFile(directory, name, counter)
        run = RunLog(count, guard)
        guard.status = run.note
        frames = iter_relay_frames(vae, samples, images, detail, guard, run)
        metadata = {}
        if not args.disable_metadata:
            metadata.update(extra_pnginfo or {})
            if prompt is not None:
                metadata["prompt"] = prompt
        def update(value, total):
            progress.update_absolute(value, total)
            run.mark_written(value)
        try:
            with run:
                run.note(f"准备流式解码保存：{count} 帧 · {width}×{height} · {fps:g} FPS · 内存保护 {memory_protection}")
                run.note("流水线：主线程顺序解码/传输 + 独立 CPU 编码线程 · RGB 队列上限 2 帧 · H.264 CRF18、2线程、lookahead8 保持不变")
                progress.update_absolute(0, count)
                write_video(target.temporary, frames, width, height, count, fps, audio, guard, update, metadata, run,
                            video_batches=int(shape[0]))
                guard.checkpoint(0, "发布完成视频")
                with run.phase("保存", "发布完整视频文件", "文件发布"):
                    target.publish()
                run.note(f"保存完成：{target.path}")
                video = VideoFromFile(str(target.path))
                record = {"filename": target.path.name, "subfolder": subfolder, "type": "output", "format": "video/mp4"}
                return {"ui": {"images": [record], "animated": (True,)}, "result": (video,)}
        finally:
            try:
                frames.close()
            finally:
                target.close()
