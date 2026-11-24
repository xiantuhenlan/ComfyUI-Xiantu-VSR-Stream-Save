# Attribution and runtime boundary

Copyright (c) 2026 Xiantu. This plugin is distributed under GPL-3.0; see LICENSE.

RelayVSR Flash frame orchestration follows the keyframe/window/history semantics of the ComfyUI core `comfy/ldm/wan/model_vsr.py` implementation. ComfyUI is GPL-3.0. The RelayVSR project cited by the ComfyUI core is Apache-2.0: https://github.com/kopperx/RelayVSR.

No model implementation, model weights, SDK, third-party custom node, browser workbench or private director state is bundled. All model execution uses the RelayVSR Flash instance supplied through ComfyUI's core VAE port. The plugin does not import or call any other custom plugin.
