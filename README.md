# 闲兔 VSR 流式解码保存

独立的 ComfyUI 插件：`ComfyUI-Xiantu-VSR-Stream-Save`。节点名：**闲兔 VSR 流式解码保存**，类别：`闲兔/VSR`。

将原工作流的 **VSRDecode → CreateVideo → SaveVideo** 换成这一个节点。保留 RelayVSR 的模型加载、Conditioning 和采样节点。

## 接线

| 新节点输入 | 接入内容 |
| --- | --- |
| `vae` | 原来接 VSRDecode 的 RelayVSR **Flash** x2/x4 解码器 |
| `samples` | RelayVSR 采样后的 Latent |
| `images` | 原来接 VSRDecode 的原始低清视频帧，与 RelayVSR Conditioning 使用同一批图像 |
| `audio`（可选） | 原来接创建视频节点的音频。不连接则保存静音视频 |
| `fps` | 原视频帧率，例如 24；不改变速度或自动补帧 |
| `filename_prefix` | 原保存节点的文件名前缀，可直接连接导演台文件名输出 |
| `detail` | 原 VSRDecode 的 detail，默认 1.0 |
| `内存保护` | 默认 `自动（85%）`，只管当前 ComfyUI 进程 |

输出 `VIDEO` 是保存完成的磁盘视频引用，不是整段高清 IMAGE。节点自己保存并预览；正常接法不需要再加保存节点。

支持当前 ComfyUI 核心的 RelayVSR Flash x2/x4。模型与 Flash 解码器的倍数须一致。H3 视频 VAE、SeedVR2 和普通 VAE 不能替代这个 Flash 解码器。

## 内存处理

- 沿用核心解码器的关键帧、相邻关键帧条件、窗口重叠和因果历史；不把每帧当成独立图片重新解码。
- 主线程保持原顺序解码，量化后把 CPU RGB 帧交给独立编码线程；GPU 解码和 CPU 编码可同时推进。RGB 队列上限 **2 帧**，满后阻塞生产者；没有整段高清 float32 缓存，也不把高清图像返回给 ComfyUI 的 IMAGE 缓存。
- H.264 编码采用有界 lookahead 与两个工作线程；默认 MP4、H.264、SDR 8-bit、yuv420p、CRF 18。与原自动保存路线一致的画面参数，编码后的字节不保证完全相同。
- 音频来自输入，按小块封装为 AAC；不运行音频生成模型，不复制整段音频为额外 float32 缓冲。
- 每帧前检查当前 ComfyUI 进程自身内存和预计申请量，以物理总内存的 85% 为阈值。Windows 同时计入工作集和私有提交，防止换页掩盖占用。
- 接近阈值暂停，回落到 82% 以下且余量足够后继续；持续 30 秒无法回落则停止本节点，返回明确错误。可用 ComfyUI 的停止按钮立即中断等待。
- 不扫描、结束或限制其他应用，不修改系统设置，不卸载其他工作流模型。该阈值是本节点的分配保护，不是操作系统对整个 ComfyUI 的硬内存配额；上游模型、输入低清帧和其他线程的分配也属于同一个进程，本节点不能回收它们。

处理中断/报错不会发布不完整视频，不覆盖已有视频；成功封装后才原子发布并返回标准保存结果。控制台输出逐帧处理、内存等待与完成日志，ComfyUI 进度条按实际输出帧更新。

## 阶段日志与速度

加载解码器、准备 Latent/位置编码、准备首关键帧条件、各窗口条件、逐帧解码、单帧传输、CPU编码、原音频封装、刷新尾包、整理MP4索引与发布均有阶段记录。约每3秒输出一次心跳，即使还在模型加载或第一帧初始化，也会显示当前阶段及持续时间。

心跳包含解码帧数、已送入编码器的帧数、RGB缓存深度、端到端帧速率、已用时间、预计剩余时间和当前ComfyUI进程内存。没有完成帧时不编造帧速率或剩余时间。阶段累计是主机调用耗时，并行阶段存在重叠，不作精确GPU内核计时。

并行只用于解码与编码之间，不把有时序依赖的解码帧并行打乱。编码仍为CRF18、两个线程、lookahead8，帧率、尺寸、detail和模型参数不变。编码或磁盘慢时会在两帧队列处施加反压；模型首次加载/编译和Flash本身的解码耗时仍然存在，不承诺固定倍数加速。

## 安装

把本目录完整放到 ComfyUI 的 `custom_nodes` 后重启，再搜索节点名。

只依赖 ComfyUI 核心及其现有 `torch`、`numpy`、`av` 环境。无需安装其他自定义插件，不会自动安装依赖、下载模型或启动额外进程。核心必须具有 RelayVSR Flash；不具备该功能的旧内核需先升级到支持它的版本。

本插件与数字人、漫剧、动作迁移和全功能导演台的代码、注册和运行状态均独立。普通 `VIDEO` 文件输出若被下游节点主动转换为 `IMAGE`，下游仍可能再次解码整段视频；流式接法应直接使用保存结果。

## 发布与更新

版本：`0.1.1`。仓库：`https://github.com/xiantuhenlan/ComfyUI-Xiantu-VSR-Stream-Save`。更新清单：`https://raw.githubusercontent.com/xiantuhenlan/ComfyUI-Xiantu-VSR-Stream-Save/main/plugin_manifest.json`。
完整保留 plugin_manifest.json、pyproject.toml、LICENSE、CHANGELOG.md、integrity 和 tools。
