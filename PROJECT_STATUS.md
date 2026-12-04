# Windows TP4 开发状态

## 现场视频结果与服务接入

- 现场操作者确认官方 H3 图生视频工作流与 TP4 加载器已成功出片。现场参数和完整采样日志尚未归档。
- 仓库增加固定图生视频 API 工作流、模型下载脚本、本机 HTTP 客户端、WorkBuddy stdio MCP 适配器，以及 ComfyUI 内网监听参数。新入口需在目标服务器与另一台内网客户端复测。

## 四卡烟测反馈

- 服务器上的基础 CUDA 烟测通过，合成 H3 block 的四卡日志均显示 `[4, 4, 4, 4]`。两次前向的数值断言失败，791,808 个元素中有 84 个超出原阈值。
- 本地用相同种子和尺寸复现后，将 FC1、SwiGLU 和 FC2 保持在 FP32，Attention 仍用 FP16。本地集成测试按原阈值通过。
- 目标服务器在 `a8563ce` 上通过修订后的四卡集成烟测。合成 block 的每次成功采样执行两次 DiT forward，四卡各自的 QKV、out、FC1 和 FC2 计数均为 `[4, 4, 4, 4]`。原数值阈值、重复采样及模拟中断后恢复均通过。

## 2026-12-03 续研

- 目标 GPU 服务器暂不可连接，按用户要求继续源码调查和本地开发。[详细调研](TP4_RESEARCH.md) 已核对四个参考仓库的固定 commit、NCCL 平台限制、H3 的 H=5376/I=7168 不等宽结构、ConvRot 切分、INT8 激活全局 scale、LoRA/PDD 与容量风险。
- 缩短 block 临时张量生命周期；增加各卡 shard+LoRA 存储日志，不将其作为总显存需求。
- CPU 集成测试增加不等宽结构、1031 token 和跨分块边界覆盖。本机 Python 3.11.9 / PyTorch 2.15.0+cpu / ComfyUI v0.47.0 / Kitchen 0.2.42 下 6 项测试通过；本机 GPU 为单张 RTX 4060 Ti，本轮没有执行 CUDA 测试。
- 新增完整合成 H3 block 四卡集成入口，启动脚本烟测会调用它，覆盖生产 HostExchange、ConvRot256、LoRA、重复采样和中断恢复。此入口以及真实 checkpoint/Turbo/视频输出仍待服务器验收。

## 已实现

- 单进程四 CUDA stream。每张卡计算所属的 QKV、稠密 Attention、Attention 输出投影分量、FC1 和 FC2 分量。
- 按 H3 模型实例读取 DiT 结构及 ConvRot 量化参数。按 CPU 锁页内存分发和回传，FP32 CPU SUM 回到 GPU0。
- 节点仅替换加载实例的 DiT blocks，使用 ComfyUI 的 `patches_replace` 和 `OUTER_SAMPLE`，并在采样结束释放 GPU 上的 INT8 参数副本。
- 支持在加载节点内指定普通两因子 LoRA。其他模块的匹配权重由 ComfyUI ModelPatcher 处理。

## 验证进度

- 开发机已通过 CPU 数值测试，覆盖 QKV 排布、标量与逐行 scale、FC1/SwiGLU/FC2、旋转组边界、LoRA 因子轴及分块 Attention。
- ComfyUI v0.47.0、PyTorch 2.15.0+cpu 和 comfy-kitchen 0.2.42 下，已用实际节点加载合成 ConvRot 和 LoRA 文件，并验证分片 DiT block 与官方块的解量化参考输出在误差阈值内。CUDA 通信由 CPU 测试替身提供。
- 开发机 RTX 4050 上使用单张物理显卡、四个 CUDA stream 验证了锁页广播与重复归约。PowerShell 安装、更新和回滚已使用本地临时 Git 仓库跑通。
- 目标服务器已通过基础算子及合成 H3 block 四卡烟测。
- 初次真实采样在 `ComfyUI-MultiGPU` 的 DLPack guard 中触发 Linux `libcudart.so` 加载失败。`-TP4Only` 可隔离该全局补丁，现场随后出片。独立的 Turbo、音轨和旧 MultiGPU 插件同进程共存仍待确认。

## 上游源码与许可

| 项目 | 检查版本 | 参考范围 |
| --- | --- | --- |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI/tree/4ff9e8438fef74e5953a852e9ce22b738f0c837a) | v0.47.0 · `4ff9e843` · GPL-3.0 | H3 数据布局、ComfyUI 模型实例加载和替换接口 |
| [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen/tree/6022b48b7e39fdd31f0124de268a8267af46d4e0) | v0.2.42 · `6022b48b` · Apache-2.0 | ConvRot 解量化及部分旋转维数的 RMSNorm/RoPE 应用 |
| [ComfyUI-MultiGPU-Kaggle](https://github.com/MrKK4/ComfyUI-MultiGPU-Kaggle/blob/844bbb503e7f80f8d50500f66fb6492a96f898cc/h3_tensor_parallel.py) | `844bbb50` · GPL-3.0 | 双卡 ConvRot 行列分片、CPU 交换及 FP32 残差设计 |
| [minimax-h3-2xt4](https://github.com/chinokikiss/minimax-h3-2xt4/tree/35b830b3c68aa5da0428daf5b9e7811b41664023) | `35b830b3` · 根目录未见统一许可证 | TP2 操作符、双卡工作流及 LoRA 兼容约束 |
| [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU/blob/37a73feda5804045e4f39d8c640905d62a2169d1/distorch_2.py) | `37a73fed` · GPL-3.0 | DisTorch2 的权重放置和全局 ModelPatcher 修改 |

插件代码依据这些接口和算法自行实现。没有纳入上述参考仓库的源码文件。

## 风险与范围

- Attention FP16 和 MLP FP32 GEMM 对原始量化权重先做 ConvRot 逆旋转，省去了官方动态 INT8 激活量化。需检查固定种子的短片输出。FP32 MLP 会增加临时显存、通信和计算开销，实测待复跑。GPU0 上保留官方 token refiner、调制及输出头，VAE 和文本编码沿用官方路径。
- 稠密 SDPA 优先使用 memory-efficient kernel。若目标构建或当前张量不支持该 kernel，各 GPU 仍执行自己的 Attention 头，并沿查询轴切块，保持完整的键和值。长序列可能触及显存或时间上限。首版同步执行 GPU 间交换。
- LoRA 内置加载路径适用普通两因子权重。稀疏 Attention 或替换同一组 DiT blocks 的节点超出当前验证范围。
