# Windows 四 T4 H3 张量并行源码调研

更新：2026-12-03。目标服务器当前不可连接。本报告区分源码事实、容量推算、本机验证和待实测事项；不宣称四卡视频生成或加速已经验收。

## 1. 技术结论

继续采用单进程、每卡一个计算 stream、CPU pinned memory 交换的四路张量并行。当前实现确实把 QKV、Attention heads、输出投影、FC1、FC2 的矩阵运算分给四卡，算法上符合本项目目标。Windows 无 NCCL、无 P2P 并不妨碍这个执行方式，但通信会限制可达到的加速比。

当前实现属于“INT8 ConvRot 权重分片存储，逆旋转解量化后 FP16 GEMM”。它不是官方动态 INT8 激活量化执行的逐位等价实现。应先验证真实 checkpoint、Turbo 和短视频质量，再考虑保留官方 INT8 语义的优化路径。不能把双卡项目的速度按卡数线性外推。

## 2. 已核对的版本与源码

下列仓库已用 Git 读取真实源码并核对 commit；本轮读取时 HEAD 与此前记录一致，未发现必须追赶的新提交。

| 来源 | 固定版本 | 具体证据及用途 |
| --- | --- | --- |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI/tree/4ff9e8438fef74e5953a852e9ce22b738f0c837a) | v0.47.0 / `4ff9e843` | `comfy/ldm/minimax/model.py`：Attention、DiTBlock、MiniMaxH3Model；`model_detection.py`：按 checkpoint 推断结构；`ops.py`：量化加载；`lora.py`：H3/PDD key 映射 |
| [Kaggle MultiGPU](https://github.com/MrKK4/ComfyUI-MultiGPU-Kaggle/tree/844bbb503e7f80f8d50500f66fb6492a96f898cc) | `844bbb50` | `h3_tensor_parallel.py`：单进程 TP2、行列分片、CPU pinned 交换、LoRA 旁路、释放与检查；最接近本项目通信约束 |
| [minimax-h3-2xt4](https://github.com/chinokikiss/minimax-h3-2xt4/tree/35b830b3c68aa5da0428daf5b9e7811b41664023) | `35b830b3` | `patches/comfy_tp_runtime.py`：持久双进程与 NCCL；`tp_dit.py`、`optimized_tp.py`：INT8 投影及跨 rank 统一激活 scale |
| [MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU/tree/37a73feda5804045e4f39d8c640905d62a2169d1) | `37a73fed` | `distorch_2.py`：修改全局 `ModelPatcher.partially_load`，主要解决权重放置；需验证与 TP4 实例替换的共存 |
| [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen/tree/6022b48b7e39fdd31f0124de268a8267af46d4e0) | v0.2.42 / `6022b48b` | `backends/eager/quantization.py`、`tensor/int8_utils.py`：解量化与旋转；安装包 `backends/cuda/__init__.py`：Turing INT8 路由和设备约束 |

ComfyUI、两个 MultiGPU 仓库为 GPL-3.0；Kitchen 为 Apache-2.0。`minimax-h3-2xt4` 根目录未发现统一 LICENSE，不据此假定允许复制。以上是算法和接口调查，本轮没有复制其实现到插件。后续若直接复用第三方实现，仍需按具体文件检查许可及分发义务。

## 3. 不能直接搬用双卡运行时的原因

`minimax-h3-2xt4/patches/comfy_tp_runtime.py` 明确调用 `dist.init_process_group('nccl', ...)`，并在不支持 NCCL 时拒绝物理 TP2。设置 `NCCL_P2P_DISABLE=1` 只是禁用 NCCL 的 P2P 传输，不会把 NCCL 依赖变成 Windows CPU 通信。

平台依据另见 [PyTorch 2.15 distributed 文档](https://docs.pytorch.org/docs/2.15/distributed.html)；设备计算能力和接口规格参考 [NVIDIA T4 官方页](https://www.nvidia.com/en-us/data-center/tesla-t4/)。多 stream 的依赖与分配生命周期参考 [PyTorch CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html)，优化通信时需要同时处理执行依赖和缓冲复用时机。

该项目 README 的已验收依赖是 Torch 2.11.0+cu128、Kitchen 0.2.37、TileLang 0.1.13，与目标服务器不同。它自报的完整 Turbo 双 T4 结果可以作为算法可行性的线索，不能作为本插件、Windows 或 cu132 的验证证据。其 Windows 单 GPU preview 也不能证明物理 TP2 在 Windows 可用。

Kaggle 实现使用单进程和主机中转，值得继续借鉴通信缓冲复用、生命周期管理和分片检查的设计。其 INT8 算子、双卡常驻策略、预取与全局集成不能直接按 TP=4 替换常量后就视为正确。

## 4. H3 实际维度与四路切分

官方构造函数默认 `H=5376`（残差宽度）、`I=56×128=7168`（Attention 内部宽度）、`F=14336`（MLP 中间宽度）、50 个 DiT block。**H 和 I 不相等。** 模型检测会从文件形状覆盖这些默认值，实际 FL2VA pruned 文件尚未读取，不能仅凭文件名确定尺寸或层数。

| 投影 | 默认完整形状 `[输出, 输入]` | 每卡形状 | 切分方式 |
| --- | --- | --- | --- |
| QKV | `[21504, 5376]` | `[5376, 5376]` | Q/K/V 各取 14 个完整 head，再按本地 Q/K/V 拼接 |
| Attention out | `[5376, 7168]` | `[5376, 1792]` | 输入列，每卡自己的 14 个 head；四路输出求和 |
| FC1 | `[28672, 5376]` | `[7168, 5376]` | gate/up 各取 3584 行；本地执行 SwiGLU |
| FC2 | `[5376, 14336]` | `[5376, 3584]` | 输入列；四路输出求和 |

QKV 不能把整个 21504 行简单四等分，否则 rank 获得的 Q/K/V 比例和 head 排布会错误。FC1 同理必须分别切 gate 与 up。当前 `split_projection(output_groups=3/2)` 按这两个 packed 轴分片。

默认 ConvRot256 下，QKV/FC1 的输入宽 5376=21×256；Attention out 的本地输入宽 1792=7×256；FC2 的本地输入宽 3584=14×256。旋转组均完整保留。列切分不能把每个 256 通道组再次拆开。逐输出行 scale 跟随输出行切分，输入列切分保留原输出行 scale；标量 scale 保持广播。

## 5. 数值语义与后续 INT8 路线

当前 `decode_weight` 使用 Kitchen 的 `dequantize_int8_convrot_weight_dtype`，再进行 FP16 GEMM。它保留 checkpoint 权重的 INT8 值、scale 和组内逆旋转；省略动态激活量化造成的舍入、裁剪及量化误差。CPU 对照对象是官方 block 加解量化 FP32 权重，不能称为“官方 INT8 block 等价”。

残差、调制和 CPU SUM 使用 FP32；SwiGLU 的 SiLU 与乘积用 FP32；out/FC2 的输入除以 64，FP16 投影之后在 FP32 乘回 64。这些措施降低溢出风险，但不能证明真实 Turbo 激活范围始终安全。最后一层残差有限值检查也不能检查色彩、时序或音频是否有效。

如果改为真正 INT8 激活 GEMM：QKV/FC1 在各卡拿到相同完整输入，可独立得到相同量化 scale；out/FC2 的输入已经分片，不能各自用局部最大值生成独立 scale 后直接相加 INT32 输出。需要统一每行量化 scale（如跨卡求 MAX），再按共同尺度量化和归约，或保留完整输入的官方量化路线。`optimized_tp.py/global_row_quantize` 正是在处理这个问题；移植时不能省略这一步。

T4 的计算路线保持 FP16/FP32。仓库里的 NVFP4 Qwen 文本编码器和 INT8 VAE 由官方路径处理，DiT TP4 成功不等于它们在该环境中已验收。后续分别验证，避免把文本编码或 VAE 失败误归因于 DiT 并行。

## 6. 显存与主机内存估算

以下仅按上面的默认结构计算，单位使用 MiB/GiB；不代表实际 pruned 文件或实测峰值。

四个大投影每 block 的 INT8 权重为 `H×(4I+3F)=385351680` 字节，即 367.5 MiB。50 block 四路分片后每卡约 **4.486 GiB**，未计 scale、LoRA、CUDA context、激活和剩余官方模块。

当前每次使用时临时解量化：每卡 QKV 55.125 MiB，out 18.375 MiB，FC1 73.5 MiB，FC2 36.75 MiB。MLP 同时持有两个解量化矩阵，至少 110.25 MiB。这些只是目标 FP16 张量，Kitchen eager/CUDA 后端可能有额外临时工作区。

令 packed token 数 S=16384：GPU0 一个 `[S,H]` FP32 残差为 336 MiB；每卡完整 QKV 缓冲 168 MiB；每卡 Attention 输出 56 MiB。GPU0 还持有归一化、调制、行投影结果和官方模块，因此四卡压力不会完全相等。

本轮在 Attention 行投影结束后释放其输出，并在下一阶段前释放已用归一化张量和投影结果，缩短活跃区间。这样可以降低活跃显存，不能保证 `nvidia-smi` 的 reserved/cache 立即下降。没有目标设备实测，暂不报告节省多少显存。

另一个必须核对的容量项是 AdaLN：如果真是 50 层、完整 `18H×2688`、FP32，其权重单独约 48.45 GiB。pruned/curve-form checkpoint 可能使用小得多的时间嵌入基；官方也支持量化与卸载。必须读实际文件或加载实例后确认，不能把“四个大投影约 18 GiB”当成完整模型大小。96 GiB 主机内存仍需容纳原加载张量、分片副本、非量化模块、文本编码、系统及文件缓存。

## 7. 通信量和性能上限

当前每 block 两次完整输入广播、两次行投影归约。设一份 `[S,H]` 的元素数为 SH，广播源和投影 partial 为 FP16，归约结果为 FP32：

- 一次广播：GPU0→CPU `2SH` 字节，加 CPU→四卡 `8SH`，合计 `10SH`。
- 一次归约：四卡→CPU `8SH`，CPU→GPU0 `4SH`，合计 `12SH`。
- 两个阶段共 `44SH` 字节，另加 RoPE/norm 权重广播及主机内存求和读写。

S=16384、H=5376 时，名义 CPU↔GPU 复制约 **3.609 GiB/block**，50 层约 **180.469 GiB/DiT forward**，未计 CFG 额外 forward。这个量还包括 GPU0 经过 CPU 再回到自己的冗余广播；PCIe 拓扑和多卡总线竞争会影响实际耗时。

已有服务器 64 MiB/卡的 30.47 ms 通信记录发生在 GPU0 同时生成视频时，且测试负载和当前 FP16→FP32 归约不一定相同，不能据此给出整段采样耗时。

四个 stream 允许排队并发，不证明计算与通信有效重叠。当前是同步基线。按当前代码，每 block 解量化所有大投影，每个 DiT forward 约产生全模型 INT8 投影权重两倍大小的 FP16 解码数据；这会消耗额外带宽和算力。性能瓶颈需分开记录解量化、GEMM、SDPA、复制、CPU SUM 和非 TP 模块。

## 8. Attention、LoRA 与插件共存

SDPA 优先探测 memory-efficient backend。T4/Windows 实际构建若不支持，则各卡仍计算自己的 head，并沿 query 轴分块、保留完整 K/V。该路径保持完整稠密 Attention 语义，但计算量仍为 O(S²)。64 MiB 预算只是单份 FP32 score 形状估算，softmax、中间张量、K/V 类型转换和工作区使总峰值更高；它不是整次 Attention 的显存硬上限。

模型内置 LoRA 使用 FP32 两因子旁路：列并行切 up 的 packed 输出轴；行并行切 down 的输入轴。投影外 LoRA 交给原 ModelPatcher。DoRA、LoCon mid、复杂重排明确拒绝。外接 LoRA 节点不能恢复已经移除的投影参数，应按 README 使用加载节点的 LoRA 入口。

官方 H3 key 映射含 PDD 输出头的 offset 处理，ModelPatcher 还支持 shape-changing patch。真实 Turbo 文件是否包含普通两因子、reshape、额外输出头，尚未读取；“8step”或“bf16”文件名不能证明适配。先用真实文件检查全部 key、形状和加载日志，再按对应官方工作流验证 sigma/步数/输出头。

本插件替换加载模型实例的 `dit/double_block`，没有新增全局 monkey patch。但已安装 MultiGPU 的全局 `ModelPatcher.partially_load` 改写仍会作用于实例加载。必须分别验证单独安装与共存；稀疏 Attention 或覆盖同一 block replace 的插件不在当前支持范围。

## 9. 本轮改动与证据

- 缩短 block 中 Attention 输出、归一化和行投影结果的生命周期；采样开始打印各卡 INT8 shard 与 LoRA 的存储需求，明确不含激活和剩余模块。
- CPU 集成用例从微小等宽 block 扩展为 `H=64,I=128,F=128,S=1031`，覆盖不同宽度、跨 1024 行边界、部分 RoPE、逐行 scale 和四投影 LoRA。
- 新增显式 `python -m tests.test_comfy_integration --cuda`：要求四张 SM75 和 native allocator；使用 ConvRot256、head_dim128、两次 block forward、重复采样、模拟采样中断及恢复，走生产 `sample` 包装器和真实 HostExchange。它是合成 block 测试，不能替代真实模型视频验收。
- `Start-H3TP4.ps1 -SmokeTest` 依次运行基础算子和上述 block 测试，并临时提供 ComfyUI PYTHONPATH。

本机为单张 RTX 4060 Ti，本轮使用 Python 3.11.9、PyTorch 2.15.0+cpu、ComfyUI v0.47.0、Kitchen 0.2.42 执行 CPU 用例。6 项测试通过。长序列对照采用逐元素 atol/rtol=0.004 及相对 RMSE<0.002；此前小用例的 0.002 逐元素阈值在扩大数据后有 2/65984 元素超出（最大绝对差 0.002827），此处明确记录阈值调整。四卡 CUDA 用例已编写，当前未执行。

## 10. 下一阶段顺序

1. 服务器可用后，固定仓库 commit，先执行基础算子与合成 block 四卡测试；失败先区分 Kitchen ABI、SDPA 后端、通信和数值问题。
2. 读取实际 FL2VA pruned 结构及 Turbo LoRA，记录 H/I/F、层数、ConvRot group、scale 形状、AdaLN 形式和 LoRA 匹配数量。禁止静默跳过投影或回退单卡。
3. 从同一已知可运行官方工作流开始，固定输入、seed、分辨率和帧数，先短片。保留同次采样四卡 QKV/out/FC1/FC2 计数、CUDA 时间、完整 block 覆盖日志、可播放视频和音频；与官方基线检查质量。
4. 验证重复排队、中断后恢复、LoRA 开关与现有 MultiGPU 共存；记录 GPU0–3 各自峰值与 CPU 内存。
5. 正确性和短片质量过关后再优化：先测瓶颈；优先复用有完成事件保护的 pinned 缓冲、消除 GPU0 自广播，再考虑双缓冲重叠与逐层解量化缓存。若数值质量不合格，优先实现全局 scale 一致的 INT8 路径，不先追求吞吐。

当前没有服务器访问、模型文件、真实工作流或新实机日志，因此这些步骤保持待验证。没有新增可宣称的四卡加速比或视频成功率。
