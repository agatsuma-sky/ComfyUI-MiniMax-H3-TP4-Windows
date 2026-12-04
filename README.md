# ComfyUI MiniMax H3 TP4 for Windows

在一台原生 Windows 主机上，用四张 Tesla T4 对同一个 MiniMax H3 视频采样的 DiT Attention 和 MLP 执行张量并行。当前分支 `develop/tp4-windows` 提供待服务器验收的实现和脚本。

## 安装与启动

在 GPU 服务器上停止 ComfyUI，从具备仓库访问权限的 PowerShell 执行。以下命令沿用 `D:\MiniMax-H3\ComfyUI` 和 `D:\MiniMax-H3\.venv`。

```powershell
git clone --branch develop/tp4-windows https://github.com/agatsuma-sky/ComfyUI-MiniMax-H3-TP4-Windows.git
Set-Location .\ComfyUI-MiniMax-H3-TP4-Windows
powershell -ExecutionPolicy Bypass -File .\scripts\Deploy-H3TP4.ps1
$start = 'D:\MiniMax-H3\ComfyUI\custom_nodes\ComfyUI-MiniMax-H3-TP4-Windows\scripts\Start-H3TP4.ps1'
powershell -ExecutionPolicy Bypass -File $start -SmokeTest
powershell -ExecutionPolicy Bypass -File $start
```

更新时在已有源码目录重新执行 `Deploy-H3TP4.ps1`，记录它打印的 `Previous commit`。回滚与首次安装后停用分别用以下命令，执行前先停止 ComfyUI。

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\Deploy-H3TP4.ps1 -RollbackCommit '<Previous commit>'
# 首次安装后的停用。将插件移到 custom_nodes 目录外。
Move-Item -LiteralPath 'D:\MiniMax-H3\ComfyUI\custom_nodes\ComfyUI-MiniMax-H3-TP4-Windows' -Destination 'D:\MiniMax-H3\ComfyUI-MiniMax-H3-TP4-Windows.disabled'
```

启动脚本使用原生 CUDA allocator 及 `--cuda-device all --disable-cuda-malloc --disable-comfy-compiler`。禁用 Comfy 编译器用于避免跨四个 CUDA 设备的执行进入单设备分配图。

若服务器同时装有 `ComfyUI-MultiGPU`，且堆栈在 `p2p_registry.py` 加载 `libcudart.so` 时失败，先停止 ComfyUI，再在已安装的插件目录运行 `powershell -ExecutionPolicy Bypass -File .\scripts\Start-H3TP4.ps1 -TP4Only`。本次启动只加载 TP4 自定义节点，ComfyUI 内置节点照常加载。此选项适用于官方 H3 工作流的隔离验收。

`-SmokeTest` 先验证基础算子，再用合成 H3 block 运行真实四卡采样包装器、ConvRot256、分块投影、LoRA、重复采样和中断恢复。目标服务器已通过这两轮测试。真实 H3 权重和视频输出需通过后续工作流验收。

## 工作流

1. 打开可用的官方 H3 视频工作流。用 `UNETLoaderH3TensorParallel4` 替换原扩散模型加载节点，连接其 `MODEL` 输出，选择 `minimax_h3_fl2va_pruned_int8_convrot.safetensors`。
2. 如使用 FL2V Turbo，把 LoRA 放在 `models/loras`，在 TP4 节点内选择文件及强度，并移除工作流原来的模型 LoRA 节点。TP4 节点会在移除核心投影前读取 LoRA，并将两因子增量按对应轴切分。实际 Turbo 文件尚待服务器验证。
3. 保留视频和音频 VAE、文本编码、采样器和导出节点。使用默认稠密 Attention，首轮验收用短片和较低分辨率。
4. 保存该次 `H3 TP4 sample … complete` 日志及输出视频。日志要显示同一个采样内四卡的 QKV、Attention 输出、FC1、FC2 都有执行记录，并包含每张卡首次 QKV 的 CUDA 事件耗时。检查输出可播放且帧有效。四卡合成烟测单独运行，真实生成验收以这两项实际产物为准。

## 实现与本地检查

默认 H3 结构为 56 头、头维 128，FFN 宽 14,336。每卡负责 14 头和 3,584 个 FFN 通道。Q/K/V 以及 SwiGLU 两路各自按输出切分，Attention 输出投影及 FC2 按输入切分。INT8 ConvRot 分片保留完整旋转组及权重尺度。每个 DiT block 内临时解量化，Attention 投影用 FP16，FC1、SwiGLU 和 FC2 用 FP32。分片常驻 INT8，跨卡使用 CPU 锁页内存和 FP32 求和。上游调用仍负责打包、调制、残差门控、采样及解码。

```powershell
python -m unittest discover -s tests -v
```

将 ComfyUI v0.47.0 根目录加入 `PYTHONPATH` 后，同一命令也会运行合成 DiT block 与官方 dequantized reference 路径的对比。

上游版本和已验证范围见 [PROJECT_STATUS.md](PROJECT_STATUS.md)。完整的源码调查、H3 不等宽结构、显存/通信估算、INT8 语义差异及后续验收顺序见 [TP4_RESEARCH.md](TP4_RESEARCH.md)。

模型下载、可导入的图生视频工作流、HTTP API、WorkBuddy MCP 和内网 Web 启动见 [服务部署指南](SERVICE_SETUP.md)。

首次部署可从 [新手全链路部署手册](BEGINNER_DEPLOYMENT.md) 开始，按章节复制终端命令，并参照实际调试记录恢复失败步骤。
