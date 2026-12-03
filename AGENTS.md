# 项目初始化与 MiniMax H3 TP4 开发任务

你是本项目的核心开发工程师。请负责实现 Windows 原生环境下 MiniMax H3 的四卡张量并行推理插件。

## 1. 项目目标

实现 4 张 NVIDIA Tesla T4 同时参与同一个 MiniMax H3 视频生成任务的核心矩阵计算。

必须是真正的 Tensor Parallelism，而不是 DisTorch2 式的多卡权重存储或显存卸载。

首要目标是尽快跑通完整的四卡并行推理，性能优化放在后续阶段。

## 2. 开发与部署环境

当前 Codex 所在电脑是开发机，实际 GPU 服务器是另一台 Windows 主机。两者通过 GitHub 私有仓库同步代码。

目标服务器环境：

- Windows 原生部署，不接受 Linux 或 WSL2。
- 4× NVIDIA Tesla T4，SM 7.5。
- 每张卡约 15 GiB 可用显存。
- 系统内存约 96 GiB。
- NVIDIA Driver 597.30。
- Python 3.12.9。
- PyTorch 2.15.0+cu132。
- ComfyUI 0.47.0。
- comfy-kitchen 0.2.42。
- ComfyUI 安装目录：D:\MiniMax-H3\ComfyUI。
- Python 环境：D:\MiniMax-H3\.venv。
- 四张 GPU 之间 P2P 全部为 False。
- 必须使用 native CUDA allocator，禁用 cudaMallocAsync。
- ComfyUI 必须使用 --cuda-device all --disable-cuda-malloc 启动。

现有模型：

- minimax_h3_fl2va_pruned_int8_convrot.safetensors
- qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
- minimax_h3_video_vae_int8_convrot.safetensors
- minimax_h3_audio_vae_fp32.safetensors
- minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors

## 3. 已完成的实机测试

以下测试均已在目标服务器通过，不需要重复进行大量基础硬件测试：

- 四卡 CUDA 设备识别。
- 四卡 FP16 矩阵乘法。
- 单进程四卡并发计算。
- CPU 锁页内存 D2H/H2D 数据交换。
- CPU 四路求和与结果广播。
- 16 MiB、64 MiB 每卡分块通信测试。

64 MiB 每卡通信实测：

- D2H：10.64 ms。
- CPU SUM：8.11 ms。
- H2D：11.72 ms。
- 总通信耗时：30.47 ms。

测试期间 GPU0 仍在执行视频生成，因此这些数据不是空闲状态下的最终性能基准。

## 4. 参考项目

优先研究以下项目的真实源码、提交版本及许可证：

https://github.com/MrKK4/ComfyUI-MultiGPU-Kaggle

https://github.com/chinokikiss/minimax-h3-2xt4

https://github.com/pollockjj/ComfyUI-MultiGPU

https://github.com/Comfy-Org/ComfyUI

重点研究已有双 T4 张量并行实现，不要从零重复造轮子。未经许可证核查，不得直接复制第三方源码。

## 5. 技术要求

- 优先采用单进程、多 CUDA Stream 的四卡执行架构。
- 不依赖 NCCL、GPU P2P 或 NVLink。
- 使用 CPU pinned memory 进行跨卡通信。
- 实现 H3 Attention 和 MLP 的真正四路张量并行。
- 根据实际模型结构确定 Attention Heads、QKV、FC1、FC2 的切分方式。
- 正确处理 INT8 ConvRot 量化权重、旋转矩阵、量化分组和缩放参数。
- T4 不具备原生 BF16 Tensor Core 支持，应采用经过验证的兼容计算路径。
- 保留原始模型语义，避免因精度转换或错误分片产生无效视频。
- 提供独立 ComfyUI 自定义节点 UNETLoaderH3TensorParallel4。
- 尽量复用官方工作流及采样器。
- 不修改服务器现有 ComfyUI 核心源码。
- 避免与现有 MultiGPU 插件的全局 monkey patch 冲突。
- 禁止静默退回单卡计算并宣称 TP4 成功。

## 6. 开发策略

请先完成必要的源码调查，然后直接推进最小可运行版本。

不要把主要时间花费在外围测试、复杂目录结构、过度抽象或编写大量文档上。

优先实现正确的四卡并行计算路径。第一版允许采用较简单的同步通信，暂不强制实现双缓冲和通信计算重叠。

本地开发机没有目标四卡运行环境，因此必须区分本地测试结果和服务器实机测试结果。

## 7. 本轮交付要求

1. 创建 AGENTS.md，记录项目目标、环境和开发约束。
2. 创建 README.md、PROJECT_STATUS.md 和必要的 .gitignore。
3. 调研参考项目的实际源码，确定可复用的实现。
4. 开始实现 TP4 核心代码，而不是仅输出开发计划。
5. 提供独立的 ComfyUI 插件入口。
6. 提供最少必要的正确性测试及服务器部署脚本。
7. 提供可执行的 PowerShell 部署和回滚命令。
8. 记录上游版本、已知风险及尚未验证的功能。
9. 所有修改保留在 develop/tp4-windows 分支。
10. 不上传模型权重、虚拟环境、服务器凭据及敏感日志。

请持续推进实现，除非遇到必须由用户决策的技术障碍，否则不要在完成每个小任务后停止。

最终验收必须证明四张 T4 在同一次 H3 采样中均实际执行矩阵运算，并完成真实视频生成。