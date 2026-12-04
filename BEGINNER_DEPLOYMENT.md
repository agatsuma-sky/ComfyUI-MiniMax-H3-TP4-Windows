# MiniMax H3 Windows 四张 T4 从零部署与使用

版本 v2.0，2026-12-04。适用于 Windows 原生、4×Tesla T4、Python 3.12 和 ComfyUI。默认工作目录为 D:\MiniMax-H3。GPU 服务器负责生成视频，用户电脑运行浏览器或 WorkBuddy，通过内网或 VPN 连接服务器。

## 阅读与执行方式

本文以本项目已跑通的链路为主。现场使用官方 H3 工作流和 TP4 节点生成约 5 秒视频，用户报告耗时约 10 分钟，采样时四卡利用率都超过 50%。该记录未附完整分辨率、步数、Turbo 和冷启动条件，只能作为现场参考。固定 API 模板经过 ComfyUI 校验，API 入队、VPN 访问、WorkBuddy MCP 调用均已确认；最新的对话附件一键转传功能经过本地测试，真实附件定位和合成图上传分别已验证，仍需完整出片复验。

所有 powershell 代码块均在 Windows PowerShell 执行。每个大步骤使用独立代码块；出现红色错误就停止在当前步骤，按排障章节处理，再重跑该步。不要复制 PS D:\…>、>>、网页转义符或命令末尾额外的反斜杠。PowerShell 的多行续接符是反引号，最稳妥的方式是一次复制整个代码块。

文中的 192.0.2.20 与 192.0.2.30 是文档示例地址。执行涉及内网或 VPN 的步骤时按提示输入自己的实际地址。浏览器地址和 Python 文件路径需要按本文区分服务器与用户电脑。

## 第一章 硬件、软件与空间准备

实测环境为 NVIDIA Driver 597.30、Python 3.12.9、PyTorch 2.15.0+cu132、ComfyUI v0.47.0、comfy-kitchen 0.2.42。四张 Tesla T4 均为 SM 7.5，每卡约 15 GiB 可用显存，系统内存约 96 GiB。四卡 P2P 全部 False。预留至少 100 GB SSD 空间，并额外考虑模型缓存、下载临时文件和输出增长。

先在服务器安装 Git for Windows、Python 3.12 x64 和对应 Windows 版本的 NVIDIA Data Center 驱动。Python 安装时启用 Python Launcher。可按需安装 FFmpeg，方便用 ffprobe 和 ffmpeg 检验视频。驱动安装后重启。驱动型号和系统支持以 NVIDIA 下载页为准，597.30 是本次现场版本。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    git --version
    if ($LASTEXITCODE) { throw '请先安装 Git for Windows' }
    py -3.12 --version
    if ($LASTEXITCODE) { throw '请先安装 Python 3.12 x64 和 Python Launcher' }
    nvidia-smi -L
    if ($LASTEXITCODE) { throw '请先安装驱动并重启服务器' }
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
    Get-PSDrive D | Select-Object Name,Used,Free
}
```

预期 nvidia-smi 列出四张 Tesla T4。不需要重复此前已通过的大矩阵硬件压测。这里四卡显存总量描述的是物理容量；模型能否分片运行取决于插件实现。

## 第二章 创建 Python 与 ComfyUI 环境

以下代码在 GPU 服务器执行。脚本检测已有目录，保留已有环境；若环境版本不匹配，先记录当前版本再处理。PowerShell 的 & 用于执行变量指向的程序，.venv 激活不会自动创建 $python 变量，因此本文每段都显式指定 Python 路径。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    New-Item -ItemType Directory -Force 'D:\MiniMax-H3' | Out-Null
    Set-Location -LiteralPath 'D:\MiniMax-H3'
    $python = 'D:\MiniMax-H3\.venv\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python)) {
        py -3.12 -m venv .venv
        if ($LASTEXITCODE) { throw '创建虚拟环境失败' }
    }
    & $python -m pip install --upgrade pip setuptools wheel
    if ($LASTEXITCODE) { throw 'pip 更新失败' }
    & $python -m pip install 'torch==2.15.0+cu132' torchvision torchaudio --index-url https://download.pytorch.org/whl/cu132
    if ($LASTEXITCODE) { throw 'PyTorch 安装失败，先检查网络和 CUDA wheel 源' }
    if (!(Test-Path -LiteralPath '.\ComfyUI\main.py')) {
        git -c http.version=HTTP/1.1 clone --single-branch --branch v0.47.0 https://github.com/Comfy-Org/ComfyUI.git ComfyUI
        if ($LASTEXITCODE) { throw 'ComfyUI 克隆失败' }
    }
    & $python -m pip install -r .\ComfyUI\requirements.txt huggingface_hub
    if ($LASTEXITCODE) { throw 'ComfyUI 依赖安装失败' }
    & $python -c "import torch; print(torch.__version__); print(torch.cuda.device_count()); print([torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())])"
    if ($LASTEXITCODE) { throw 'PyTorch CUDA 核查失败' }
    & $python -m pip show comfy-kitchen
    git -C .\ComfyUI rev-parse HEAD
}
```

预期 PyTorch 为 2.15.0+cu132，设备数为 4，计算能力均为 (7, 5)，comfy-kitchen 为 0.2.42。ComfyUI v0.47.0 对应提交 4ff9e843。已有其他版本的 ComfyUI 不会被上面代码强制覆盖，请先核对版本，避免混用核心源码。

pip 官方源访问慢时，普通 Python 依赖可以用腾讯云镜像重试。CUDA PyTorch 的下载仍保留上一段官方 cu132 源。

```powershell
& {
    $python = 'D:\MiniMax-H3\.venv\Scripts\python.exe'
    & $python -m pip install -r 'D:\MiniMax-H3\ComfyUI\requirements.txt' huggingface_hub -i https://mirrors.cloud.tencent.com/pypi/simple/ --timeout 120 --retries 5
    if ($LASTEXITCODE) { throw '依赖重试失败，保留首个错误信息' }
}
```

## 第三章 安装公开 TP4 插件

项目公开地址为 https://github.com/agatsuma-sky/ComfyUI-MiniMax-H3-TP4-Windows 。使用 develop/tp4-windows 分支。公开仓库可以匿名克隆，无需 Google 或 GitHub 登录。以下命令既支持首次安装，也支持更新已有检出。更新前先等待当前视频完成，再停止 ComfyUI。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $plugin = 'D:\MiniMax-H3\ComfyUI\custom_nodes\ComfyUI-MiniMax-H3-TP4-Windows'
    $repo = 'https://github.com/agatsuma-sky/ComfyUI-MiniMax-H3-TP4-Windows.git'
    if (Test-Path -LiteralPath (Join-Path $plugin '.git')) {
        git -C $plugin -c http.version=HTTP/1.1 pull --ff-only origin develop/tp4-windows
    } else {
        git -c http.version=HTTP/1.1 clone --single-branch --branch develop/tp4-windows $repo $plugin
    }
    if ($LASTEXITCODE) { throw '插件下载或更新失败，请先处理 Git 网络问题' }
    git -C $plugin log -1 --oneline
    Get-ChildItem -LiteralPath (Join-Path $plugin 'scripts')
}
```

插件直接位于 custom_nodes 后即可加载。若先在别处下载源码，可以运行源码里的 scripts\Deploy-H3TP4.ps1 安装到默认位置。不要在 custom_nodes 下保留多个 TP4 副本；备份放在 custom_nodes 外面。更新失败时不要继续跑以为已更新的旧代码，先用 git log -1 核对版本。

## 第四章 模型下载、续传和文件核查

必需模型为 H3 DiT、Qwen3-VL 文本编码器、视频 VAE 和音频 VAE。Turbo LoRA 可选。下载脚本固定 Comfy-Org/MiniMax-H3 的快照 4b53a35191437de05370da548e59aeabe2a5a09a，输出到 models 下对应子目录。模型许可独立于插件代码许可，使用前查看模型发布页。

```powershell
& {
    $plugin = 'D:\MiniMax-H3\ComfyUI\custom_nodes\ComfyUI-MiniMax-H3-TP4-Windows'
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $plugin 'scripts\Get-H3Models.ps1') -IncludeTurbo
    if ($LASTEXITCODE) { throw '模型下载失败，先执行本章的镜像重试步骤' }
}
```

Hugging Face 官网不可访问、连接超时或下载中断时，使用下面的 HF-Mirror 重试同一组文件。HF-Mirror 是第三方镜像，可能存在快照同步延迟。其下载元数据保留在 models\.cache 中，重跑会复用未变更文件。xet-read-token 404 时可在当前终端启用普通 HTTP 路径。不要把网页 HTML 错误页另存成 safetensors。

```powershell
& {
    $env:HF_ENDPOINT = 'https://hf-mirror.com'
    $env:HF_HUB_DISABLE_XET = '1'
    $plugin = 'D:\MiniMax-H3\ComfyUI\custom_nodes\ComfyUI-MiniMax-H3-TP4-Windows'
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $plugin 'scripts\Get-H3Models.ps1') -IncludeTurbo
    if ($LASTEXITCODE) { throw '镜像下载失败，请保留第一条 HTTP 错误和文件名' }
}
```

镜像报 revision not found 时，先判断是否缺少该快照。可回官网重试或在可联网电脑下载同一快照，再通过获准的文件传输途径放到相同目录。不要为了继续运行而混入不同格式的模型。恢复官方入口可执行 Remove-Item Env:HF_ENDPOINT -ErrorAction SilentlyContinue。环境变量只作用于当前 PowerShell 及其子进程。

下载完成后检查全部文件，并读取 safetensors 头。该检查能发现缺文件和明显损坏，完整性仍应以发布方的文件哈希为准。

```powershell
& {
    $python = 'D:\MiniMax-H3\.venv\Scripts\python.exe'
    @'
from pathlib import Path
from safetensors import safe_open
root=Path(r'D:\MiniMax-H3\ComfyUI\models')
files=[
'diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors',
'text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors',
'vae/minimax_h3_video_vae_int8_convrot.safetensors',
'vae/minimax_h3_audio_vae_fp32.safetensors',
'loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors']
for name in files:
    p=root/name
    with safe_open(p,framework='pt',device='cpu') as f:
        print(name, round(p.stat().st_size/1024**3,3),'GiB',len(list(f.keys())),'tensors')
'@ | & $python -
    if ($LASTEXITCODE) { throw '模型文件核查失败' }
}
```

## 第五章 四卡烟测和首次启动

在 GPU 服务器执行。烟测会启动单独的 Python 进程，先验证分片和四卡算子，再验证合成 H3 block、LoRA、重复采样、中断恢复。成功标志为基础烟测的 H3 TP4 CUDA smoke passed，以及后续 Ran 1 test 和 OK。

```powershell
& {
    $start = 'D:\MiniMax-H3\ComfyUI\custom_nodes\ComfyUI-MiniMax-H3-TP4-Windows\scripts\Start-H3TP4.ps1'
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File $start -SmokeTest
    if ($LASTEXITCODE) { throw '烟测失败，已停止启动' }
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File $start -TP4Only
}
```

保持窗口运行，服务器浏览器打开 http://127.0.0.1:8188 。TP4Only 会隔离旧 ComfyUI-MultiGPU 等自定义插件，内置节点照常使用。服务器实测中旧插件全局补丁曾在 Windows 尝试加载 libcudart.so，隔离启动后继续打通链路。

知识扩展。四卡共同计算 QKV、Attention 输出投影、FC1 和 FC2，数据经 CPU 锁页内存交换。当前 Attention 投影用 FP16，MLP 保持 FP32。T4 没有原生 BF16 Tensor Core。启动必须使用 native allocator，保留 --cuda-device all、--disable-cuda-malloc 和 --disable-comfy-compiler 参数。

## 第六章 网页图生视频

在服务器或已连通的客户端打开 ComfyUI，加载插件 workflows\h3-tp4-i2v-api.json。该文件为 API JSON，当前配套前端支持打开。它已固定好模型文件、节点和连线。

1. 在 Load Image 节点选择并上传一张 PNG、JPEG 或 WebP。
2. 在 MiniMax H3 Image to Video 填写镜头和动作提示词。先用 768×448、39 帧、20 步、Turbo 关闭做短链路检查。
3. 点击提交队列，等待采样和解码完成。ComfyUI 窗口会显示模型加载、进度和 TP4 日志。
4. 视频保存到 ComfyUI\output\video。检查播放、首帧、动作和音轨。39 帧约 1.6 秒；124 帧在 24 fps 下约 5.17 秒。

沿用官方工作流时，进入 H3 子图，找到选着 minimax_h3_fl2va_pruned_int8_convrot.safetensors 的 Load Diffusion Model，内部类型为 UNETLoader。替换成 Load MiniMax H3 Tensor Parallel (4 GPUs)。删除原独立 Load LoRA，把 TP4 的 MODEL 输出接到模型 Switch 的 on_false 和 on_true。采样步数的 Switch 接线照旧。基础验收 lora_name 为 None，Turbo 关闭。

测试 Turbo 时，在 TP4 节点内选已下载的 8step LoRA，同时启用官方工作流的 Turbo 步数切换。固定 API 模板的 --turbo 沿用官方模板的 6 步选择。文件名含 8step，实际工作流的步数设置以配套模板为准；Turbo 效果需单独验收。

## 第七章 HTTP API 上传、入队和取视频

新开服务器 PowerShell，保持 ComfyUI 正在运行。代码会要求输入服务器上的真实图片路径。若只绑定了 VPN 网卡，把 $server 改为该地址。以下步骤先上传图片，再使用服务器返回的文件名入队。

```powershell
$python = 'D:\MiniMax-H3\.venv\Scripts\python.exe'
$api = 'D:\MiniMax-H3\ComfyUI\custom_nodes\ComfyUI-MiniMax-H3-TP4-Windows\scripts\h3_api.py'
$server = 'http://127.0.0.1:8188'
$promptId = & {
    foreach ($file in @($python,$api)) {
        if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "找不到文件 $file" }
    }
    $path = (Read-Host '请输入服务器上已有图片的完整路径').Trim().Trim('"')
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "找不到图片 $path" }
    $upload = & $python $api --server $server upload $path
    if ($LASTEXITCODE) { throw '上传失败' }
    $image = ($upload | ConvertFrom-Json).image
    $result = & $python $api --server $server submit --image $image --prompt '微风拂动，保持镜头稳定' --frames 39
    if ($LASTEXITCODE) { throw '入队失败' }
    ($result | ConvertFrom-Json).prompt_id
}
if ($promptId) { & $python $api --server $server status $promptId }
```

成功入队会获得 prompt_id，网页队列也会出现任务。重复执行最后一行查询，直到 success 并返回 videos 中的 URL。queued 是等待，running 是执行，error 需要按 ID 查日志，unknown 可能是不存在的 ID 或历史已被清除。提交响应仅代表入队，不能据此判断视频已完成。

接口关系。POST /upload/image 接收图片，POST /prompt 接收图工作流，GET /queue 查看运行和等待任务，GET /history/{prompt_id} 查看结果，GET /view 下载视频。HTTP 请求只等待入队，长时间生成通过后续查询完成。

## 第八章 内网与 VPN 访问

先确保访问端与 GPU 服务器处于可路由的内网或 VPN 中。服务器执行下列命令确认地址和监听。以 Get-NetIPAddress 返回的实际 VPN IPv4 地址为准。

```powershell
Get-NetIPAddress -AddressFamily IPv4 | Select-Object IPAddress,InterfaceAlias
Get-NetTCPConnection -LocalPort 8188 -State Listen | Select-Object LocalAddress,LocalPort
```

127.0.0.1 仅供服务器本机访问。此前 VPN 已连通但网页打不开，是因为启动仍只绑定回环地址。等待任务结束，停止 ComfyUI，在服务器执行下面整段，按提示输入实际 VPN IP。这样本机 API 与 VPN Web 可以同时使用。

```powershell
& {
    $vpnIP = Read-Host '请输入 GPU 服务器实际 VPN IPv4 地址'
    $ip = [System.Net.IPAddress]::Parse($vpnIP)
    if (!(Get-NetIPAddress -IPAddress $ip.ToString() -ErrorAction SilentlyContinue)) { throw '该地址未绑定到服务器' }
    Set-Location -LiteralPath 'D:\MiniMax-H3\ComfyUI'
    $env:PYTORCH_ALLOC_CONF = 'backend:native'
    $env:PYTORCH_CUDA_ALLOC_CONF = 'backend:native'
    & 'D:\MiniMax-H3\.venv\Scripts\python.exe' main.py --cuda-device all --disable-cuda-malloc --disable-comfy-compiler --disable-all-custom-nodes --whitelist-custom-nodes ComfyUI-MiniMax-H3-TP4-Windows --listen "127.0.0.1,$vpnIP" --port 8188
}
```

若服务已监听但访问端 Test-NetConnection 仍失败，在服务器管理员 PowerShell 建立限定访问端 VPN IP 的规则。Web 和 API 共用 8188，该规则允许受信用户访问共享队列与结果。VPN 自身的访问策略也必须允许两端连接。

```powershell
& {
    $serverIP = Read-Host '请输入服务器 VPN IPv4 地址'
    $clientIP = Read-Host '请输入获准访问的用户电脑 VPN IPv4 地址'
    [void][System.Net.IPAddress]::Parse($serverIP)
    [void][System.Net.IPAddress]::Parse($clientIP)
    $name = 'H3-TP4-Client-' + $clientIP.Replace('.','-')
    if (!(Get-NetFirewallRule -Name $name -ErrorAction SilentlyContinue)) {
        New-NetFirewallRule -Name $name -DisplayName $name -Direction Inbound -Action Allow -Protocol TCP -LocalAddress $serverIP -LocalPort 8188 -RemoteAddress $clientIP -Profile Any -Program 'D:\MiniMax-H3\.venv\Scripts\python.exe'
    }
}
```

用户电脑执行以下代码核查 TCP 与 HTTP，再用浏览器访问相同地址。该内网服务面向受信用户；若需个人权限、配额或公网开放，应另接统一身份认证与代理。

```powershell
$serverIP = Read-Host '请输入 GPU 服务器实际内网或 VPN IP'
Test-NetConnection $serverIP -Port 8188
Invoke-RestMethod "http://${serverIP}:8188/system_stats"
Start-Process "http://${serverIP}:8188/"
```

## 第九章 WorkBuddy 对话图片直达 GPU

本章在安装 WorkBuddy 的用户电脑执行。GPU 服务器继续运行上一章的 ComfyUI。MCP stdio 进程由 WorkBuddy 在用户电脑启动，它通过 HTTP 把图片和任务发往服务器。用户电脑只需 Python 与 mcp 依赖，模型和 PyTorch 放在 GPU 服务器。

以下脚本克隆公开仓库、创建独立 Python 环境、安装 MCP SDK，生成可导入的配置文件。输出的 JSON 放到 D:\H3-TP4\workbuddy-h3.json。已有目录会快进更新。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    New-Item -ItemType Directory -Force 'D:\H3-TP4' | Out-Null
    $repo = 'D:\H3-TP4\repo'
    if (Test-Path -LiteralPath (Join-Path $repo '.git')) {
        git -C $repo -c http.version=HTTP/1.1 pull --ff-only origin develop/tp4-windows
    } else {
        git -c http.version=HTTP/1.1 clone --single-branch --branch develop/tp4-windows https://github.com/agatsuma-sky/ComfyUI-MiniMax-H3-TP4-Windows.git $repo
    }
    if ($LASTEXITCODE) { throw '用户端仓库获取失败' }
    $python = 'D:\H3-TP4\.venv\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python)) {
        py -3.12 -m venv 'D:\H3-TP4\.venv'
        if ($LASTEXITCODE) { throw '创建 MCP Python 环境失败' }
    }
    & $python -m pip install 'mcp==1.30.0'
    if ($LASTEXITCODE) { throw 'MCP SDK 安装失败' }
    $serverIP = Read-Host '请输入 GPU 服务器实际 VPN 或内网 IP'
    [void][System.Net.IPAddress]::Parse($serverIP)
    $config = @{mcpServers=@{'h3-tp4'=@{
        type='stdio'; command=$python; args=@(Join-Path $repo 'scripts\h3_mcp.py')
        env=@{H3_COMFY_URL="http://${serverIP}:8188"}
    }}}
    $text = $config | ConvertTo-Json -Depth 8
    [System.IO.File]::WriteAllText('D:\H3-TP4\workbuddy-h3.json',$text,[System.Text.UTF8Encoding]::new($false))
    Get-Content -LiteralPath 'D:\H3-TP4\workbuddy-h3.json'
}
```

WorkBuddy 打开连接器、自定义连接器、配置 MCP。没有已有服务器项时可复制整份 JSON；已有配置时只把 mcpServers 内的 h3-tp4 项合并进去。command 与 args 必须指向 WorkBuddy 所在电脑的实际路径。JSON 使用双反斜杠或正斜杠，以上脚本会自动处理。保存并启用连接器，接受客户端的启用确认。更新 Python 脚本后重新连接，并在新对话中验证。

第一轮只读测试，在对话里发送“实际调用 h3-tp4 的 get_h3_video_status，查询 00000000-0000-4000-8000-000000000001，返回工具结果”。出现工具调用记录和 unknown 是预期。连接器界面只显示已连接时，也可以从实际调用确认工具是否进入当前对话。

第二轮在 WorkBuddy 输入框点 +、拖拽或粘贴图片，同时发送“使用本条消息图片，调用 submit_h3_video，source 设为 workbuddy，尺寸 768×448、39 帧、Turbo 关闭。提示词为微风拂动，保持镜头稳定。只提交一次并返回 prompt_id”。工具会从 WorkBuddy 保存的附件副本取图、上传到 ComfyUI，再入队。继续要求 get_h3_video_status 查询同一个 ID，直到返回 MP4 链接。

当前适配器依赖已核对的 WorkBuddy 桌面附件存储格式。附件记录包含原文件名、任务工作区、blob_path 与内容哈希。只取最近 30 分钟内的图片，并核对哈希。图片同名但内容不同时，传入当前任务工作区；不知道文件名时 image 设为空字符串，并指定工作区。找不到附件时重新附图。WorkBuddy 更新存储格式后可能需要同步适配。

## 第十章 真实调试记录与恢复方法

1. Git 克隆报 correct access rights。早期仓库私有且服务器没有凭据，后续仓库已公开，可匿名获取。验证完整 HTTPS URL 和仓库权限。旧目录已存在时使用 pull，避免重复 clone 到不同路径。
2. Git 报 Recv failure: Connection was reset 或 Empty reply from server。属于 Git 网络请求失败，保留旧检出，使用本文 HTTP/1.1 命令重试；仍失败时检查代理/VPN。可在可联网浏览器下载同分支 ZIP，解压到临时目录核对文件后替换插件，先备份旧目录到 custom_nodes 外。ZIP 目录后缀可能是分支名，最后安装目录要与白名单名称一致。不要关闭 TLS 验证。
3. 脚本路径不存在。此前 clone 失败后继续运行了外部源码目录的 Deploy 脚本。先 Test-Path 确认路径，失败即停止。已有插件可直接用其 Start 脚本，无需再次部署副本。
4. PowerShell & 后表达式无效。此前只激活了 .venv，$python 为空。按 API 章节显式设置完整 Python 路径；同时替换图片示例路径。一次执行完整代码块，错误之后的命令不会继续入队。
5. Load LoRA required input missing: model。官方子图替换 UNET 后，旧 LoRA 输入断开。删除旧 LoRA，把模型 Switch 两个 MODEL 输入接到 TP4 输出，在 TP4 节点内处理 LoRA。
6. 找不到 libcudart.so。调用栈来自旧 ComfyUI-MultiGPU 的全局 DLPack/P2P 补丁。Windows 原生使用本文 TP4Only 隔离启动，看到 Skipping ComfyUI-MultiGPU 后复跑。
7. 合成烟测 84/791808 个元素超出阈值。原 FP16 MLP 的两次前向对照失败，改成 FP32 FC1/SwiGLU/FC2 后保持原阈值通过，修复提交 b3d240f。若错误行号和数值与旧日志相同，先核查 git log 与修复提交是否存在。四卡 smoke passed 之后还需等 H3 block 的 OK。
8. 看到四卡 sample complete 后测试仍 FAIL。complete 只证明包装器走完并检查了各卡调用，后面的数值断言也要通过。真实验收还需要视频可播放。
9. VPN 连通但 8188 打不开。核对监听是否仅 127.0.0.1、VPN IP 是否绑定服务器、Windows 防火墙及 VPN ACL。保持本机 API 时同时监听回环和 VPN 地址。
10. MCP 连接器看不到工具。核查 command、args 以及 SDK 在对应 Python 环境内；启用连接器并新建对话调用只读工具。直接运行 h3_mcp.py 后终端等待输入属于 stdio 服务启动行为。
11. MCP 报 Invalid image file。曾只把用户电脑文件名传到服务器，服务器 input 没有图片。使用 source=workbuddy 的附件上传再入队，或先 upload_h3_image，提交时用返回的服务器文件名。
12. 附件不在允许目录。早期工具要求手动放图，现在 source=workbuddy 支持对话附件；默认 source=server 仍要求文件已在 ComfyUI input。刷新连接器，避免旧进程仍用老工具描述。
13. OOM、无效视频或音轨问题。记录首个完整错误栈和现场参数，先降分辨率/帧数，保持同一模型与节点版本逐项排查。新版链路要在现场复验，不能用合成测试代替结果检查。

## 第十一章 验收归档、日常启动与回退

完整通过应记录模型文件名与 SHA256、ComfyUI 与插件提交、Python/pip 版本、输入、分辨率、帧数、步数、Turbo、冷/热启动状态和总耗时。保留同一真实采样的 started/complete 日志和可播放 MP4。高级采样时的四卡利用率、权重分片量和首个 QKV CUDA 时间可作为参与计算的辅助证据。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $dir = 'D:\MiniMax-H3\logs'
    New-Item -ItemType Directory -Force $dir | Out-Null
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $python = 'D:\MiniMax-H3\.venv\Scripts\python.exe'
    git -C 'D:\MiniMax-H3\ComfyUI' rev-parse HEAD | Set-Content "$dir\comfy-$stamp.txt"
    git -C 'D:\MiniMax-H3\ComfyUI\custom_nodes\ComfyUI-MiniMax-H3-TP4-Windows' rev-parse HEAD | Set-Content "$dir\tp4-$stamp.txt"
    & $python -m pip freeze | Set-Content "$dir\pip-$stamp.txt"
    Get-ChildItem 'D:\MiniMax-H3\ComfyUI\models' -Recurse -Filter '*.safetensors' -File | Get-FileHash -Algorithm SHA256 | Export-Csv "$dir\models-$stamp.csv" -NoTypeInformation
}
```

哈希检查会读取全部权重，需要一定时间。归档只保存在现场，不上传模型、虚拟环境、凭据、用户图片、聊天记录和敏感日志到公共 GitHub。

日常先启动 GPU 服务器 ComfyUI，再连接 VPN，再启动 WorkBuddy 连接器。相同四卡模型由队列处理任务，多用户任务会等待执行。当前指南提供前台启动，关闭进程会停止服务；无人值守开机自启仍需按现场账户权限另做任务计划验收。

升级前 git rev-parse HEAD 记录已知可用版本。停止 ComfyUI，更新后跑烟测与短片。回退执行下列命令，按提示填之前记录的提交。脚本会拒绝覆盖有未提交改动的插件目录。

```powershell
& {
    $commit = Read-Host '请输入之前记录的可用 TP4 提交哈希'
    $deploy = 'D:\MiniMax-H3\ComfyUI\custom_nodes\ComfyUI-MiniMax-H3-TP4-Windows\scripts\Deploy-H3TP4.ps1'
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File $deploy -RollbackCommit $commit
    if ($LASTEXITCODE) { throw '回退失败，请保留提示' }
}
```

撤销对某用户的 VPN 访问时，管理员查询 Get-NetFirewallRule -Name 'H3-TP4-Client-*'，选择对应规则执行 Remove-NetFirewallRule。重新用回环模式启动可收回监听。删除环境前先备份模型、工作流和输出。

## 附录 版本、来源和执行边界

本手册参考用户 v1.1 原稿，重排为 Windows 原生 TP4 主路线，纳入实际失败与修复结果。新的对话附件直传使用桌面端本地记录，MCP 工具本身不会自动收到聊天图片字节。资料核对日期为 2026-12-04。

插件与下载入口 https://github.com/agatsuma-sky/ComfyUI-MiniMax-H3-TP4-Windows/tree/develop/tp4-windows 。关键修复包括 b3d240f 的 FP32 MLP、37977fc 的隔离启动、ee36bce 的服务/API、d0f9870 的上传、970f8b4 的 WorkBuddy 对话附件。

ComfyUI 固定源码 https://github.com/Comfy-Org/ComfyUI/tree/v0.47.0 。HTTP 接口 https://docs.comfy.org/development/comfyui-server/comms_routes 。H3 官方权重与许可 https://huggingface.co/Comfy-Org/MiniMax-H3 。下载 CLI https://huggingface.co/docs/huggingface_hub/guides/cli 。镜像使用说明 https://hf-mirror.com 。WorkBuddy 连接器规范 https://open.workbuddy.cn/docs/connector 。MCP Python SDK https://github.com/modelcontextprotocol/python-sdk 。

本文安装、镜像、网络与客户端脚本按已知接口和现场路径整理，并做静态/本地验证。全新服务器从零重装和每台用户电脑的系统差异仍应逐章验收。现场成功工作流、完整 API 出片与最新附件一键出片要分别归档，避免把局部成功记录成全链路验证。
