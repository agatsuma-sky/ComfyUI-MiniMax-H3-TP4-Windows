# 从下载到 H3 图生视频服务

此流程使用 Windows 原生 ComfyUI v0.47.0、Python 3.12.9、PyTorch 2.15.0+cu132、comfy-kitchen 0.2.42 和四张 Tesla T4。官方工作流加 TP4 节点已出片。仓库新增的固定 API 工作流和 MCP 仍需在目标服务器及实际客户端验收。

## 1. 安装和下载

在新的 `D:\MiniMax-H3` 目录下执行。已有同版本环境时，保留现有虚拟环境和权重，从插件更新或模型核查开始。驱动和四卡可见性先按部署手册第二章检查。

```powershell
New-Item -ItemType Directory -Force 'D:\MiniMax-H3' | Out-Null
Set-Location -LiteralPath 'D:\MiniMax-H3'
py -3.12 -m venv .venv
$python = 'D:\MiniMax-H3\.venv\Scripts\python.exe'
& $python -m pip install 'torch==2.15.0+cu132' torchvision torchaudio --index-url https://download.pytorch.org/whl/cu132
git clone --single-branch --branch v0.47.0 https://github.com/Comfy-Org/ComfyUI.git ComfyUI
& $python -m pip install -r .\ComfyUI\requirements.txt huggingface_hub
git clone --single-branch --branch develop/tp4-windows https://github.com/agatsuma-sky/ComfyUI-MiniMax-H3-TP4-Windows.git .\ComfyUI\custom_nodes\ComfyUI-MiniMax-H3-TP4-Windows
$plugin = 'D:\MiniMax-H3\ComfyUI\custom_nodes\ComfyUI-MiniMax-H3-TP4-Windows'
```

已有插件检出时，停止 ComfyUI 后用 `git -C $plugin -c http.version=HTTP/1.1 pull --ff-only origin develop/tp4-windows` 更新。先检查每条命令是否成功。模型脚本固定到已核对的官方仓库版本；`-IncludeTurbo` 按需下载可选 LoRA。模型及许可见 [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/4b53a35191437de05370da548e59aeabe2a5a09a)。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $plugin 'scripts\Get-H3Models.ps1')
powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $plugin 'scripts\Start-H3TP4.ps1') -SmokeTest
```

## 2. Web 出片和内网访问

本机先用 `-TP4Only` 启动，以免 `ComfyUI-MultiGPU` 的全局补丁干预 CUDA。其他自定义插件在该进程中不加载，内置节点照常注册。保持启动窗口运行。

```powershell
$start = Join-Path $plugin 'scripts\Start-H3TP4.ps1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $start -TP4Only
```

打开 `http://127.0.0.1:8188`，加载 [`workflows/h3-tp4-i2v-api.json`](workflows/h3-tp4-i2v-api.json)。ComfyUI 0.47.0 所配前端支持打开 API 格式 JSON。随后在 `Load Image` 上传首帧，在 `MiniMax H3 Image to Video` 填提示词，点击 Queue。模板默认 768×448、124 帧、24 fps、20 步，约 5 秒。首轮只校验链路时可以改成 39 帧。输出由 `Save Video` 写入 `ComfyUI\output\video`。如果沿用现场已经出片的自存工作流，可以继续用原文件和参数。

内网部署时先用 `Get-NetIPAddress -AddressFamily IPv4` 确认服务器网卡地址。下列 RFC 5737 文档保留地址用于示例，执行前须换成实际服务器地址和获准访问的 CIDR，CIDR 可收窄为单机 `/32`。在管理员 PowerShell 创建规则，再以同一地址启动。默认内置 Web 与 API 共用端口，规则不做用户级隔离。只允许受信客户端访问，勿设置路由器公网端口转发。Windows 防火墙命令见 [New-NetFirewallRule](https://learn.microsoft.com/powershell/module/netsecurity/new-netfirewallrule)。

```powershell
$lanIP = '192.0.2.20'
$trusted = '192.0.2.0/24'
New-NetFirewallRule -Name 'H3-TP4-ComfyUI-LAN' -DisplayName 'H3 TP4 ComfyUI LAN' `
  -Direction Inbound -Action Allow -Protocol TCP -LocalAddress $lanIP -LocalPort 8188 `
  -RemoteAddress $trusted -Profile Domain,Private -Program $python
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $start -TP4Only -ListenAddress $lanIP -Port 8188
```

在另一台内网电脑浏览 `http://<服务器内网IP>:8188`，或运行 `Invoke-RestMethod "http://${lanIP}:8188/system_stats"`，其中 `$lanIP` 为服务器实际地址。若网络配置文件为 Public，先由运维确认网段和防火墙策略。需要个人鉴权、配额或公网访问时，通过企业批准的代理与身份入口部署，并限制后端端口的可达范围。

## 3. HTTP API

CLI 使用 Python 标准库。`upload` 调用 `POST /upload/image`，`submit` 调用 `POST /prompt`，`status` 调用 `/queue` 和 `/history/{prompt_id}`，成功后返回 MP4 的 `/view` 链接。`submit` 只等待入队，通常应轮询状态而不是保持单个 HTTP 请求直到出片。[ComfyUI 官方路由](https://docs.comfy.org/development/comfyui-server/comms_routes)

```powershell
$python = 'D:\MiniMax-H3\.venv\Scripts\python.exe'
$api = 'D:\MiniMax-H3\ComfyUI\custom_nodes\ComfyUI-MiniMax-H3-TP4-Windows\scripts\h3_api.py'
$server = 'http://127.0.0.1:8188'

$promptId = & {
    foreach ($file in @($python, $api)) {
        if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "找不到文件 $file" }
    }
    $path = (Read-Host '请输入服务器上已有图片的完整路径').Trim().Trim('"')
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "找不到图片 $path" }

    $upload = & $python $api --server $server upload $path
    if ($LASTEXITCODE -ne 0) { throw '上传失败，未提交任务' }
    $image = ($upload | ConvertFrom-Json).image
    $job = & $python $api --server $server submit --image $image --prompt '微风拂动，保持镜头稳定' --frames 39
    if ($LASTEXITCODE -ne 0) { throw '提交失败' }
    ($job | ConvertFrom-Json).prompt_id
}

if ($promptId) { & $python $api --server $server status $promptId }
```

在服务器本机运行时保持 ComfyUI 启动并监听 `127.0.0.1:8188`。如果 ComfyUI 只绑定了内网网卡，改用该网卡的实际地址。输入现有 PNG、JPEG 或 WebP 的完整路径。也可跳过上传，直接通过 `--image` 传入已放入 `ComfyUI\input` 的相对文件名。`status` 返回 `queued`、`running`、`success`、`error` 或 `unknown`。未知状态可能来自历史已清除或 ID 不存在。提交成功后再次执行最后一行查询，失败时按 `prompt_id` 查 ComfyUI 日志。对同一图片验收 5 秒时改 `--frames 124`。如需输出针对该图片的 API JSON，用 `workflow` 子命令替代 `submit`。

## 4. WorkBuddy 和通用 MCP 客户端

在 **WorkBuddy 桌面端所在电脑**准备 Python 和本仓库。该电脑经内网连接 GPU 服务器时，`H3_COMFY_URL` 使用服务器的内网地址；在服务器本机运行 WorkBuddy 时可用回环地址。安装 `mcp==1.30.0` 到运行适配器的 Python 环境。MCP 进程通过 stdio 启动，无需额外开放端口。[WorkBuddy 官方连接器规范](https://open.workbuddy.cn/docs/connector)

```powershell
py -3.12 -m venv D:\H3-TP4\.venv
& 'D:\H3-TP4\.venv\Scripts\python.exe' -m pip install 'mcp==1.30.0'
```

在桌面客户端的 MCP 自定义配置中合并下列服务器项。示例仓库位于 `D:\H3-TP4\repo`。`H3_IMAGE_ROOT` 指定允许 MCP 上传图片的本机文件夹。省略时使用仓库下的 `artifacts/h3-input`。先创建该目录，再把允许上传的图片放进去。

```json
{
  "mcpServers": {
    "h3-tp4": {
      "type": "stdio",
      "command": "D:/H3-TP4/.venv/Scripts/python.exe",
      "args": ["D:/H3-TP4/repo/scripts/h3_mcp.py"],
      "env": {
        "H3_COMFY_URL": "http://192.0.2.20:8188",
        "H3_IMAGE_ROOT": "D:/H3-TP4/input"
      }
    }
  }
}
```

在 WorkBuddy 对话框用 `+` 或拖拽附上图片，然后说“用本条消息的图片生成视频”。`submit_h3_video` 的 `source="workbuddy"` 会转传 WorkBuddy 已保存的对话附件并入队。传附件原文件名和当前任务工作区（若可取到）。只知道工作区时，可传 `image=""`，工具会使用该工作区最近一条只有一张图的附件消息。附件需在 30 分钟内加入对话；遇到同名的不同图片时，指定当前任务工作区或重新附上唯一命名的图片。

只想上传时用 `upload_h3_image` 和 `source="workbuddy"`，工具会返回服务器文件名。`source="local"` 仍可从指定图片目录上传。已在 ComfyUI `input` 内的文件用 `submit_h3_video` 的默认 `source="server"`。`get_h3_video_status` 接收 `prompt_id`，任务完成时返回 MP4 URL。仅支持云端远程 MCP URL 的客户端需要独立的 HTTPS MCP 接入与认证，ComfyUI 8188 提供的是原生 HTTP API。

## 5. 验收和回退

- Web 与 API 各完成一次短片，保存可播放的 MP4、工作流参数、版本和同次采样的四卡 `complete` 日志。另一台受信电脑复测 Web 和 `/system_stats`。
- WorkBuddy 能调用三个工具，先上传获得服务器文件名，再拿到 `prompt_id` 和视频 URL。Windows 防火墙规则校验允许的网段，记录端口和撤销方式。
- 停止当前 ComfyUI 即停止此次监听。撤销内网规则用 `Remove-NetFirewallRule -Name 'H3-TP4-ComfyUI-LAN'`，再用 `-TP4Only` 回到本机回环启动。
- 若启动出现 `libcudart.so`，确认用了 `-TP4Only` 并看到 `Skipping ComfyUI-MultiGPU`。若 `Load LoRA` 缺少 `model`，使用仓库模板或把 LoRA 直接配置在 TP4 节点。如果 OOM，先用较低分辨率及较短帧数复测。
