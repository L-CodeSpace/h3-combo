<#
.SYNOPSIS
    从 .env.colab.local 加载本机私有启动参数，通过 google-colab-cli 一键启动 H3-Combo。
.DESCRIPTION
    不会在终端明文回显任何密钥值；默认复用已存在的命名会话，不存在时自动分配 GPU 实例。
.EXAMPLE
    .\colab\launch_cli.ps1
.EXAMPLE
    .\colab\launch_cli.ps1 -KeepAlive
.EXAMPLE
    .\colab\launch_cli.ps1 -StopOldEndpoint "gpu-l4-s-ase1b1-3h1nxk5xwr9eo"
#>
param(
    [string]$EnvFile = "",
    [string]$SessionName = "",
    [string]$Gpu = "",
    [switch]$KeepAlive,
    [string]$StopOldEndpoint = "",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $EnvFile) {
    $EnvFile = Join-Path $RepoRoot ".env.colab.local"
}
$DeployScript = Join-Path $PSScriptRoot "cli_deploy.py"

if (-not (Test-Path -LiteralPath $EnvFile)) {
    throw "未找到配置文件: $EnvFile（请先复制 .env.colab.example 为 .env.colab.local 并填写配置）"
}
if (-not (Test-Path -LiteralPath $DeployScript)) {
    throw "未找到部署脚本: $DeployScript"
}
if (-not (Get-Command colab -ErrorAction SilentlyContinue)) {
    throw "未检测到 colab 命令，请先执行: uv tool install google-colab-cli"
}

# 读取 .env 文件为有序字典（支持 # 注释与可选引号）
$Config = [ordered]@{}
foreach ($rawLine in Get-Content -LiteralPath $EnvFile -Encoding UTF8) {
    $line = $rawLine.Trim()
    if (-not $line -or $line.StartsWith("#")) {
        continue
    }
    $eqIdx = $line.IndexOf("=")
    if ($eqIdx -lt 1) {
        continue
    }
    $key = $line.Substring(0, $eqIdx).Trim()
    $val = $line.Substring($eqIdx + 1).Trim()
    if (($val.StartsWith('"') -and $val.EndsWith('"')) -or ($val.StartsWith("'") -and $val.EndsWith("'"))) {
        if ($val.Length -ge 2) {
            $val = $val.Substring(1, $val.Length - 2)
        }
    }
    if ($key) {
        $Config[$key] = $val
    }
}

if (-not $SessionName) {
    $SessionName = if ($Config.Contains("COLAB_SESSION_NAME") -and $Config["COLAB_SESSION_NAME"]) { $Config["COLAB_SESSION_NAME"] } else { "h3-l4" }
}
if (-not $Gpu) {
    $Gpu = if ($Config.Contains("COLAB_GPU") -and $Config["COLAB_GPU"]) { $Config["COLAB_GPU"] } else { "L4" }
}
if ($KeepAlive) {
    $Config["KEEP_ALIVE_HEARTBEAT"] = "1"
}
if ($Config.Contains("COLAB_CLI_REQUEST_TIMEOUT") -and $Config["COLAB_CLI_REQUEST_TIMEOUT"]) {
    $env:COLAB_CLI_REQUEST_TIMEOUT = $Config["COLAB_CLI_REQUEST_TIMEOUT"]
}

# 组装传递给远端内核的 --env 参数（过滤纯本地 CLI 控制项与空值）
$LocalOnlyKeys = @("COLAB_SESSION_NAME", "COLAB_GPU", "COLAB_CLI_REQUEST_TIMEOUT")
$EnvArgs = New-Object System.Collections.Generic.List[string]
$LoadedKeys = New-Object System.Collections.Generic.List[string]
foreach ($entry in $Config.GetEnumerator()) {
    if ($LocalOnlyKeys -contains $entry.Key) {
        continue
    }
    if ([string]::IsNullOrWhiteSpace($entry.Value)) {
        continue
    }
    $EnvArgs.Add("--env")
    $EnvArgs.Add("$($entry.Key)=$($entry.Value)")
    $LoadedKeys.Add($entry.Key)
}

Write-Host "已加载配置文件: $EnvFile（有效参数 $($LoadedKeys.Count) 项: $($LoadedKeys -join ', ')）"
Write-Host "目标会话: $SessionName | GPU: $Gpu | 心跳保活: $($Config['KEEP_ALIVE_HEARTBEAT'])"

if ($DryRun) {
    Write-Host "[DryRun] 参数解析校验通过，未执行任何 colab 远程操作。"
    exit 0
}

# 若提供了旧实例 ID 且新机需复用同一 FRP 代理名，可按需在部署前/后停旧机；
# 为避免 FRP 代理名冲突，默认先确认新会话存在并启动服务，再停旧机（如需先停旧机请手动 colab stop）。
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$statusOut = (& colab status -s $SessionName 2>&1 | Out-String)
$statusExit = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($statusExit -ne 0) {
    Write-Host "会话 '$SessionName' 不存在，正在分配 $Gpu 运行时..."
    & colab new -s $SessionName --gpu $Gpu
    if ($LASTEXITCODE -ne 0) {
        throw "colab new 分配 $Gpu 失败（exit=$LASTEXITCODE）"
    }
} else {
    Write-Host "复用已有会话 '$SessionName'。"
}

$execArgs = @("exec", "-s", $SessionName, "--timeout", "0") + $EnvArgs.ToArray() + @("-f", $DeployScript)
& colab @execArgs
if ($LASTEXITCODE -ne 0) {
    throw "colab exec 部署失败（exit=$LASTEXITCODE）"
}

if ($StopOldEndpoint) {
    Write-Host "正在停止旧实例: $StopOldEndpoint ..."
    & colab stop -s $StopOldEndpoint
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "停止旧实例 $StopOldEndpoint 返回非零退出码 ($LASTEXITCODE)，请手工检查 colab sessions。"
    } else {
        Write-Host "旧实例 $StopOldEndpoint 已停止释放。"
    }
}
