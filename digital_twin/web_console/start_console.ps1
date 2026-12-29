<#
.SYNOPSIS
  一键启动 RM65-B + BrainCo Revo 2 + 双 Astra Pro 本地 Web 控制台（默认安全 SIM 模式）
.EXAMPLE
  .\start_console.ps1
  .\start_console.ps1 -Port 8765
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$PythonExe = "E:\rm65\il_env\Scripts\python.exe"
$ServerScript = Join-Path $PSScriptRoot "server.py"

if (-not (Test-Path $PythonExe)) {
    Write-Error "未找到隔离环境 Python: $PythonExe"
    exit 1
}

Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "  RM65-B CAP CONSOLE — 双 Astra Pro + RM65-B + Revo 2 拧瓶盖 Web 控制台" -ForegroundColor Cyan
Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "  访问地址 : http://$BindHost`:$Port" -ForegroundColor Green
Write-Host "  默认模式 : SIM（MuJoCo 数字孪生，严禁自动连真机）" -ForegroundColor Yellow
Write-Host "  全局急停 : 页面顶部红色 E-STOP 按钮 或 键盘 Space 键" -ForegroundColor Red
Write-Host "  快捷键   : W/S (X±)  A/D (Y±)  R/F (Z±)  Q/E (Yaw±)" -ForegroundColor Gray
Write-Host "  退出服务 : 按 Ctrl+C 安全停止" -ForegroundColor Gray
Write-Host "========================================================================" -ForegroundColor Cyan

& $PythonExe $ServerScript --host $BindHost --port $Port
