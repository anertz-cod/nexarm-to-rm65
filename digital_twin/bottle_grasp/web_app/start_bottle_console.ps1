<#
.SYNOPSIS
  一键启动 RM65-BI + BrainCo Revo 2 左手 + 双 Astra Pro 竖直水瓶抓取本地 Web 控制台 (Port 8766)
.EXAMPLE
  .\start_bottle_console.ps1
  .\start_bottle_console.ps1 -Port 8766
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8766
)

$ErrorActionPreference = "Stop"
$PythonExe = "E:\rm65\il_env\Scripts\python.exe"
$ServerScript = Join-Path $PSScriptRoot "server.py"

if (-not (Test-Path $PythonExe)) {
    Write-Error "未找到隔离环境 Python: $PythonExe"
    exit 1
}

Write-Host "==========================================================================" -ForegroundColor Cyan
Write-Host "  RM65 BOTTLE GRASP STUDIO — RM65-BI + Revo 2 左手 + 双 Astra Pro 抓瓶台" -ForegroundColor Cyan
Write-Host "==========================================================================" -ForegroundColor Cyan
Write-Host "  访问地址 : http://$BindHost`:$Port" -ForegroundColor Green
Write-Host "  默认模式 : SIM（MuJoCo 数字孪生，严禁自动连接真机 RM65）" -ForegroundColor Yellow
Write-Host "  发力保护 : Revo 2 寄存器 1060..1061 (ch1<=480mA, 25s 过热自动归零)" -ForegroundColor Yellow
Write-Host "  全局急停 : 顶部红色 E-STOP 按钮 或 键盘 Space 键" -ForegroundColor Red
Write-Host "  键盘遥操 : 勾选键盘开关后 W/S (X)  A/D (Y)  R/F (Z)  Q/E (Yaw)" -ForegroundColor Gray
Write-Host "  退出服务 : 按 Ctrl+C 安全卸力并退出" -ForegroundColor Gray
Write-Host "==========================================================================" -ForegroundColor Cyan

& $PythonExe $ServerScript --host $BindHost --port $Port
