# 注册 Windows 计划任务：每个交易日 14:35 运行尾盘选股推送。
# 用管理员 PowerShell 运行：powershell -ExecutionPolicy Bypass -File tools\register_tail_scan_task.ps1
# 删除任务：schtasks /Delete /TN "YangTailScan" /F

$ProjectDir = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectDir ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = (Get-Command python).Source
}
$Script = Join-Path $ProjectDir "tail_scan.py"
$LogDir = Join-Path $ProjectDir "scans"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$Action = "cmd /c `"cd /d $ProjectDir && `"$Python`" `"$Script`" >> `"$LogDir\tail_scan.log`" 2>&1`""

schtasks /Create /F /TN "YangTailScan" /TR $Action /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 14:35

Write-Host ""
Write-Host "已注册计划任务 YangTailScan：每周一到周五 14:35 运行尾盘扫描。"
Write-Host "推送配置：在项目根目录创建 scan_config.json（见 tail_scan.py 顶部注释）。"
Write-Host "手动测试：python tail_scan.py --force --dry-run"
