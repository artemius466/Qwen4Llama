param([string]$Python = "python")

$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python -m PyInstaller --noconfirm --clean --onedir --console --name Qwen4Llama launcher.py
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE."
    }
    Write-Host "Built dist\Qwen4Llama\Qwen4Llama.exe"
}
finally {
    Pop-Location
}
