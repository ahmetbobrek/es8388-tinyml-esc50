# Builds/flashes the son model (uçtan uca) ölçüm düzeneği with ESP-IDF 5.5.3.
#   .\firmware\esp32_a1s_son_model\run.ps1 flash
param(
    [ValidateSet("build", "size", "flash", "monitor")]
    [string]$Action = "build",
    [string]$Port = "COM4"
)

$ErrorActionPreference = "Stop"

$env:IDF_PATH = "C:\Espressif\v5.5.3\esp-idf"
$env:IDF_TOOLS_PATH = "C:\Espressif\tools"
$env:IDF_PYTHON_ENV_PATH = Join-Path $env:IDF_TOOLS_PATH "python\v5.5.3\venv"
$env:ESP_IDF_VERSION = "5.5"
$env:ESP_ROM_ELF_DIR = Join-Path $env:IDF_TOOLS_PATH "esp-rom-elfs\20241011"

$python = Join-Path $env:IDF_PYTHON_ENV_PATH "Scripts\python.exe"
$toolPaths = @(
    (Join-Path $env:IDF_PYTHON_ENV_PATH "Scripts"),
    (Join-Path $env:IDF_TOOLS_PATH "cmake\3.30.2\bin"),
    (Join-Path $env:IDF_TOOLS_PATH "ninja\1.12.1"),
    (Join-Path $env:IDF_TOOLS_PATH "xtensa-esp-elf\esp-14.2.0_20251107\xtensa-esp-elf\bin")
)
$env:PATH = ($toolPaths -join ";") + ";" + $env:PATH

$idfArgs = @("-C", $PSScriptRoot)
switch ($Action) {
    "build" { $idfArgs += "build" }
    "size" { $idfArgs += "size" }
    "flash" { $idfArgs += @("-p", $Port, "flash") }
    "monitor" { $idfArgs += @("-p", $Port, "monitor") }
}

& $python (Join-Path $env:IDF_PATH "tools\idf.py") @idfArgs
exit $LASTEXITCODE

