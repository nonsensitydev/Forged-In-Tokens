[CmdletBinding()]
param(
    [switch]$Cpu,
    [ValidateSet("", "cu126", "cu128", "cu130")]
    [string]$Cuda = "",
    [switch]$Headless,
    [switch]$Desktop,
    [switch]$Blackwell,
    [string]$InstallDir = "",
    [switch]$Help
)

$ErrorActionPreference = "Stop"

$RepoUrl = "https://github.com/nonsensitydev/Forged-In-Tokens.git"
$DefaultInstallDir = if ($env:FIT_INSTALL_DIR) { $env:FIT_INSTALL_DIR } else { Join-Path $env:USERPROFILE "Forged-In-Tokens" }

function Show-Usage {
    @"
Forged In Tokens (FIT) - Windows Installer

Usage:
  install.bat [options]
  .\install.ps1 [options]
  irm https://raw.githubusercontent.com/nonsensitydev/Forged-In-Tokens/main/install.ps1 | iex

Options:
  -Cpu                  Install CPU-only PyTorch (no CUDA)
  -Cuda <channel>       PyTorch CUDA wheel channel: cu126, cu128, or cu130
                        (default: auto-detected via nvidia-smi)
  -Headless             Skip Node.js / Studio UI build (for remote fit-server nodes)
  -Desktop              Install optional desktop window extra (pywebview)
  -Blackwell            Install optional Blackwell/quantized extras (liger-kernel, torchao, bitsandbytes)
  -InstallDir <path>    Clone/install directory when run outside a FIT repo
                        (default: %USERPROFILE%\Forged-In-Tokens or %FIT_INSTALL_DIR%)
  -Help                 Show this help message and exit
"@
}

if ($Help) {
    Show-Usage
    exit 0
}

function Write-Step([string]$Message) {
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Write-Warn([string]$Message) {
    Write-Warning $Message
}

function Test-FitRepo([string]$Dir) {
    if (-not $Dir) { return $false }
    $pyproject = Join-Path $Dir "pyproject.toml"
    if (-not (Test-Path -LiteralPath $pyproject)) { return $false }
    return (Select-String -LiteralPath $pyproject -Pattern 'name = "forged-in-tokens"' -Quiet)
}

function Resolve-RepoDir {
    $scriptRoot = ""
    if ($PSScriptRoot) {
        $scriptRoot = $PSScriptRoot
    }
    if ($scriptRoot -and (Test-FitRepo $scriptRoot)) {
        return (Resolve-Path -LiteralPath $scriptRoot).Path
    }
    $cwd = (Get-Location).Path
    if (Test-FitRepo $cwd) {
        return $cwd
    }

    $target = if ($InstallDir) { $InstallDir } else { $DefaultInstallDir }
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        throw "git is required to clone FIT. Install Git for Windows (winget install Git.Git) and re-run."
    }

    $gitDir = Join-Path $target ".git"
    if ((Test-Path -LiteralPath $gitDir) -and (Test-FitRepo $target)) {
        Write-Step "Updating existing FIT clone at $target"
        git -C $target pull --ff-only
        if ($LASTEXITCODE -ne 0) {
            Write-Warn "Could not fast-forward $target; continuing with existing checkout."
        }
    } elseif ((Test-Path -LiteralPath $target) -and ((Get-ChildItem -LiteralPath $target -Force | Measure-Object).Count -gt 0)) {
        throw "Target directory $target already exists and is not a FIT clone. Pass -InstallDir <path>."
    } else {
        Write-Step "Cloning Forged In Tokens into $target"
        $parent = Split-Path -Parent $target
        if ($parent -and -not (Test-Path -LiteralPath $parent)) {
            New-Item -ItemType Directory -Path $parent -Force | Out-Null
        }
        git clone $RepoUrl $target
        if ($LASTEXITCODE -ne 0) {
            throw "git clone failed with exit code $LASTEXITCODE."
        }
    }
    return (Resolve-Path -LiteralPath $target).Path
}

function Ensure-Uv {
    $extraPaths = @(
        (Join-Path $env:USERPROFILE ".local\bin"),
        (Join-Path $env:USERPROFILE ".cargo\bin")
    )
    foreach ($p in $extraPaths) {
        if ((Test-Path -LiteralPath $p) -and ($env:Path -notlike "*$p*")) {
            $env:Path = "$p;$env:Path"
        }
    }
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        return
    }
    Write-Step "Installing uv (Python package manager)"
    Invoke-RestMethod -Uri "https://astral.sh/uv/install.ps1" | Invoke-Expression
    foreach ($p in $extraPaths) {
        if ((Test-Path -LiteralPath $p) -and ($env:Path -notlike "*$p*")) {
            $env:Path = "$p;$env:Path"
        }
    }
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "uv installation finished, but 'uv' was not found on PATH. Open a new terminal and re-run."
    }
}

function Get-PyTorchBackend {
    if ($Cpu) { return "cpu" }
    if ($Cuda) { return $Cuda }

    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        try {
            $out = & $smi.Source 2>$null | Out-String
            if ($out -match 'CUDA Version:\s*(\d+)\.(\d+)') {
                $major = [int]$Matches[1]
                $minor = [int]$Matches[2]
                if ($major -ge 13) { return "cu130" }
                if ($major -eq 12 -and $minor -ge 8) { return "cu128" }
                if ($major -eq 12 -and $minor -ge 6) { return "cu126" }
                Write-Warn "Detected NVIDIA driver CUDA $major.$minor (< 12.6). Falling back to CPU PyTorch (pass -Cuda cu126/cu128/cu130 to override)."
                return "cpu"
            }
        } catch {
            Write-Warn "Could not query nvidia-smi; falling back to CPU PyTorch."
        }
    }
    return "cpu"
}

$FitDir = Resolve-RepoDir
Push-Location -LiteralPath $FitDir
try {
    Write-Step "Installing Forged In Tokens in $FitDir"
    Ensure-Uv

    $Backend = Get-PyTorchBackend
    Write-Step "PyTorch backend: $Backend"

    $VenvPython = Join-Path $FitDir ".venv\Scripts\python.exe"
    $FitExe = Join-Path $FitDir ".venv\Scripts\fit.exe"

    if ($Backend -eq "cu130") {
        $syncArgs = @("sync", "--locked", "--python", "3.12", "--no-dev")
        if ($Desktop) { $syncArgs += @("--extra", "desktop") }
        if ($Blackwell) { $syncArgs += @("--extra", "blackwell") }
        Write-Step "Syncing Python 3.12 environment (uv $($syncArgs -join ' '))"
        & uv @syncArgs
        if ($LASTEXITCODE -ne 0) {
            throw "uv sync failed with exit code $LASTEXITCODE."
        }
    } else {
        Write-Step "Creating Python 3.12 virtual environment (.venv)"
        & uv venv --python 3.12 --allow-existing .venv
        if ($LASTEXITCODE -ne 0) {
            throw "uv venv failed with exit code $LASTEXITCODE."
        }
        Write-Step "Installing PyTorch ($Backend) from PyTorch wheel index"
        & uv pip install --python $VenvPython `
            --index-url "https://download.pytorch.org/whl/$Backend" `
            --extra-index-url "https://pypi.org/simple" `
            "torch>=2.7"
        if ($LASTEXITCODE -ne 0) {
            throw "PyTorch installation failed with exit code $LASTEXITCODE."
        }
        $extraList = @()
        if ($Desktop) { $extraList += "desktop" }
        if ($Blackwell) { $extraList += "blackwell" }
        $spec = if ($extraList.Count -gt 0) { ".[$($extraList -join ',')]" } else { "." }
        Write-Step "Installing FIT package and dependencies (-e $spec)"
        & uv pip install --python $VenvPython -e $spec
        if ($LASTEXITCODE -ne 0) {
            throw "FIT installation failed with exit code $LASTEXITCODE."
        }
    }

    if (-not $Headless) {
        $nodeCmd = Get-Command node -ErrorAction SilentlyContinue
        $npmCmd = Get-Command npm -ErrorAction SilentlyContinue
        if ($nodeCmd -and $npmCmd) {
            $nodeVer = (& node -p "process.versions.node" 2>$null).Trim()
            $nodeMajor = 0
            if ($nodeVer -match '^(\d+)\.') { $nodeMajor = [int]$Matches[1] }
            if ($nodeMajor -ge 20) {
                Write-Step "Building Studio UI (Node.js v$nodeVer)"
                Push-Location -LiteralPath (Join-Path $FitDir "ui")
                try {
                    & npm ci
                    if ($LASTEXITCODE -ne 0) {
                        Write-Warn "npm ci failed; falling back to npm install."
                        & npm install
                        if ($LASTEXITCODE -ne 0) {
                            throw "npm install failed with exit code $LASTEXITCODE."
                        }
                    }
                    & npm run build
                    if ($LASTEXITCODE -ne 0) {
                        throw "Studio UI build failed with exit code $LASTEXITCODE."
                    }
                } finally {
                    Pop-Location
                }
            } else {
                Write-Warn "Node.js 20+ is required to build the Studio UI (found v$nodeVer)."
                Write-Warn "Install Node.js LTS via: winget install OpenJS.NodeJS.LTS"
                Write-Warn "Then run: cd `"$FitDir\ui`"; npm ci; npm run build"
            }
        } else {
            Write-Warn "Node.js / npm not found. Skipping Studio UI build."
            Write-Warn "Install Node.js LTS via: winget install OpenJS.NodeJS.LTS"
            Write-Warn "Then run: cd `"$FitDir\ui`"; npm ci; npm run build"
        }
    } else {
        Write-Step "Headless mode: skipping Studio UI build"
    }

    Write-Step "Running smoke check"
    & $FitExe --help | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "FIT CLI smoke check failed with exit code $LASTEXITCODE."
    }
    & $FitExe hardware --device cpu
    if ($LASTEXITCODE -ne 0) {
        Write-Warn "Hardware probe returned non-zero (continuing)."
    }

    $uiIndex = Join-Path $FitDir "ui\dist\index.html"
    Write-Host "`nForged In Tokens installed successfully in $FitDir`n" -ForegroundColor Green
    Write-Host "Next steps:"
    if (-not $Headless -and (Test-Path -LiteralPath $uiIndex)) {
        Write-Host "  Launch Studio UI:       double-click `"$FitDir\Open FIT Studio.cmd`""
        Write-Host "  (or via terminal):      `"$FitExe`" studio"
    } else {
        Write-Host "  Launch Studio UI:       `"$FitExe`" studio  (build ui\dist first if skipped)"
    }
    Write-Host "  Start headless server:  `"$FitDir\.venv\Scripts\fit-server.exe`" --projects-root `"$env:USERPROFILE\FIT_Projects`""
    Write-Host "  CLI help:               `"$FitExe`" --help"
} finally {
    Pop-Location
}
