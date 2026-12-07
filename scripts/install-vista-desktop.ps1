[CmdletBinding()]
param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'VistaAI-FX'),
    [string]$SourceDir = (Join-Path $PSScriptRoot '..'),
    [string]$AppDir,
    [switch]$NoLaunch,
    [switch]$NoShortcut,
    [switch]$WithModelRuntime
)

$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath $SourceDir).Path
$install = [System.IO.Path]::GetFullPath($InstallDir)
$app = if ($AppDir) { [IO.Path]::GetFullPath($AppDir) } else { Join-Path $install 'app' }
$entry = Join-Path $app 'vista_desktop.py'
$venv = Join-Path $install 'venv'
$python = Join-Path $venv 'Scripts\python.exe'
$pythonw = Join-Path $venv 'Scripts\pythonw.exe'
$probe = 'import sys, tkinter; assert sys.version_info[:2] >= (3,11); print(sys.executable)'
try {
    if (-not $env:LOCALAPPDATA) { throw 'Windows LOCALAPPDATA could not be resolved.' }
    if ([IO.Path]::GetPathRoot($install) -eq $install) { throw 'InstallDir must be a dedicated folder, not a drive root.' }
    if (-not $app.StartsWith($install.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'AppDir must be inside the VistaAI FX install folder.'
    }
    if ($app.TrimEnd('\') -ieq $source.TrimEnd('\')) { throw 'Run the installer from the repository or extracted installer folder, not the installed app.' }
    if (-not (Test-Path -LiteralPath $pythonw -PathType Leaf)) {
        if (Get-Command py.exe -ErrorAction SilentlyContinue) {
            & py.exe -3 -c $probe
            if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.11 or newer with Tcl/Tk, then double-click the installer again.' }
            & py.exe -3 -m venv $venv
        } else {
            $native = Get-Command python.exe -ErrorAction SilentlyContinue
            if (-not $native) { throw 'Install Python 3.11 or newer with Tcl/Tk from python.org, then try again.' }
            & $native.Source -c $probe
            if ($LASTEXITCODE -ne 0) { throw 'Python 3.11+ with Tcl/Tk is required. Use the official python.org installer.' }
            & $native.Source -m venv $venv
        }
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $pythonw -PathType Leaf)) {
            throw 'Could not create the application Python environment.'
        }
    }
    New-Item -ItemType Directory -Path $app, (Join-Path $app 'src'), (Join-Path $install 'data') -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $source 'vista_desktop.py') -Destination $entry -Force
    Copy-Item -LiteralPath (Join-Path $source 'src\__init__.py') -Destination (Join-Path $app 'src\__init__.py') -Force
    foreach ($name in @('config.py', 'market_data.py', 'tradingview.py')) {
        Copy-Item -LiteralPath (Join-Path $source ('src\' + $name)) -Destination (Join-Path (Join-Path $app 'src') $name) -Force
    }
    foreach ($package in @('desktop', 'language', 'strategy')) {
        $folder = Join-Path $source ('src\' + $package)
        $dest = Join-Path $app ('src\' + $package)
        New-Item -ItemType Directory -Path $dest -Force | Out-Null
        # Only tracked application code types, never .env, repo metadata, models, journals, or caches.
        foreach ($file in (Get-ChildItem -LiteralPath $folder -Filter '*.py' -File -Recurse)) {
            $relative = $file.FullName.Substring($folder.Length).TrimStart('\')
            $target = Join-Path $dest $relative
            New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
            Copy-Item -LiteralPath $file.FullName -Destination $target -Force
        }
    }
    & $python $entry --headless-smoke
    if ($LASTEXITCODE -ne 0) { throw 'VistaAI FX did not pass the startup smoke check.' }
    if ($WithModelRuntime) {
        & $python -m pip --disable-pip-version-check install 'torch>=2.6,<3' --index-url 'https://download.pytorch.org/whl/cpu'
        if ($LASTEXITCODE -ne 0) { throw 'Could not install CPU PyTorch in the private app Python environment.' }
        & $python -c "import torch; print('PyTorch runtime ready: ' + torch.__version__)"
        if ($LASTEXITCODE -ne 0) { throw 'PyTorch installed but could not be imported.' }
    }
    if (-not $NoShortcut) {
        $desktop = [Environment]::GetFolderPath([Environment+SpecialFolder]::DesktopDirectory)
        if (-not $desktop -or -not (Test-Path -LiteralPath $desktop -PathType Container)) {
            throw 'Could not find your Windows Desktop folder to place the shortcut.'
        }
        $wsh = New-Object -ComObject WScript.Shell
        $shortcut = $wsh.CreateShortcut((Join-Path $desktop 'VistaAI FX.lnk'))
        $shortcut.TargetPath = $pythonw
        $shortcut.Arguments = '"' + $entry + '"'
        $shortcut.WorkingDirectory = $app
        $shortcut.Description = 'VistaAI FX desktop: paper bot, local model chat, tool trace, and logs'
        $shortcut.Save()
    }
    if (-not $NoLaunch) {
        Start-Process -FilePath $pythonw -ArgumentList ('"' + $entry + '"') -WorkingDirectory $app
    }
    Write-Host 'VistaAI FX is installed for your Windows account.'
} catch {
    Write-Error -ErrorAction Continue ("VistaAI FX install failed: " + $_.Exception.Message)
    exit 1
}
