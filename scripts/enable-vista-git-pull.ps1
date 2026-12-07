[CmdletBinding()]
param(
    [string]$RepoRoot,
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'VistaAI-FX'),
    [switch]$Update,
    [switch]$Disable,
    [switch]$NoLaunch,
    [switch]$NoShortcut
)
$ErrorActionPreference = 'Stop'
$marker = '# VistaAI FX managed desktop pull hook v1'
$official = '^(https://github\.com/vistaphantor/fx(\.git)?/?|git@github\.com:vistaphantor/fx(\.git)?|ssh://git@github\.com/vistaphantor/fx(\.git)?)$'
if (-not $RepoRoot) { $RepoRoot = if ($Update) { (Get-Location).Path } else { Join-Path $PSScriptRoot '..' } }

function GitValue {
    param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
    $answer = & git -C $RepoRoot @Arguments
    if ($LASTEXITCODE -ne 0 -or -not $answer) { throw ('Git did not resolve ' + ($Arguments -join ' ')) }
    return [string]($answer | Select-Object -First 1)
}

function VerifiedHead {
    $origin = GitValue remote get-url origin
    if ($origin -notmatch $official) { throw 'Only the official vistaphantor/fx origin is supported.' }
    $branch = GitValue symbolic-ref --quiet --short HEAD
    if ($branch -cne 'main') { return $null }
    $head = GitValue rev-parse HEAD
    $remoteHead = GitValue rev-parse --verify refs/remotes/origin/main
    # A local merge commit, local commits rebased onto main, or a detached/other branch cannot update the app.
    if ($head -cne $remoteHead) { return $null }
    if ($head -notmatch '^[0-9a-f]{40,64}$') { throw 'Invalid Git revision.' }
    return $head
}

function InstallRevision([string]$Head, [string]$State, [bool]$Silent) {
    $settings = Get-Content -LiteralPath (Join-Path $State 'settings.json') -Raw | ConvertFrom-Json
    $root = [IO.Path]::GetFullPath([string]$settings.installDir)
    $version = Join-Path (Join-Path $root 'revisions') $Head
    $lastRevision = Join-Path $State 'installed.txt'
    $launcher = Join-Path $version 'vista_desktop.py'
    if ($Silent -and (Test-Path -LiteralPath $lastRevision -PathType Leaf) -and
        ((Get-Content -LiteralPath $lastRevision -Raw).Trim() -ceq $Head) -and
        (Test-Path -LiteralPath $launcher -PathType Leaf)) { return }
    $lock = $null
    $temp = Join-Path ([IO.Path]::GetTempPath()) ('VistaAI-FX-pull-' + [Guid]::NewGuid().ToString('N'))
    try {
        $lock = [IO.File]::Open((Join-Path $State 'install.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
        New-Item -ItemType Directory -Path $temp | Out-Null
        $zip = Join-Path $temp 'source.zip'
        $payload = Join-Path $temp 'source'
        # Export only app code at the exact approved Git revision. Never copy the working tree,
        # .env, user logs, weights, another repo, or any newly fetched installer/hook.
        & git -C $RepoRoot archive --format=zip ('--output=' + $zip) $Head -- vista_desktop.py src/__init__.py src/config.py src/market_data.py src/tradingview.py src/desktop src/language src/strategy
        if ($LASTEXITCODE -ne 0) { throw 'Could not export the desktop app from this commit.' }
        Expand-Archive -LiteralPath $zip -DestinationPath $payload
        $argsForInstall = @('-NoLogo', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
            (Join-Path $State 'install.ps1'), '-SourceDir', $payload, '-InstallDir', $root, '-AppDir', $version)
        if ($Silent -or $settings.noLaunch) { $argsForInstall += '-NoLaunch' }
        if ($settings.noShortcut) { $argsForInstall += '-NoShortcut' }
        & powershell.exe @argsForInstall
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $launcher -PathType Leaf)) {
            throw 'The new app failed validation. The last shortcut was not replaced by the failed build.'
        }
        Set-Content -LiteralPath $lastRevision -Value $Head -Encoding ascii
        Write-Host ('VistaAI FX desktop install verified for ' + $Head.Substring(0, 8))
    } finally {
        if ($lock) { $lock.Dispose() }
        if (Test-Path -LiteralPath $temp -PathType Container) { Remove-Item -LiteralPath $temp -Recurse -Force }
    }
}

try {
    $gitDir = GitValue rev-parse --absolute-git-dir
    $common = GitValue rev-parse --path-format=absolute --git-common-dir
    if ([IO.Path]::GetFullPath($gitDir) -ine [IO.Path]::GetFullPath($common)) { throw 'Enable desktop updates from the main checkout, not a linked worktree.' }
    $state = Join-Path $gitDir 'vistaai-desktop'
    $hooks = Join-Path $gitDir 'hooks'
    $paths = @((Join-Path $hooks 'post-merge'), (Join-Path $hooks 'post-rewrite'))
    if ($Disable) {
        foreach ($path in $paths) {
            if ((Test-Path -LiteralPath $path -PathType Leaf) -and
                ((Get-Content -LiteralPath $path -Raw) -split '\n' -contains $marker)) {
                Remove-Item -LiteralPath $path
            }
        }
        Write-Host 'VistaAI FX updates are off in this checkout. The installed app and your data were kept.'
        exit 0
    }
    $head = VerifiedHead
    if ($Update) {
        if ($head) { InstallRevision -Head $head -State $state -Silent $true }
        exit 0
    }
    if (-not $head) { throw 'Pull origin/main in the local main checkout before enabling updates.' }
    $customHooks = & git -C $RepoRoot config --get core.hooksPath
    if ($LASTEXITCODE -eq 0 -and $customHooks) { throw 'This checkout uses a custom Git hooks folder. VistaAI will not replace it.' }
    foreach ($path in $paths) {
        if ((Test-Path -LiteralPath $path) -and
            (-not ((Get-Content -LiteralPath $path -Raw) -split '\n' -contains $marker))) {
            throw ('An existing Git hook was left alone: ' + (Split-Path $path -Leaf))
        }
    }
    New-Item -ItemType Directory -Path $state, $hooks -Force | Out-Null
    Copy-Item -LiteralPath $PSCommandPath -Destination (Join-Path $state 'update.ps1') -Force
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'install-vista-desktop.ps1') -Destination (Join-Path $state 'install.ps1') -Force
    @{installDir=[IO.Path]::GetFullPath($InstallDir); noLaunch=[bool]$NoLaunch; noShortcut=[bool]$NoShortcut} |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $state 'settings.json') -Encoding utf8
    InstallRevision -Head $head -State $state -Silent $false
    $body = @'
git_dir=$(git rev-parse --absolute-git-dir) || exit 0
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "$git_dir/vistaai-desktop/update.ps1" -Update || {
  echo "VistaAI desktop update did not finish; Git succeeded and your previous app was kept." >&2
}
exit 0
'@
    for ($index = 0; $index -lt $paths.Count; $index++) {
        if ($index -eq 0) { $gate = '[ "${1:-1}" = 0 ] || exit 0' }
        else { $gate = '[ "${1:-}" = rebase ] || exit 0' }
        $content = "#!/bin/sh`n$marker`n$gate`n$body`n".Replace("`r`n", "`n")
        [IO.File]::WriteAllText($paths[$index], $content, [Text.UTF8Encoding]::new($false))
    }
    Write-Host 'VistaAI FX will update automatically after a successful pull on main in this checkout.'
} catch {
    Write-Error -ErrorAction Continue ("VistaAI Git pull installation: " + $_.Exception.Message)
    exit 1
}
