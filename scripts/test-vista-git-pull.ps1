[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$test = Join-Path $env:RUNNER_TEMP ('VistaAI Git Pull ' + [Guid]::NewGuid().ToString('N'))
$origin = Join-Path $test 'fixture origin'
$client = Join-Path $test 'fixture checkout'
$installed = Join-Path $test 'installed app'
New-Item -ItemType Directory -Path $origin | Out-Null

function RunGit {
    param([string]$Path, [Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
    $output = & git -C $Path @Arguments
    if ($LASTEXITCODE -ne 0) { throw ('Git failed: ' + ($Arguments -join ' ')) }
    return $output
}
function AssertRevision([string]$Expected, [string]$Marker) {
    $state = Join-Path $client '.git\vistaai-desktop\installed.txt'
    if ((Get-Content -LiteralPath $state -Raw).Trim() -ne $Expected) { throw 'Wrong installed revision.' }
    $app = Join-Path $installed ("revisions\" + $Expected)
    $flag = Join-Path $app 'src\desktop\revision_marker.py'
    if ((Get-Content -LiteralPath $flag -Raw).Trim() -ne ("# " + $Marker)) { throw 'App files did not update.' }
    if (Test-Path -LiteralPath (Join-Path $app 'src\desktop\private-untracked.py')) { throw 'Local untracked content was copied.' }
    $desktop = [Environment]::GetFolderPath([Environment+SpecialFolder]::DesktopDirectory)
    $wsh = New-Object -ComObject WScript.Shell
    $lnk = $wsh.CreateShortcut((Join-Path $desktop 'VistaAI FX.lnk'))
    if ($lnk.Arguments -notlike ('*' + $Expected + '*')) { throw 'Shortcut does not point to the installed revision.' }
}
try {
    RunGit $origin init -b main | Out-Null
    RunGit $origin config user.email ci@example.invalid | Out-Null
    RunGit $origin config user.name 'VistaAI Windows CI' | Out-Null
    Copy-Item -LiteralPath (Join-Path $source 'vista_desktop.py') -Destination $origin
    Copy-Item -LiteralPath (Join-Path $source 'src'), (Join-Path $source 'scripts') -Destination $origin -Recurse
    Copy-Item -LiteralPath (Join-Path $source '.gitignore') -Destination $origin
    Set-Content -LiteralPath (Join-Path $origin 'src\desktop\revision_marker.py') -Value '# revision one' -Encoding ascii
    RunGit $origin add . | Out-Null
    RunGit $origin commit -m 'Fixture one' | Out-Null
    $first = RunGit $origin rev-parse HEAD
    & git clone --quiet $origin $client
    if ($LASTEXITCODE -ne 0) { throw 'Fixture checkout failed.' }
    # The installer only accepts the canonical origin name and exact tracking ref.
    # Actual test fetches use a separate local fixture remote; no test fetch hits GitHub.
    RunGit $client remote set-url origin https://github.com/vistaphantor/fx.git | Out-Null
    RunGit $client remote add fixture $origin | Out-Null
    $hook = Join-Path $client '.git\hooks\post-merge'
    Set-Content -LiteralPath $hook -Value '# Existing unrelated hook' -Encoding ascii
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $client 'scripts\enable-vista-git-pull.ps1') -RepoRoot $client -InstallDir $installed -NoLaunch
    if ($LASTEXITCODE -eq 0 -or (Get-Content -LiteralPath $hook -Raw).Trim() -ne '# Existing unrelated hook') {
        throw 'An existing custom hook must be preserved.'
    }
    Remove-Item -LiteralPath $hook
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $client 'scripts\enable-vista-git-pull.ps1') -RepoRoot $client -InstallDir $installed -NoLaunch
    if ($LASTEXITCODE -ne 0) { throw 'Could not enable the desktop pull hook.' }
    AssertRevision $first 'revision one'

    Set-Content -LiteralPath (Join-Path $client 'src\desktop\private-untracked.py') -Value '# do not copy' -Encoding ascii
    Set-Content -LiteralPath (Join-Path $origin 'src\desktop\revision_marker.py') -Value '# revision two' -Encoding ascii
    RunGit $origin commit -am 'Fixture two' | Out-Null
    $second = RunGit $origin rev-parse HEAD
    RunGit $client fetch fixture 'main:refs/remotes/origin/main' | Out-Null
    RunGit $client pull --ff-only fixture main | Out-Null
    AssertRevision $second 'revision two'
    if (-not (Test-Path -LiteralPath (Join-Path $installed "revisions\$first\vista_desktop.py"))) { throw 'Prior version was unexpectedly removed.' }

    Set-Content -LiteralPath (Join-Path $origin 'src\desktop\revision_marker.py') -Value '# revision three' -Encoding ascii
    RunGit $origin commit -am 'Fixture three' | Out-Null
    $third = RunGit $origin rev-parse HEAD
    RunGit $client fetch fixture 'main:refs/remotes/origin/main' | Out-Null
    RunGit $client pull --rebase fixture main | Out-Null
    AssertRevision $third 'revision three'

    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $client 'scripts\enable-vista-git-pull.ps1') -RepoRoot $client -Disable
    if ($LASTEXITCODE -ne 0 -or (Test-Path -LiteralPath $hook)) { throw 'Opt-out did not remove its hook.' }
    AssertRevision $third 'revision three'
    Write-Host 'Verified Git fast-forward pull, pull --rebase, desktop shortcut updates, and opt-out.'
} finally {
    if (Test-Path -LiteralPath $test -PathType Container) { Remove-Item -LiteralPath $test -Recurse -Force }
}
