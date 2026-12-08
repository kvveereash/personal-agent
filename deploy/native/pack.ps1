# Builds the kit the demo account installs from: the app, the built page, Python and its packages, so that account
# downloads nothing. Run it in your own account. Only what is named here is copied, so no .env, secrets, notes, test
# data or Git history can be in the kit. See restricted-account.md.
param(
    [string]$Kit = "C:\Users\Public\PersonalAgentKit",
    [string]$List = (Join-Path $env:USERPROFILE "PersonalAgent\protect.txt")
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$venv = Join-Path $repo ".venv"
if (-not (Test-Path "$repo\web\dist\index.html")) { throw "The web page isn't built. Run: cd web; npm run build" }
if (-not (Test-Path "$venv\pyvenv.cfg")) { throw "No .venv in the project." }
$base = ((Get-Content "$venv\pyvenv.cfg") -match '^home\s*=')[0] -replace '^home\s*=\s*', ''

function Copy-Folder($from, $to, [string[]]$skipFolders = @(), [string[]]$skipFiles = @()) {
    $options = @($from, $to, "/E", "/NFL", "/NDL", "/NJH", "/NJS", "/NP", "/R:1", "/W:1", "/XD", "__pycache__") +
        $skipFolders + @("/XF", "*.pyc") + $skipFiles
    robocopy @options | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "Copying $from failed (robocopy code $LASTEXITCODE)." }
}

# Only a folder this script made is ever replaced.
$marker = Join-Path $Kit "personal-agent.kit"
if (Test-Path $Kit) {
    if (-not (Test-Path $marker)) { throw "$Kit exists and was not made by this script. Nothing was touched." }
    Remove-Item -LiteralPath $Kit -Recurse -Force
}
New-Item -ItemType Directory -Force "$Kit\app" | Out-Null
Set-Content -LiteralPath $marker -Value "made by deploy\native\pack.ps1" -Encoding ascii

Copy-Folder "$repo\src" "$Kit\app\src" @("*.egg-info")
Copy-Folder "$repo\deploy\native" "$Kit\app\deploy\native" @() @("*.env", "*.secret")
Copy-Folder "$repo\web\dist" "$Kit\app\web\dist"
Copy-Item "$repo\pyproject.toml", "$repo\constraints.txt" "$Kit\app"
Copy-Folder $base "$Kit\python" @("$base\Lib\site-packages", "$base\Lib\test", "$base\Doc", "$base\tcl", "$base\Scripts")
# the editable install points back into your folder, so it is left out; setup-account.ps1 writes its own
Copy-Folder "$venv\Lib\site-packages" "$Kit\site-packages" @("personal_agent*") @("__editable__*", "*personal_agent*")
Copy-Item "$PSScriptRoot\setup-account.ps1", "$PSScriptRoot\check-isolation.ps1" $Kit

# What the new account must NOT be able to open: your list, your profile and the demo secrets in it.
$check = @()
if (Test-Path -LiteralPath $List) { $check += Get-Content -LiteralPath $List | Where-Object { $_ -match '^(close|check)\s' } }
else { Write-Warning "No list at $List, so only your profile folder will be checked." }
$check += "check $env:USERPROFILE"
foreach ($name in "demo.env", "postgres-admin.secret") {
    $file = Join-Path $env:USERPROFILE "PersonalAgent\$name"
    if (Test-Path -LiteralPath $file) { $check += "check $file" }
}
Set-Content -LiteralPath "$Kit\check.txt" -Value $check -Encoding utf8

$size = (Get-ChildItem -LiteralPath $Kit -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
"Kit ready: $Kit ({0:N0} MB)" -f $size
exit 0  # robocopy leaves a non-zero code behind even when it worked
