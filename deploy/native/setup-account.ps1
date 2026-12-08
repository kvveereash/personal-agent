# Run inside the demo account, from the kit that pack.ps1 built. It copies the app and Python into this account's own
# profile, checks that your private folders are closed, then makes this account's own database and asks for the demo's
# Groq key (typed hidden). Safe to run again: it updates the app and keeps the database and settings.
param(
    [string]$Account = "pademo",
    [switch]$SkipKey
)
$ErrorActionPreference = "Stop"
$kit = $PSScriptRoot
if ($env:USERNAME -ne $Account) { throw "Run this signed in as $Account, not as $env:USERNAME." }
if (-not (Test-Path "$kit\personal-agent.kit")) { throw "Run the copy of this script that is inside the kit." }
$home_ = $env:USERPROFILE
$app = Join-Path $home_ "pa-app"
$python = Join-Path $home_ "pa-python"
$config = Join-Path $home_ "PersonalAgent\demo.env"

function Copy-Folder($from, $to) {
    robocopy $from $to /E /NFL /NDL /NJH /NJS /NP /R:1 /W:1 | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "Copying $from failed (robocopy code $LASTEXITCODE)." }
}
function Invoke-Step([string[]]$arguments) {
    & "$app\.venv\Scripts\python.exe" "$app\deploy\native\run.py" @arguments
    if ($LASTEXITCODE -ne 0) { throw "run.py $($arguments -join ' ') stopped with code $LASTEXITCODE." }
}

"1/5  Checking that your private folders are closed to this account"
& "$kit\check-isolation.ps1"
if ($LASTEXITCODE -ne 0) { throw "Not isolated yet, so nothing was set up. Close the folders marked above first." }

"2/5  Copying Python and the app into this account (a few minutes)"
Copy-Folder "$kit\python" $python
Copy-Folder "$kit\app" $app
if (-not (Test-Path "$app\.venv\Scripts\python.exe")) {
    & "$python\python.exe" -m venv --without-pip "$app\.venv"
    if ($LASTEXITCODE -ne 0) { throw "Could not create the Python environment." }
}
Copy-Folder "$kit\site-packages" "$app\.venv\Lib\site-packages"
Set-Content -LiteralPath "$app\.venv\Lib\site-packages\personal-agent-src.pth" -Value "$app\src" -Encoding ascii

"3/5  This account's own database"
if (Test-Path -LiteralPath $config) { "     kept: $config is already there" }
else { Invoke-Step @("database") }

"4/5  The demo's Groq key"
$hasKey = [bool]((Get-Content -LiteralPath $config) -match '^GROQ_DEMO_API_KEY=.{20,}$')
if ($SkipKey) { "     skipped" }
elseif ($hasKey) { "     kept: a key is already saved" }
else { Invoke-Step @("key") }

"5/5  Checking settings and database"
if ($SkipKey -and -not $hasKey) { "     skipped: no key yet" }
else { Invoke-Step @("start", "--check-only") }

""
"Set up. Start the demo with:"
"    $app\deploy\native\start.ps1"
