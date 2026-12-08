# Stops the demo account from opening the folders you list, and nothing else. Run it in your own account.
#   .\deploy\native\protect.ps1            shows what would change
#   .\deploy\native\protect.ps1 -Apply     adds one "deny" rule on each listed folder or file
#   .\deploy\native\protect.ps1 -Undo      removes those rules
# The list is a private file outside the project: one "close <full path>" per line ("check <path>" lines are only
# tested, by check-isolation.ps1). Windows applies a folder's rule to what is inside it. Your own access, owners and
# every other account stay as they are.
param(
    [string]$Account = "pademo",
    [string]$List = (Join-Path $env:USERPROFILE "PersonalAgent\protect.txt"),
    [switch]$Apply,
    [switch]$Undo
)
$ErrorActionPreference = "Stop"
if ($Apply -and $Undo) { throw "Use -Apply or -Undo, not both." }
if (-not (Test-Path -LiteralPath $List)) { throw "No list at $List." }
$paths = @(Get-Content -LiteralPath $List | Where-Object { $_ -match '^close\s+(.+?)\s*$' } | ForEach-Object { $Matches[1] })
if (-not $paths) { throw "The list has no 'close' lines." }

# Never a whole drive, Windows' own folders or the profiles folder.
$never = "^[A-Za-z]:\\?$|^[A-Za-z]:\\(Windows|Program Files|Program Files \(x86\)|ProgramData|Users)(\\|$)"
foreach ($path in $paths) {
    if ([IO.Path]::GetFullPath($path) -match $never) { throw "Refusing to change $path." }
}
if ($Apply -or $Undo) {
    if (-not (Get-LocalUser -Name $Account -ErrorAction SilentlyContinue)) { throw "There is no account called $Account." }
}

$failed = @()
foreach ($path in $paths) {
    if (-not (Test-Path -LiteralPath $path)) { Write-Warning "Not there: $path"; continue }
    $rule = if (Test-Path -LiteralPath $path -PathType Container) { "${Account}:(OI)(CI)F" } else { "${Account}:F" }
    if ($Undo) { $arguments = @($path, "/remove:d", $Account, "/Q") }
    else { $arguments = @($path, "/deny", $rule, "/Q") }
    if (-not ($Apply -or $Undo)) { "would run: icacls `"$path`" $($arguments[1]) $($arguments[2])"; continue }
    $ErrorActionPreference = "Continue"
    icacls @arguments | Out-Null
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -eq 0) { "done      $path" } else { "FAILED    $path"; $failed += $path }
}
if (-not ($Apply -or $Undo)) { "Nothing was changed. Add -Apply to make these changes." }
if ($failed) {
    "Windows did not let this account change: $($failed -join ', '). Run the same icacls line for these as administrator."
    exit 1
}
