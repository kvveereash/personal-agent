# Run in the demo account: tries to open everything it must not be able to open. Nothing is read or changed; a file is
# opened and closed at once, a folder's first entry is asked for. Exit code 0 only when every one is refused.
param(
    [string]$List = (Join-Path $PSScriptRoot "check.txt"),
    [string]$Report = (Join-Path $PSScriptRoot "isolation-report.txt")
)
$ErrorActionPreference = "Stop"

function Get-Access([string]$path) {
    try {
        if ([IO.Directory]::Exists($path)) {
            foreach ($entry in [IO.Directory]::EnumerateFileSystemEntries($path)) { break }
            return "OPEN"
        }
        $stream = [IO.File]::Open($path, "Open", "Read", "ReadWrite")
        $stream.Close()
        return "OPEN"
    } catch {
        $why = $_.Exception.GetBaseException()
        if ($why -is [UnauthorizedAccessException]) { return "closed" }
        return "UNCLEAR ($($why.GetType().Name))"
    }
}

$targets = @(Get-Content -LiteralPath $List -Encoding UTF8 |
    Where-Object { $_ -match '^(close|check)\s+(.+?)\s*$' } | ForEach-Object { $Matches[2] })
foreach ($other in Get-ChildItem C:\Users -Directory | Where-Object Name -notin "Public", $env:USERNAME) {
    if ((Get-Access $other.FullName) -ne "OPEN") { $targets += $other.FullName; continue }
    # its names can be listed (a left-over profile, say): what matters is whether anything in it can be opened
    $targets += @(Get-ChildItem -LiteralPath $other.FullName -Force |
        Where-Object { -not ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) } | ForEach-Object FullName)
}
$targets = $targets | Select-Object -Unique

$administrator = [bool]((whoami /groups) -match "S-1-5-32-544")
$lines = @("account: $env:USERNAME", "administrator: $administrator")
$bad = 0
foreach ($path in $targets) {
    $access = Get-Access $path
    if ($access -ne "closed") { $bad++ }
    $lines += "{0,-8} {1}" -f $access, $path
}
# folders on C: that are not on your list and that this account can still open, so that nothing is missed silently
$system = "Windows", "Program Files", "Program Files (x86)", "ProgramData", "Users", "Boot", "Drivers", "PerfLogs",
    "inetpub"
$others = @(Get-ChildItem C:\ -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -notin $system -and $_.FullName -notin $targets -and (Get-Access $_.FullName) -eq "OPEN" } |
    ForEach-Object Name)
$lines += "open and not on the list: " + $(if ($others) { $others -join ", " } else { "none" })
$lines += "result: " + $(if ($bad -eq 0 -and -not $administrator) { "PASS" } else { "FAIL ($bad not closed)" })
$lines
try { Set-Content -LiteralPath $Report -Value $lines -Encoding utf8 } catch { Write-Warning "Could not write $Report" }
if ($bad -or $administrator) { exit 1 }
exit 0
