# Back up the demo's database (docs/w9-zero-cost-demo.md, "Backup and restore"). Run from anywhere:
#   powershell -File deploy\local-demo\backup.ps1
# The dump is made inside the database container and copied out: PowerShell's ">" would corrupt binary output.
param(
    [string]$Out = "$PSScriptRoot\backups",
    [string]$EnvFile = "$PSScriptRoot\.env.demo",
    [int]$Keep = 7
)
$ErrorActionPreference = "Stop"
$compose = @("compose", "--env-file", $EnvFile, "-f", "$PSScriptRoot\compose.yaml")

function Invoke-Compose {
    & docker @compose @args
    if ($LASTEXITCODE -ne 0) { throw "docker compose $($args -join ' ') failed ($LASTEXITCODE)" }
}

New-Item -ItemType Directory -Force $Out | Out-Null
$name = "pa-$(Get-Date -Format 'yyyyMMdd-HHmmss').dump"
Invoke-Compose exec -T db pg_dump -U pa -d pa -Fc -f "/tmp/$name"
Invoke-Compose exec -T db pg_restore --list --file /dev/null "/tmp/$name"  # readable before it counts as a backup
Invoke-Compose cp "db:/tmp/$name" "$Out\$name"
Invoke-Compose exec -T db rm "/tmp/$name"
# keep the newest $Keep dumps made by this script
Get-ChildItem $Out -Filter "pa-*.dump" | Sort-Object Name -Descending | Select-Object -Skip $Keep | Remove-Item
Write-Output "Backed up to $Out\$name"
