# Restore a backup.ps1 dump over the demo's database. THIS REPLACES THE CURRENT DATA, so -Overwrite is required:
#   powershell -File deploy\local-demo\restore.ps1 -Dump deploy\local-demo\backups\pa-....dump -Overwrite
# The dump is read first, before anything stops. The app is stopped while the database is restored, in one
# transaction (a restore that fails changes nothing), then started again.
param(
    [Parameter(Mandatory = $true)][string]$Dump,
    [string]$EnvFile = "$PSScriptRoot\.env.demo",
    [switch]$Overwrite
)
$ErrorActionPreference = "Stop"
if (-not $Overwrite) { throw "Restoring replaces the current data. Run again with -Overwrite if you mean it." }
if (-not (Test-Path $Dump)) { throw "No such dump: $Dump" }
$compose = @("compose", "--env-file", $EnvFile, "-f", "$PSScriptRoot\compose.yaml")

function Invoke-Compose {
    & docker @compose @args
    if ($LASTEXITCODE -ne 0) { throw "docker compose $($args -join ' ') failed ($LASTEXITCODE)" }
}

Invoke-Compose cp $Dump "db:/tmp/restore.dump"
Invoke-Compose exec -T db pg_restore --list --file /dev/null /tmp/restore.dump  # not a readable dump: stop here
Invoke-Compose stop app
try {
    Invoke-Compose exec -T db pg_restore -U pa -d pa --clean --if-exists --no-owner --single-transaction `
        /tmp/restore.dump
}
finally {
    Invoke-Compose exec -T db rm -f /tmp/restore.dump
    Invoke-Compose start app
}
Write-Output "Restored $Dump"
