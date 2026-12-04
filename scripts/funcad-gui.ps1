$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'launch-installed.ps1')
Invoke-FunCADLauncher 'funcad-dashboard' (@('--enable-launch') + $args) | ForEach-Object {
    Write-Host $_
    if ($_ -match '^New task: (http://\S+)$') {
        # Use the server's actual port, base path and launch capability.
        $url = [UriBuilder]::new($Matches[1])
        $url.Host = 'localhost'
        Invoke-WebRequest -UseBasicParsing -Uri $url.Uri -TimeoutSec 15 | Out-Null
        Start-Process $url.Uri.AbsoluteUri
    }
}
exit $LASTEXITCODE
