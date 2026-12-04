$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'launch-installed.ps1')
Invoke-FunCADLauncher 'funcad' $args
exit $LASTEXITCODE
