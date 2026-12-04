# Shared by the CLI and the dashboard. Keep the caller's workspace.
function Invoke-FunCADLauncher([string]$Name, [string[]]$Arguments) {
    $install = if ($env:FUNCAD_HOME) { $env:FUNCAD_HOME } else { Join-Path $HOME '.funcad' }
    $record = Join-Path $install 'setup.json'
    if ((Test-Path -LiteralPath $record) -and
        (Get-Content -Raw -LiteralPath $record | ConvertFrom-Json).platform -eq 'windows') {
        $launcher = Join-Path $install "bin\$Name.cmd"
        if (!(Test-Path -LiteralPath $launcher)) {
            throw "Missing $launcher. Run native Windows setup again (docs/windows.md)."
        }
        # cmd expands these variables once. Keep user text out of the command that it parses
        # for %variables%, and quote each word for the Python executable in the batch file.
        $words = foreach ($arg in $Arguments) {
            $escaped = $arg -replace '(\\*)"', '$1$1""' -replace '(\\+)$', '$1$1'
            '"' + $escaped + '"'
        }
        $previousLauncher = $env:FUNCAD_PS_LAUNCHER
        $previousArguments = $env:FUNCAD_PS_ARGUMENTS
        try {
            $env:FUNCAD_PS_LAUNCHER = '"' + $launcher + '"'
            $env:FUNCAD_PS_ARGUMENTS = $words -join ' '
            if ($Arguments.Count) {
                & $env:ComSpec /d /v:off /c '%FUNCAD_PS_LAUNCHER%' '%FUNCAD_PS_ARGUMENTS%'
            } else {
                & $env:ComSpec /d /v:off /c '%FUNCAD_PS_LAUNCHER%'
            }
        } finally {
            $env:FUNCAD_PS_LAUNCHER = $previousLauncher
            $env:FUNCAD_PS_ARGUMENTS = $previousArguments
        }
        return
    }

    $missing = 'No FunCAD-Harness installation found. Run setup in the default WSL2 distribution or in native Windows (docs/windows.md).'
    if (!(Get-Command wsl.exe -ErrorAction SilentlyContinue)) { throw $missing }
    & wsl.exe -e bash -lc "test -x ~/.funcad/bin/$Name"
    if ($LASTEXITCODE -ne 0) { throw $missing }

    # Bash ANSI-C quoting keeps each argument literal, including empty arguments.
    # Keep double quotes out of the Windows command line for Windows PowerShell 5.1.
    $words = foreach ($arg in $Arguments) {
        $literal = $arg.Replace('\', '\\').Replace("'", "\'").Replace('"', '\x22')
        "$" + "'" + $literal.Replace("`r", '\r').Replace("`n", '\n') + "'"
    }
    & wsl.exe -e bash -lc ("exec ~/.funcad/bin/$Name " + ($words -join ' '))
}
