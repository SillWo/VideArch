param(
    [switch]$Check,
    [string]$Config
)

function Get-ExecutablePath([string]$Name) {
    $command = Get-Command $Name -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $command) { return $null }
    $path = $command.Source
    if (-not $path) { $path = $command.Definition }
    if ($Name -match '^python(3)?$' -and $path -match '\\Microsoft\\WindowsApps\\') { return $null }
    return $path
}

function Invoke-InstallerCommand([string]$Executable, [string[]]$Arguments) {
    $output = & $Executable @Arguments 2>&1
    return [pscustomobject]@{ ExitCode = $LASTEXITCODE; Output = (($output | Out-String).Trim()) }
}

function Invoke-WingetInstall([string]$Winget, [string]$PackageId) {
    return Invoke-InstallerCommand $Winget @('install', '--exact', '--id', $PackageId, '--accept-package-agreements', '--accept-source-agreements')
}

function Invoke-NativeBootstrap([string]$Executable, [string[]]$Arguments) {
    $output = & $Executable @Arguments 2>&1
    return [pscustomobject]@{ ExitCode = $LASTEXITCODE; Output = @($output) }
}

function Test-PythonCandidate([string]$Executable, [string[]]$Prefix = @()) {
    $probe = Invoke-InstallerCommand $Executable ($Prefix + @('-B', '-c', 'import json,sys,venv,ensurepip; print(json.dumps(dict(version=chr(46).join(map(str,sys.version_info[:3])),executable=sys.executable)))'))
    if ($probe.ExitCode -ne 0) { return $null }
    try { $details = $probe.Output | ConvertFrom-Json -ErrorAction Stop } catch { return $null }
    if (-not $details.version -or -not $details.executable -or $details.version -notmatch '^(\d+)\.(\d+)\.(\d+)$') { return $null }
    $version = [version]$details.version
    if ($version -lt [version]'3.12') { return $null }
    return [pscustomobject]@{ Executable = [string]$details.executable; Prefix = @(); Version = [string]$details.version }
}

function Find-NativePython {
    foreach ($name in @('python', 'python3')) {
        $path = Get-ExecutablePath $name
        if ($path) {
            $candidate = Test-PythonCandidate $path
            if ($candidate) { return $candidate }
        }
    }
    $launcher = Get-ExecutablePath 'py'
    if ($launcher) {
        foreach ($minor in @('3.13', '3.12')) {
            $candidate = Test-PythonCandidate $launcher @("-$minor")
            if ($candidate) { return $candidate }
        }
    }
    # Known per-user and machine install locations cover newly installed Python
    # even when the current shell has not refreshed PATH yet.
    $roots = @($env:LOCALAPPDATA, $env:ProgramFiles, ${env:ProgramFiles(x86)}) | Where-Object { $_ }
    foreach ($root in $roots) {
        foreach ($minor in @('313', '312')) {
            foreach ($relative in @("Programs\Python\Python$minor\python.exe", "Python$minor\python.exe")) {
                $known = Join-Path $root $relative
                if (Test-Path -LiteralPath $known) {
                    $candidate = Test-PythonCandidate $known
                    if ($candidate) { return $candidate }
                }
            }
        }
    }
    return $null
}

function Test-NativeFfmpeg([string]$Name) {
    $path = Get-ExecutablePath $Name
    if (-not $path) { return $null }
    $result = Invoke-InstallerCommand $path @('-version')
    if ($result.ExitCode -eq 0) { return $path }
    return $null
}

function Test-NativeCodec([string]$Executable, [string]$Codec) {
    $result = Invoke-InstallerCommand $Executable @('-hide_banner', '-encoders')
    return ($result.ExitCode -eq 0 -and $result.Output -match $Codec)
}

function Refresh-InstallerPath {
    $parts = @($env:Path -split ';')
    foreach ($scope in @('Machine', 'User')) {
        try { $value = [Environment]::GetEnvironmentVariable('Path', $scope) } catch { $value = $null }
        if ($value) { $parts += $value -split ';' }
    }
    $env:Path = (($parts | Where-Object { $_ } | Select-Object -Unique) -join ';')
}

function Find-WingetFfmpeg {
    $paths = @()
    $links = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links\ffmpeg.exe'
    if ($env:LOCALAPPDATA) { $paths += $links }
    $packages = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages'
    if ($env:LOCALAPPDATA -and (Test-Path -LiteralPath $packages)) {
        $queue = New-Object System.Collections.Queue
        Get-ChildItem -LiteralPath $packages -Directory -Filter 'Gyan.FFmpeg*' -ErrorAction SilentlyContinue | ForEach-Object { $queue.Enqueue(@($_.FullName, 0)) }
        $visited = 0
        while ($queue.Count -gt 0 -and $visited -lt 200) {
            $entry = $queue.Dequeue()
            $directory = [string]$entry[0]
            $depth = [int]$entry[1]
            $visited++
            $bin = Join-Path $directory 'bin\ffmpeg.exe'
            if (Test-Path -LiteralPath $bin) { $paths += $bin }
            if ($depth -lt 5) {
                Get-ChildItem -LiteralPath $directory -Directory -ErrorAction SilentlyContinue | ForEach-Object { $queue.Enqueue(@($_.FullName, $depth + 1)) }
            }
        }
    }
    foreach ($path in $paths) {
        if (Test-Path -LiteralPath $path) {
            $result = Invoke-InstallerCommand $path @('-version')
            if ($result.ExitCode -eq 0 -and (Test-NativeCodec $path 'libx264') -and (Test-NativeCodec $path 'libopus')) { return $path }
        }
    }
    return $null
}

function Write-InstallerJson($Status) {
    [Console]::Out.WriteLine(($Status | ConvertTo-Json -Depth 5 -Compress))
}

function Invoke-NativeInstaller([switch]$CheckOnly, [string]$ConfigPath) {
    $python = Find-NativePython
    $pythonCommand = Get-ExecutablePath 'python'
    $ffmpeg = Test-NativeFfmpeg 'ffmpeg'
    $ffprobe = Test-NativeFfmpeg 'ffprobe'
    $h264 = $false
    $opus = $false
    if ($ffmpeg) { $h264 = Test-NativeCodec $ffmpeg 'libx264'; $opus = Test-NativeCodec $ffmpeg 'libopus' }
    $missing = @()
    if (-not $python -or -not $pythonCommand -or $pythonCommand -ne $python.Executable) { $missing += 'python' }
    if (-not $ffmpeg -or -not $ffprobe -or -not $h264 -or -not $opus) { $missing += 'ffmpeg' }
    if ($CheckOnly) {
        Write-InstallerJson ([pscustomobject]@{ ok = ($missing.Count -eq 0); platform = 'windows'; python = $(if ($python) { $python.Version } else { $null }); ffmpeg = [bool]$ffmpeg; ffprobe = [bool]$ffprobe; libx264 = [bool]$h264; libopus = [bool]$opus; missing = $missing })
        if ($missing.Count) { return 1 }; return 0
    }
    $installed = @()
    if ($missing.Count) {
        $winget = Get-ExecutablePath 'winget'
        if (-not $winget) { throw 'winget is required to install missing Python or FFmpeg. Install App Installer, then rerun this script.' }
        if ('python' -in $missing) {
            $result = Invoke-WingetInstall $winget 'Python.Python.3.13'
            if ($result.ExitCode -ne 0) { throw "winget could not install Python (exit $($result.ExitCode)). Check administrator permissions and retry. $($result.Output)" }
            $installed += 'python'
        }
        if ('ffmpeg' -in $missing) {
            $result = Invoke-WingetInstall $winget 'Gyan.FFmpeg'
            if ($result.ExitCode -ne 0) { throw "winget could not install FFmpeg (exit $($result.ExitCode)). Check administrator permissions and retry. $($result.Output)" }
            $installed += 'ffmpeg'
        }
        Refresh-InstallerPath
        $python = Find-NativePython
        $pythonCommand = Get-ExecutablePath 'python'
        $ffmpeg = Test-NativeFfmpeg 'ffmpeg'
        if (-not $ffmpeg -or -not (Test-NativeCodec $ffmpeg 'libx264') -or -not (Test-NativeCodec $ffmpeg 'libopus')) { $ffmpeg = Find-WingetFfmpeg }
        if (-not $ffprobe) { $ffprobe = Test-NativeFfmpeg 'ffprobe'; if (-not $ffprobe -and $ffmpeg) { $candidate = Join-Path (Split-Path -Parent $ffmpeg) 'ffprobe.exe'; if (Test-Path -LiteralPath $candidate) { $ffprobe = $candidate } } }
        if ($ffmpeg) { $h264 = Test-NativeCodec $ffmpeg 'libx264'; $opus = Test-NativeCodec $ffmpeg 'libopus' }
    }
    if (-not $python -or -not $pythonCommand -or $pythonCommand -ne $python.Executable) { throw 'Python 3.12+ is still unavailable as the python command with venv and ensurepip. Install a supported Python and make its executable available on PATH.' }
    if (-not $ffmpeg -or -not $ffprobe) { throw 'FFmpeg and ffprobe are still unavailable after installation. Check the WinGet installation and retry.' }
    if (-not $h264 -or -not $opus) { throw 'This FFmpeg build lacks the required libx264 and/or libopus encoder. Install a codec-enabled FFmpeg package from your system package manager.' }
    $env:VT_PLUGIN_PYTHON = $python.Executable
    $env:FFMPEG = $ffmpeg
    $env:FFPROBE = $ffprobe
    $env:Path = (Split-Path -Parent $ffmpeg) + ';' + (Split-Path -Parent $ffprobe) + ';' + $env:Path
    $server = Join-Path $PSScriptRoot 'server.py'
    $arguments = @($python.Prefix) + @($server, '--install')
    if ($ConfigPath) { $arguments += @('--config', $ConfigPath) }
    $bootstrapResult = Invoke-NativeBootstrap $python.Executable $arguments
    if ($bootstrapResult.ExitCode -ne 0) { throw "Plugin bootstrap failed with exit code $($bootstrapResult.ExitCode)." }
    foreach ($line in $bootstrapResult.Output) { [Console]::Out.WriteLine([string]$line) }
    $reused = @(@('python', 'ffmpeg') | Where-Object { $_ -notin $installed })
    Write-InstallerJson ([pscustomobject]@{ ok = $true; platform = 'windows'; python = $python.Version; python_path = $python.Executable; ffmpeg = $ffmpeg; ffprobe = $ffprobe; libx264 = $h264; libopus = $opus; reused = $reused; installed = $installed })
    return 0
}

if ($MyInvocation.InvocationName -ne '.') {
    try { $installerExitCode = Invoke-NativeInstaller -CheckOnly:$Check -ConfigPath $Config; exit $installerExitCode }
    catch { [Console]::Error.WriteLine($_.Exception.Message); exit 1 }
}
