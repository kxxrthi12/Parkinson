param(
    [int]$Port = 8501,
    [string]$HostAddress = "127.0.0.1"
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $scriptDir
Set-Location $root

function New-PythonCandidate {
    param(
        [string]$Command,
        [string[]]$Args,
        [string]$Label
    )
    [pscustomobject]@{
        Command = $Command
        Args = @($Args)
        Label = $Label
    }
}

function Invoke-PythonCandidate {
    param(
        [object]$Candidate,
        [string[]]$ExtraArgs
    )
    $arguments = @()
    if ($Candidate.Args) {
        $arguments += $Candidate.Args
    }
    $arguments += $ExtraArgs
    & $Candidate.Command @arguments
}

function Get-PythonVersion {
    param([object]$Candidate)
    try {
        $output = Invoke-PythonCandidate $Candidate @("-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')") 2>$null
        if ($LASTEXITCODE -ne 0) {
            return $null
        }
        return ($output | Select-Object -First 1)
    } catch {
        return $null
    }
}

function Test-PythonImports {
    param(
        [object]$Candidate,
        [string]$ExtraPythonPath
    )
    $oldPythonPath = $env:PYTHONPATH
    try {
        $paths = @($root)
        if ($ExtraPythonPath) {
            $paths = @($ExtraPythonPath, $root)
        }
        if ($oldPythonPath) {
            $paths += $oldPythonPath
        }
        $env:PYTHONPATH = ($paths -join [IO.Path]::PathSeparator)
        $output = Invoke-PythonCandidate $Candidate @("-c", "import yaml, PIL, numpy, torch; print('ok')") 2>$null
        return ($LASTEXITCODE -eq 0 -and (($output | Select-Object -First 1) -eq "ok"))
    } catch {
        return $false
    } finally {
        if ($null -eq $oldPythonPath) {
            Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
        } else {
            $env:PYTHONPATH = $oldPythonPath
        }
    }
}

function Get-PythonCandidates {
    $candidates = @()

    $venvPython = Join-Path $root ".venv\Scripts\python.exe"
    if (Test-Path $venvPython) {
        $candidates += New-PythonCandidate $venvPython @() "project .venv"
    }

    $venv312Python = Join-Path $root ".venv312\Scripts\python.exe"
    if (Test-Path $venv312Python) {
        $candidates += New-PythonCandidate $venv312Python @() "project .venv312"
    }

    if ($env:LOCALAPPDATA) {
        $local312 = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
        if (Test-Path $local312) {
            $candidates += New-PythonCandidate $local312 @() "Python 3.12"
        }
    }

    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        $candidates += New-PythonCandidate $pyLauncher.Source @("-3.12") "Python launcher 3.12"
    }

    $python = Get-Command python -ErrorAction SilentlyContinue
    if ($python) {
        $candidates += New-PythonCandidate $python.Source @() "python"
    }

    $python3 = Get-Command python3 -ErrorAction SilentlyContinue
    if ($python3) {
        $candidates += New-PythonCandidate $python3.Source @() "python3"
    }

    return $candidates
}

function Test-PortAvailable {
    param([int]$CandidatePort)
    $listener = $null
    try {
        $address = [System.Net.IPAddress]::Parse($HostAddress)
        $listener = [System.Net.Sockets.TcpListener]::new($address, $CandidatePort)
        $listener.Start()
        return $true
    } catch {
        return $false
    } finally {
        if ($listener) {
            $listener.Stop()
        }
    }
}

function Get-AppUrl {
    param(
        [int]$CandidatePort,
        [string]$Path = ""
    )
    return "http://${HostAddress}:$CandidatePort$Path"
}

function Test-WebApp {
    param([int]$CandidatePort)
    try {
        $response = Invoke-RestMethod -Uri (Get-AppUrl $CandidatePort "/health") -TimeoutSec 2
        return ($response.status -eq "ok")
    } catch {
        return $false
    }
}

function Select-PythonRuntime {
    $runtimePath = Join-Path $root "work\py312-runtime"
    $wheelhouse = Join-Path $root "work\wheelhouse"
    $requirements = Join-Path $root "requirements-runtime.txt"
    $runtimeHasTorch = Test-Path (Join-Path $runtimePath "torch")
    $candidates = @(Get-PythonCandidates)

    foreach ($candidate in $candidates) {
        if (Test-PythonImports $candidate $null) {
            return [pscustomobject]@{ Candidate = $candidate; RuntimePath = $null }
        }
    }

    if ($runtimeHasTorch) {
        foreach ($candidate in $candidates) {
            if ((Get-PythonVersion $candidate) -eq "3.12" -and (Test-PythonImports $candidate $runtimePath)) {
                return [pscustomobject]@{ Candidate = $candidate; RuntimePath = $runtimePath }
            }
        }
    }

    if ((Test-Path $wheelhouse) -and (Test-Path $requirements)) {
        foreach ($candidate in $candidates) {
            if ((Get-PythonVersion $candidate) -ne "3.12") {
                continue
            }
            Write-Host "Preparing bundled runtime from local wheels..."
            New-Item -ItemType Directory -Path $runtimePath -Force | Out-Null
            Invoke-PythonCandidate $candidate @("-m", "pip", "install", "--no-index", "--find-links", $wheelhouse, "--target", $runtimePath, "-r", $requirements)
            if ($LASTEXITCODE -eq 0 -and (Test-PythonImports $candidate $runtimePath)) {
                return [pscustomobject]@{ Candidate = $candidate; RuntimePath = $runtimePath }
            }
        }
    }

    $basePython = $candidates | Select-Object -First 1
    if (-not $basePython) {
        throw "Python was not found. Install Python 3.10 to 3.12, then run this file again."
    }

    $venvPython = Join-Path $root ".venv\Scripts\python.exe"
    if (-not (Test-Path $venvPython)) {
        Write-Host "Creating local virtual environment..."
        Invoke-PythonCandidate $basePython @("-m", "venv", ".venv")
        if ($LASTEXITCODE -ne 0) {
            throw "Could not create .venv. Install Python 3.10 to 3.12 and try again."
        }
    }

    $venvCandidate = New-PythonCandidate $venvPython @() "project .venv"
    if (-not (Test-PythonImports $venvCandidate $null)) {
        if (-not (Test-Path $requirements)) {
            throw "Missing requirements-runtime.txt, so dependencies could not be installed."
        }
        Write-Host "Installing required Python packages..."
        Invoke-PythonCandidate $venvCandidate @("-m", "pip", "install", "-r", $requirements)
    }

    if (Test-PythonImports $venvCandidate $null) {
        return [pscustomobject]@{ Candidate = $venvCandidate; RuntimePath = $null }
    }

    throw "Required packages are unavailable. Connect to the internet and run again, or install Python 3.12 and share the work\py312-runtime folder with this project."
}

$modelPath = Join-Path $root "models\best_model.pt"
if (-not (Test-Path $modelPath)) {
    Write-Host "Warning: models\best_model.pt was not found. Predictions need the trained model files in the models folder."
}

if (Test-WebApp $Port) {
    $url = Get-AppUrl $Port
    Write-Host "Web app is already running at $url"
    Start-Process $url
    exit 0
}

$selectedPort = $null
for ($candidatePort = $Port; $candidatePort -lt ($Port + 10); $candidatePort++) {
    if (Test-PortAvailable $candidatePort) {
        $selectedPort = $candidatePort
        break
    }
}

if (-not $selectedPort) {
    throw "No free web port was found from $Port to $($Port + 9). Close another local server and run again."
}

$runtime = Select-PythonRuntime
$python = $runtime.Candidate

$oldPythonPath = $env:PYTHONPATH
$paths = @($root)
if ($runtime.RuntimePath) {
    $paths = @($runtime.RuntimePath, $root)
    $env:PARKINSONS_PYTHONPATH = $runtime.RuntimePath
} else {
    Remove-Item Env:PARKINSONS_PYTHONPATH -ErrorAction SilentlyContinue
}
if ($oldPythonPath) {
    $paths += $oldPythonPath
}
$env:PYTHONPATH = ($paths -join [IO.Path]::PathSeparator)
Remove-Item Env:PARKINSONS_PYTHON -ErrorAction SilentlyContinue

$logDir = Join-Path $root "logs"
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$outLog = Join-Path $logDir "web-ui-$stamp.out.log"
$errLog = Join-Path $logDir "web-ui-$stamp.err.log"

$startArgs = @()
if ($python.Args) {
    $startArgs += $python.Args
}
$startArgs += @("-m", "app.simple_web", "--host", $HostAddress, "--port", [string]$selectedPort)

Write-Host "Starting Parkinson's MRI web app..."
Write-Host "Using $($python.Label): $($python.Command)"
$process = Start-Process -FilePath $python.Command -ArgumentList $startArgs -WorkingDirectory $root -RedirectStandardOutput $outLog -RedirectStandardError $errLog -WindowStyle Hidden -PassThru

$deadline = (Get-Date).AddSeconds(45)
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 700
    if (Test-WebApp $selectedPort) {
        $url = Get-AppUrl $selectedPort
        Write-Host "Project is running at $url"
        Write-Host "Logs: $outLog"
        Start-Process $url
        exit 0
    }
    if ($process.HasExited) {
        break
    }
}

Write-Host "The web app did not start correctly."
if (Test-Path $errLog) {
    Write-Host ""
    Write-Host "Error log:"
    Get-Content -Path $errLog -Tail 60
}
exit 1
