#requires -Version 7.0
<#
.SYNOPSIS
Cloud-side (runner) smoke test for the packaged Arc A730M SYCL build.

.DESCRIPTION
Runs WITHOUT the oneAPI setvars environment (clean process), from the staged
package directory, to verify the portable ZIP is self-contained:
  - llama-cli --version
  - llama-cli --list-devices
  - test-backend-ops --help (binary starts)
  - CPU fallback greedy completion on a tiny model (stories260K, ~1.2 MB)

The GitHub runner has NO Intel Arc A730M GPU. A passing run here only proves
the binaries start and the CPU fallback works; it is NOT a GPU inference
verification.

Exits non-zero on failure. Writes smoke-test.json next to the package.
#>
param(
    [Parameter(Mandatory)] [string] $PackageDir,
    [string] $TinyModelUrl = 'https://huggingface.co/ggml-org-dev/stories260K/resolve/main/stories260K-be.gguf',
    [string] $TinyModel = '',
    [int] $TimeoutSec = 300
)

$ErrorActionPreference = 'Stop'
$result = [ordered]@{
    ok            = $false
    started_at    = (Get-Date).ToUniversalTime().ToString('o')
    steps         = @()
}

function Run-Step([string]$name, [string]$exe, [string[]]$exeArgs, [int]$timeout = 120) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $exe
    $psi.WorkingDirectory = $PackageDir
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    foreach ($a in $exeArgs) { $psi.ArgumentList.Add($a) }
    $p = [System.Diagnostics.Process]::Start($psi)
    $out = $p.StandardOutput.ReadToEndAsync()
    $err = $p.StandardError.ReadToEndAsync()
    $exited = $p.WaitForExit($timeout * 1000)
    if (-not $exited) { try { $p.Kill($true) } catch {} }
    $sw.Stop()
    $text = ($out.Result + "`n" + $err.Result)
    $code = if ($exited) { $p.ExitCode } else { -1 }
    $step = [ordered]@{ name = $name; exit_code = $code; seconds = [math]::Round($sw.Elapsed.TotalSeconds, 2); timeout = (-not $exited); output_tail = ($text -split "`n" | Select-Object -Last 25) -join "`n" }
    $script:result.steps += $step
    Write-Host "[$name] exit=$code t=$($step.seconds)s"
    if ($code -ne 0 -or -not $exited) { Write-Host $text }
    return @{ code = $code; text = $text; timed_out = (-not $exited) }
}

Push-Location $PackageDir
try {
    $common = [ordered]@{ PATH = (($env:PATH -split ';' | Where-Object { $_ -notmatch 'oneapi' }) -join ';') }
    foreach ($k in $common.Keys) { [Environment]::SetEnvironmentVariable($k, $common[$k], 'Process') }
    Remove-Item Env:ONEAPI_ROOT -ErrorAction SilentlyContinue

    $r = Run-Step 'llama-cli --version' (Join-Path $PackageDir 'llama-cli.exe') @('--version')
    if ($r.code -ne 0) { throw 'llama-cli --version failed' }

    $r = Run-Step 'llama-cli --list-devices' (Join-Path $PackageDir 'llama-cli.exe') @('--list-devices')
    # no GPU expected on runner: this just must not crash. Record device lines.
    $devLines = @($r.text -split "`n" | Where-Object { $_ -match '^\s*\S+\s*:' -or $_ -match 'device' } | Select-Object -Last 15)

    $r = Run-Step 'test-backend-ops --help' (Join-Path $PackageDir 'test-backend-ops.exe') @('--help')
    if ($r.code -ne 0 -and $r.code -ne 1) { throw 'test-backend-ops did not start' }

    if (-not $TinyModel) { $TinyModel = Join-Path $env:RUNNER_TEMP 'stories260K-be.gguf' }
    if (-not (Test-Path $TinyModel)) {
        curl.exe -L --retry 3 -o $TinyModel $TinyModelUrl
        if ($LASTEXITCODE -ne 0) { throw 'failed to download tiny smoke model' }
    }

    # CPU fallback smoke: no offload (the runner has no GPU). --device expects a backend device
    # name (SYCL0..), "CPU" is not a valid value; -ngl 0 keeps every layer on the CPU backend.
    $r = Run-Step 'cpu fallback completion (tiny model)' (Join-Path $PackageDir 'llama-cli.exe') @(
        '-m', $TinyModel, '-p', 'One day, Lily met a Shoggoth', '-n', '24', '-c', '256', '-ngl', '0', '--no-warmup', '-t', '4'
    ) 300
    $ok = $r.code -eq 0 -and -not $r.timed_out -and ($r.text -match 'One day')
    if (-not $ok) { throw "CPU fallback completion failed (exit $($r.code))" }

    $result.ok = $true
    $result.note = 'GitHub hosted runner: no Intel Arc A730M GPU. This is a build + CPU fallback smoke test only, not a GPU inference verification.'
}
catch {
    $result.error = "$_"
    Write-Host "SMOKE FAIL: $_"
}
finally {
    $result.finished_at = (Get-Date).ToUniversalTime().ToString('o')
    $result | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $PackageDir 'smoke-test.json') -Encoding utf8
    Pop-Location
}
if (-not $result.ok) { exit 1 }
Write-Host 'smoke test OK (CPU fallback only, no GPU on runner)'
