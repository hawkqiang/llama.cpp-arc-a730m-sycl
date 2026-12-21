#requires -Version 7.0
<#
.SYNOPSIS
Package a llama.cpp SYCL Windows build into a portable ZIP for Arc A730M.

.DESCRIPTION
Run on the GitHub Actions build machine after `cmake --build build`.
Steps:
  1. copy the llama.cpp binaries and backend DLLs from build\bin
  2. resolve the runtime DLL closure of the PE files (dumpbin /dependents)
     starting from the required executables; copy only the oneAPI runtime
     DLLs that are actually imported (never drivers, never the whole oneAPI)
  3. verify every import is satisfied (shipped / System32 / driver-provided)
  4. write build-info.json, SHA256SUMS.txt, README_zh.md
  5. write the portable ZIP: llama-a730m-sycl-<profile>-win-x64.zip

.PARAMETER BuildDir     The CMake build directory (contains bin\)
.PARAMETER OutDir       Output directory for the ZIP and metadata
.PARAMETER Profile      baseline | stable | experimental
.PARAMETER OneApiRoot   Intel oneAPI install root (default env ONEAPI_ROOT)
.PARAMETER Dumpbin      Path to dumpbin.exe (auto-detected)
#>
param(
    [Parameter(Mandatory)] [string] $BuildDir,
    [Parameter(Mandatory)] [string] $OutDir,
    [Parameter(Mandatory)] [string] $Profile,
    [string] $OneApiRoot = $env:ONEAPI_ROOT,
    [string] $Dumpbin = ""
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

# ---------------------------------------------------------------- dumpbin
if (-not $Dumpbin) {
    $cmd = Get-Command dumpbin.exe -ErrorAction SilentlyContinue
    if ($cmd) { $Dumpbin = $cmd.Source }
}
if (-not $Dumpbin) {
    $Dumpbin = Get-Item "C:\Program Files\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe" -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $Dumpbin) {
    # dumpbin is not on PATH in a plain pwsh step: find it through vswhere
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vs = & $vswhere -latest -products * -property installationPath
        if ($vs) {
            $Dumpbin = Get-ChildItem "$vs\VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe" -ErrorAction SilentlyContinue |
                Select-Object -First 1 -ExpandProperty FullName
        }
    }
}
if (-not $Dumpbin -or -not (Test-Path $Dumpbin)) { throw "dumpbin.exe not found; cannot do PE dependency analysis" }
Write-Host "dumpbin: $Dumpbin"

function Get-PeDependents([string]$Path) {
    # dumpbin prints a summary block and then the import list; take lines that look like file names
    $out = & $Dumpbin /nologo /dependents $Path 2>$null
    $deps = @()
    foreach ($line in $out) {
        if ($line -match '^\s+([A-Za-z0-9_.\-]+\.(?:dll|exe|sys))\s*$') { $deps += $Matches[1].ToLowerInvariant() }
    }
    return $deps | Sort-Object -Unique
}

# ----------------------------------------------- what the package must have
$binDir = Join-Path $BuildDir 'bin'
if (-not (Test-Path $binDir)) { throw "build bin directory missing: $binDir" }

# required executables of this project's product contract
$requiredExe = @('llama-server.exe','llama-cli.exe','llama-bench.exe','llama-quantize.exe','llama-perplexity.exe')
$optionalExe = @('llama-completion.exe','llama-tokenize.exe','llama-gguf-split.exe','llama-imatrix.exe','llama-fit-params.exe','llama-tts.exe','llama-template-analysis.exe')
$requiredTestExe = @('test-backend-ops.exe')

# collect: all llama*/ggml*/mtmd dll/exe + test binaries (whole bin is small except the runtimes)
$stage = Join-Path $OutDir 'stage'
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force -Path $stage | Out-Null

$copied = @()
Get-ChildItem $binDir -File | Where-Object { $_.Extension -in '.exe','.dll' } | ForEach-Object {
    Copy-Item $_.FullName (Join-Path $stage $_.Name) -Force
    $copied += $_.Name
}

foreach ($e in $requiredExe) {
    if (-not (Test-Path (Join-Path $stage $e))) { throw "required binary missing from build: $e" }
}

# ---------------------------------------------------------- runtime closure
# Start from everything we copied that is NOT an Intel runtime DLL, then add
# whatever the PE imports point at from the oneAPI install tree (runtime
# directories only). We never copy the whole oneAPI directory.
$sys32 = join-path $env:SystemRoot 'System32'
$driverProvided = @('ze_loader.dll')   # Level Zero loader ships with the Intel GPU driver

$oneapiCorpus = @()
foreach ($sub in 'compiler\latest\bin','mkl\latest\bin','tbb\latest\bin','dnnl\latest\bin','tcm\latest\bin','umf\latest\bin','compiler\latest\bin\x64','redist') {
    $p = Join-Path $OneApiRoot $sub
    if (Test-Path $p) { $oneapiCorpus += $p }
}
$corpusIndex = @{}
foreach ($p in $oneapiCorpus) {
    Get-ChildItem $p -File -ErrorAction SilentlyContinue | ForEach-Object { if (-not $corpusIndex.ContainsKey($_.Name.ToLowerInvariant())) { $corpusIndex[$_.Name.ToLowerInvariant()] = $_.FullName } }
}
$corpusIndex['ze_loader.dll'] = $null  # driver-provided marker

# Names of the DLLs already in stage are the "shipped" set (llama/ggml own dlls)
$added = @()
$unresolved = @()
$queue = [System.Collections.Generic.Queue[string]]::new()
foreach ($f in (Get-ChildItem $stage -Filter *.exe)) { $queue.Enqueue($f.FullName) }
foreach ($f in (Get-ChildItem $stage -Filter *.dll)) { $queue.Enqueue($f.FullName) }
$seen = @{}
while ($queue.Count -gt 0) {
    $f = $queue.Dequeue()
    $key = $f.ToLowerInvariant()
    if ($seen.ContainsKey($key)) { continue }
    $seen[$key] = $true
    foreach ($dep in (Get-PeDependents $f)) {
        if ($dep -like 'api-ms-*' -or $dep -like 'ext-ms-*') { continue }
        $inStage = Join-Path $stage $dep
        if (Test-Path $inStage) { continue }                       # already shipped
        if (Test-Path (Join-Path $sys32 $dep)) { continue }        # OS provided
        if ($driverProvided -contains $dep) { continue }          # Intel GPU driver provides
        if ($corpusIndex.ContainsKey($dep) -and $corpusIndex[$dep]) {
            Copy-Item $corpusIndex[$dep] (Join-Path $stage $dep) -Force
            $added += $dep
            $queue.Enqueue((Join-Path $stage $dep))
            continue
        }
        Write-Warning "unresolved import: $dep (from $(Split-Path $f -Leaf))"
        $unresolved += $dep
    }
}

$unresolved = @($unresolved | Sort-Object -Unique)

# ------------------------------------- dynamically loaded oneAPI runtime DLLs
# These are NOT PE imports (LoadLibrary / the UR loader resolves them at runtime)
# but a SYCL run needs them. List = upstream windows SYCL release packaging list.
# Without them ur_win_proxy_loader.dll cannot find ur_loader_shared / adapter.
$dynamicRuntime = @(
    'ur_loader_shared.dll', 'ur_adapter_level_zero.dll', 'ur_adapter_level_zero_v2.dll',
    'ze_loader.dll',
    'tcm.dll', 'libhwloc-15.dll', 'umf.dll',
    'mkl_def.3.dll', 'mkl_avx2.3.dll', 'libiomp5md.dll',
    'sycl-ls.exe'
)
foreach ($n in $dynamicRuntime) {
    $dest = Join-Path $stage $n
    if (Test-Path $dest) { continue }
    $src = $corpusIndex[$n.ToLowerInvariant()]
    if ($src) {
        Copy-Item $src $dest -Force
        $added += $n
    } elseif (-not ($driverProvided -contains $n.ToLowerInvariant())) {
        Write-Warning "dynamic runtime dll not found in oneAPI install: $n"
    }
}
if (-not (Test-Path (Join-Path $stage 'ze_loader.dll'))) {
    # optional: upstream also copies ze_loader.dll if found in oneAPI/LevelZero SDK tree
    $zl = Get-ChildItem $OneApiRoot, $env:LEVEL_ZERO_V1_SDK_PATH -Recurse -Filter ze_loader.dll -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($zl) { Copy-Item $zl.FullName (Join-Path $stage 'ze_loader.dll') -Force }
    else { Write-Warning 'ze_loader.dll not copied (driver-provided on target); upstream also ships it when available' }
}

# ------------------------------------------------ verification (must pass)
$shipped = @(Get-ChildItem $stage -Filter *.dll | ForEach-Object { $_.Name.ToLowerInvariant() })
$missing = @()
foreach ($f in (Get-ChildItem $stage -Include *.exe,*.dll -File -Recurse)) {
    foreach ($dep in (Get-PeDependents $f.FullName)) {
        if ($dep -like 'api-ms-*' -or $dep -like 'ext-ms-*') { continue }
        if ($shipped -contains $dep) { continue }
        if (Test-Path (Join-Path $sys32 $dep)) { continue }
        if ($driverProvided -contains $dep) { continue }
        $missing += "$($f.Name) -> $dep"
    }
}
if ($missing.Count -gt 0) {
    Write-Host "MISSING DEPENDENCIES:"
    $missing | Sort-Object -Unique | ForEach-Object { Write-Host "  $_" }
    throw "PE dependency check failed: $($missing.Count) unresolved imports"
}
Write-Host "PE dependency check passed ($($shipped.Count) DLLs shipped, $($added.Count) runtime DLLs added)"

# ----------------------------------------------------------------- metadata
$sha = $env:BUILD_SHA
$short = if ($env:BUILD_SHORT) { $env:BUILD_SHORT } else { ($sha ?? 'unknown').Substring(0, [Math]::Min(12, ($sha ?? 'unknown').Length)) }
# the true upstream commit is pinned in a730m/UPSTREAM_BASE; BUILD_SHA is this repo's HEAD
# (upstream commit + build tooling + ported patch commits)
$upstreamBaseFile = Join-Path (Split-Path $PSScriptRoot -Parent) 'UPSTREAM_BASE'
$upstreamBase = if (Test-Path $upstreamBaseFile) { (Get-Content $upstreamBaseFile -Raw).Trim() } else { $sha }
$upstreamBaseShort = $upstreamBase.Substring(0, [Math]::Min(12, $upstreamBase.Length))
$repo = $env:GITHUB_REPOSITORY
$runId = $env:GITHUB_RUN_ID
$runNumber = $env:GITHUB_RUN_NUMBER
$refName = $env:GITHUB_REF_NAME
$server = $env:GITHUB_SERVER_URL
$runUrl = if ($server -and $repo -and $runId) { "$server/$repo/actions/runs/$runId" } else { $null }

$files = Get-ChildItem $stage -File | Sort-Object Name
$buildInfo = [ordered]@{
    schema           = 'a730m-sycl-build-info/1'
    profile          = $Profile
    artifact         = "llama-a730m-sycl-$Profile-win-x64.zip"
    built_at_utc     = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    upstream_repo    = 'https://github.com/ggml-org/llama.cpp'
    upstream_commit  = $upstreamBase
    upstream_short   = $upstreamBaseShort
    build_commit     = $sha
    build_short      = $short
    branch           = $refName
    workflow_run     = $runUrl
    workflow_run_id  = $runId
    workflow_run_number = $runNumber
    runner_image     = $env:ImageOS ?? 'windows-2022'
    oneapi_version   = $env:ONEAPI_INSTALLER_VERSION
    onednn_version   = $env:ONEDNN_VERSION
    levelzero_sdk    = $env:LEVEL_ZERO_SDK_VERSION
    build_recipe     = $env:BUILD_RECIPE_VERSION
    cmake = [ordered]@{
        generator           = 'Ninja'
        build_type          = 'Release'
        c_compiler          = 'cl'
        cxx_compiler        = 'icx'
        GGML_SYCL           = 'ON'
        GGML_SYCL_TARGET    = 'INTEL'
        GGML_SYCL_F16       = $env:BUILD_F16
        GGML_SYCL_DNN       = 'ON'
        GGML_SYCL_SUPPORT_LEVEL_ZERO_API = 'ON'
        GGML_SYCL_DEVICE_ARCH = $(if ($env:AOT_ARCH) { $env:AOT_ARCH } else { '' })
        BUILD_SHARED_LIBS   = 'ON'
        GGML_BACKEND_DL     = 'ON'
        GGML_CPU            = 'ON'
        GGML_CPU_ALL_VARIANTS = 'OFF'
        GGML_NATIVE         = 'OFF'
    }
    files = @($files | ForEach-Object { [ordered]@{ name = $_.Name; bytes = $_.Length; sha256 = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant() } })
    runtime_dlls_added_via_dependency_analysis = @($added | Sort-Object -Unique)
    notes = @(
        'Built on a GitHub hosted runner: no Intel Arc A730M GPU present.',
        'Build success does not prove GPU inference works; that needs local A730M run.'
    )
}
$buildInfo | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $stage 'build-info.json') -Encoding utf8

# SHA256SUMS.txt over the content (build-info excluded from itself; include the rest)
$sumLines = Get-ChildItem $stage -File | Where-Object Name -ne 'SHA256SUMS.txt' | Sort-Object Name | ForEach-Object {
    "{0}  {1}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant(), $_.Name
}
$sumLines | Set-Content (Join-Path $stage 'SHA256SUMS.txt') -Encoding ascii

# README_zh.md (Chinese, short)
$readme = @"
# llama-a730m-sycl $Profile (Windows x64 便携版)

本压缩包为 Intel Arc A730M 12GB (DG2 / Xe-HPG) 专项构建的 llama.cpp SYCL 版本。

- 配置档: $Profile
- 上游: https://github.com/ggml-org/llama.cpp
- 上游 commit: $sha
- 构建运行: $runUrl
- 构建机: GitHub Actions Windows runner (没有 A730M 实体显卡，云端只验证了构建与 CPU fallback 冒烟)

## 快速开始

```powershell
# 解压后在本目录运行。先确认设备(按名称选 A730M，不要假定设备编号为 0)
.\llama-cli.exe --list-devices

# 启动 llama-server (把模型路径改成自己的 GGUF)
.\llama-server.exe -m C:\llama\models\MiniCPM5-15B-A2.5B-Q4_K_M.gguf -ngl 99 -c 8192 -fa on -ctk q8_0 -ctv q4_0 --port 11034
```

## 内容

- llama-server.exe / llama-cli.exe / llama-bench.exe / llama-quantize.exe / llama-perplexity.exe
- test-backend-ops.exe (backend 算子正确性测试)
- llama.dll / ggml*.dll / ggml-sycl.dll / ggml-cpu-*.dll (CPU fallback, 多 ISA 变体)
- Intel oneAPI 运行库 DLL (仅按 PE 依赖分析实际导入的那些，不含显卡驱动)
- build-info.json / SHA256SUMS.txt

## 校验

```powershell
Get-FileHash .\llama-a730m-sycl-$Profile-win-x64.zip -Algorithm SHA256
Get-Content .\SHA256SUMS.txt
```

## 注意

- 无需安装 Intel oneAPI 或 Visual Studio，解压即可运行 (需要本机 Intel 显卡驱动)。
- 如果遇到驱动挂起 (LiveKernelEvent 141)，请立即停止压力测试并保留 Windows 事件日志。
- 不要将本压缩包内的文件重新上传到公共仓库或作为 Release 公开。
"@
$readme | Set-Content (Join-Path $stage 'README_zh.md') -Encoding utf8

# --------------------------------------------------------------------- zip
$zipName = "llama-a730m-sycl-$Profile-win-x64.zip"
$zipPath = Join-Path $OutDir $zipName
if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory($stage, $zipPath, [System.IO.Compression.CompressionLevel]::Optimal, $false)
$zipSha = (Get-FileHash $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
"$zipSha  $zipName" | Set-Content (Join-Path $OutDir 'SHA256SUMS.txt') -Encoding ascii
Copy-Item (Join-Path $stage 'build-info.json') (Join-Path $OutDir 'build-info.json') -Force
Copy-Item (Join-Path $stage 'README_zh.md') (Join-Path $OutDir 'README_zh.md') -Force

Write-Host "packaged: $zipPath ($([math]::Round((Get-Item $zipPath).Length/1MB,1)) MB) sha256=$zipSha"
Write-Host "files in stage: $($files.Count)"
