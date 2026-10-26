# Windows에서 처음부터 끝까지: 분석 환경을 이 폴더 안에 만들고 run_clear.py를 돌린다.
#   powershell -ExecutionPolicy Bypass -File .\run_clear.ps1            (뒤에 붙인 인자는 run_all.py에 넘김. 예: ... -File .\run_clear.ps1 --no-check)
# - micromamba(설치 없이 쓰는 파일 하나짜리 conda)를 받아 tools\micromamba\에 두고, environment_lock\win-64.txt대로 runtime_env\에 환경을 만든다.
#   관리자 권한이 필요 없고, 이 폴더 밖에는 아무것도 깔지 않는다. 환경은 처음 한 번만 만든다 (잠금 파일이 바뀌면 다시).
# - 처음에는 인터넷이 필요하다 (micromamba와 Anaconda 패키지를 받음). 64비트 Windows 10·11.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # Windows PowerShell 5.1은 진행 표시 때문에 내려받기가 매우 느려진다
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$Root = $PSScriptRoot
$MicromambaVersion = "2.9.0-0"
$MicromambaSha256 = "a6d804394b2418991c4e29562853eaace2f2ce9d9da661a98e74e02e8dbb44b0"
$BinDir = Join-Path $Root "tools\micromamba"
$Bin = Join-Path $BinDir "micromamba.exe"
$env:MAMBA_ROOT_PREFIX = Join-Path $Root "tools\mamba_root"
$EnvDir = Join-Path $Root "runtime_env"
$Lock = Join-Path $Root "environment_lock\win-64.txt"
$Stamp = Join-Path $EnvDir "lock.sha256"
if (-not [Environment]::Is64BitOperatingSystem) { Write-Host "64비트 Windows가 필요합니다."; exit 1 }
if (-not (Test-Path $Bin)) {
    Write-Host "micromamba $MicromambaVersion 받는 중"
    New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
    $Download = "$Bin.download"
    Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/mamba-org/micromamba-releases/releases/download/$MicromambaVersion/micromamba-win-64.exe" -OutFile $Download
    if ((Get-FileHash -Algorithm SHA256 $Download).Hash.ToLower() -ne $MicromambaSha256) {
        Write-Host "받은 micromamba의 확인값이 다릅니다. 지우고 다시 실행하세요: $Download"
        exit 1
    }
    Move-Item -Force $Download $Bin
}
$LockHash = (Get-FileHash -Algorithm SHA256 $Lock).Hash.ToLower()
if (-not (Test-Path $Stamp) -or ((Get-Content $Stamp -Raw).Trim() -ne $LockHash)) {
    Write-Host "분석 환경 만드는 중 (처음 한 번, 패키지를 받느라 시간이 걸립니다): $EnvDir"
    if (Test-Path $EnvDir) { Remove-Item -Recurse -Force $EnvDir }
    & $Bin create -y -p $EnvDir -f $Lock
    if ($LASTEXITCODE -ne 0) { Write-Host "분석 환경을 만들지 못했습니다 (인터넷 연결을 확인하세요)."; exit 1 }
    Set-Content -Path $Stamp -Value $LockHash -Encoding ascii
}
& $Bin run -p $EnvDir python -X utf8 (Join-Path $Root "run_clear.py") @args
exit $LASTEXITCODE
