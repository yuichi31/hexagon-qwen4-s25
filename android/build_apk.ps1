param(
    [string]$SdkRoot = "$env:LOCALAPPDATA\Android\Sdk",
    [ValidateSet('release', 'debug')]
    [string]$Variant = 'release'
)
# Builds the Jetpack Compose Hexa app with Gradle and writes android\build\Hexa.apk,
# the same path the old aapt2/d8 script produced, so the usual install command still works:
#   adb -s R5CY204B9GB install -r android\build\Hexa.apk
#
# Embeds ..\build\libhexa_engine.so (JNI server) and ..\build\libqwen4_skel.so (Hexagon v79 skeleton)
# from scripts\build_all.ps1. Signs with android\debug.keystore (alias hexa), so `install -r`
# upgrades the installed app in place and keeps chats and KV checkpoints.
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Proj = Split-Path -Parent $Root
$Out  = Join-Path $Root 'build'

# --- Android SDK -------------------------------------------------------------------------
if (-not (Test-Path $SdkRoot)) { throw "Android SDK not found at $SdkRoot (pass -SdkRoot)" }
$env:ANDROID_HOME = $SdkRoot
$LocalProps = Join-Path $Root 'local.properties'
if (-not (Test-Path $LocalProps)) {
    Set-Content -Path $LocalProps -Value ("sdk.dir=" + ($SdkRoot -replace '\\', '\\')) -Encoding ASCII
}

# --- JDK 17+ (Android Studio's bundled JBR works) -------------------------------------------
if (-not $env:JAVA_HOME) {
    $jbr = @(
        "$env:ProgramFiles\Android\Android Studio\jbr",
        "$env:LOCALAPPDATA\Programs\Android Studio\jbr"
    ) | Where-Object { Test-Path (Join-Path $_ 'bin\java.exe') } | Select-Object -First 1
    if ($jbr) { $env:JAVA_HOME = $jbr }
}

# --- Native engine payload -------------------------------------------------------------------
$LibSo  = Join-Path $Proj 'build\libhexa_engine.so'
$SkelSo = Join-Path $Proj 'build\libqwen4_skel.so'
if (-not (Test-Path $LibSo))  { Write-Warning "Missing $LibSo : the APK will only work with a CLI HEXA-SRV daemon." }
if (-not (Test-Path $SkelSo)) { Write-Warning "Missing $SkelSo : the embedded engine will fall back to /data/local/tmp." }

# --- Signing key (same one the legacy build created) -------------------------------------------
$Ks = Join-Path $Root 'debug.keystore'
if (-not (Test-Path $Ks)) {
    & keytool -genkeypair -v -keystore $Ks -storepass android -alias hexa `
        -keypass android -keyalg RSA -keysize 2048 -validity 10000 `
        -dname 'CN=Hexa, O=HexagonQwen4, C=US' | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "keytool failed ($LASTEXITCODE)" }
}

# --- Build ----------------------------------------------------------------------------------
Push-Location $Root
try {
    $task = if ($Variant -eq 'release') { 'assembleRelease' } else { 'assembleDebug' }
    & .\gradlew.bat $task
    if ($LASTEXITCODE -ne 0) { throw "Gradle $task failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}

$Apk = Join-Path $Root "app\build\outputs\apk\$Variant\app-$Variant.apk"
if (-not (Test-Path $Apk)) { throw "Gradle finished but $Apk is missing" }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
Copy-Item $Apk (Join-Path $Out 'Hexa.apk') -Force

Get-Item (Join-Path $Out 'Hexa.apk') |
    Select-Object Name, @{n = 'SizeKB'; e = { [math]::Round($_.Length / 1KB, 1) } } | Format-Table -AutoSize
Write-Output "Install: adb -s R5CY204B9GB install -r `"$(Join-Path $Out 'Hexa.apk')`""
