param(
    [string]$SdkRoot = "$env:LOCALAPPDATA\Android\Sdk"
)
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Proj = Split-Path -Parent $Root
$Out  = Join-Path $Root 'build'

$BtDir = Get-ChildItem -Path (Join-Path $SdkRoot 'build-tools') -Directory | Sort-Object Name -Descending | Select-Object -First 1
if (-not $BtDir) { throw "No build-tools found under $SdkRoot\build-tools" }
$Bt = $BtDir.FullName

$PlatDir = Get-ChildItem -Path (Join-Path $SdkRoot 'platforms') -Directory -Filter 'android-*' | Sort-Object Name -Descending | Select-Object -First 1
if (-not $PlatDir) { throw "No Android platform found under $SdkRoot\platforms" }
$AndroidJar = Join-Path $PlatDir.FullName 'android.jar'

$LibSo  = Join-Path $Proj 'build\libhexa_engine.so'
$SkelSo = Join-Path $Proj 'build\libqwen4_skel.so'
if (-not (Test-Path $LibSo))  { throw "Missing $LibSo" }
if (-not (Test-Path $SkelSo)) { throw "Missing $SkelSo" }

if (Test-Path $Out) { Remove-Item $Out -Recurse -Force }
$Dirs = @(
    "$Out\res_flat",
    "$Out\gen",
    "$Out\classes",
    "$Out\dex",
    "$Out\pkg\lib\arm64-v8a",
    "$Out\pkg\assets"
)
foreach ($d in $Dirs) { New-Item -ItemType Directory -Force -Path $d | Out-Null }

# 0. Stage JNI native engine + Hexagon v79 DSP skeleton
Copy-Item $LibSo  "$Out\pkg\lib\arm64-v8a\libhexa_engine.so" -Force
Copy-Item $SkelSo "$Out\pkg\assets\libqwen4_skel.so" -Force

# 1. Compile resources with aapt2
& "$Bt\aapt2.exe" compile --dir (Join-Path $Root 'res') -o "$Out\res_flat\res.zip"
if ($LASTEXITCODE -ne 0) { throw "aapt2 compile failed ($LASTEXITCODE)" }

# 2. Link resources + manifest -> R.java + base APK
& "$Bt\aapt2.exe" link `
    -I $AndroidJar `
    --manifest (Join-Path $Root 'AndroidManifest.xml') `
    --java "$Out\gen" `
    -o "$Out\base.apk" `
    "$Out\res_flat\res.zip"
if ($LASTEXITCODE -ne 0) { throw "aapt2 link failed ($LASTEXITCODE)" }

# 3. Compile Java sources (target Java 17 bytecode supported by d8)
$JavaFiles = @(
    "$Out\gen\org\hexagonqwen4\hexa\R.java"
) + (Get-ChildItem -Path (Join-Path $Root 'src') -Recurse -Filter '*.java' | Sort-Object FullName | ForEach-Object { $_.FullName })

$JavaArgFile = "$Out\java_sources.txt"
[IO.File]::WriteAllLines($JavaArgFile, ($JavaFiles | ForEach-Object { '"' + ($_ -replace '\\','/') + '"' }))
& javac --release 17 -classpath $AndroidJar -d "$Out\classes" "@$JavaArgFile"
if ($LASTEXITCODE -ne 0) { throw "javac failed ($LASTEXITCODE)" }

# 4. Dex classes with d8
$ClassFiles = Get-ChildItem -Path "$Out\classes" -Recurse -Filter '*.class' | Sort-Object FullName | ForEach-Object { $_.FullName }
$DexArgFile = "$Out\class_files.txt"
[IO.File]::WriteAllLines($DexArgFile, ($ClassFiles | ForEach-Object { $_ -replace '\\','/' }))
& "$Bt\d8.bat" --min-api 31 --lib $AndroidJar --output "$Out\dex" "@$DexArgFile"
if ($LASTEXITCODE -ne 0) { throw "d8 failed ($LASTEXITCODE)" }

# 5. Package classes.dex + uncompressed .so files into APK
Copy-Item "$Out\base.apk" "$Out\unaligned.apk" -Force
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::Open("$Out\unaligned.apk", [System.IO.Compression.ZipArchiveMode]::Update)
try {
    [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, "$Out\dex\classes.dex", 'classes.dex', [System.IO.Compression.CompressionLevel]::Optimal) | Out-Null
    [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, "$Out\pkg\lib\arm64-v8a\libhexa_engine.so", 'lib/arm64-v8a/libhexa_engine.so', [System.IO.Compression.CompressionLevel]::NoCompression) | Out-Null
    [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, "$Out\pkg\assets\libqwen4_skel.so", 'assets/libqwen4_skel.so', [System.IO.Compression.CompressionLevel]::NoCompression) | Out-Null
} finally {
    $zip.Dispose()
}

# 6. Page-align APK (-p for 4KB/16KB native .so alignment on Android 15/16)
& "$Bt\zipalign.exe" -p -f 4 "$Out\unaligned.apk" "$Out\aligned.apk"
if ($LASTEXITCODE -ne 0) { throw "zipalign failed ($LASTEXITCODE)" }

# 7. Create persistent debug keystore if needed, then sign & verify
$Ks = Join-Path $Root 'debug.keystore'
if (-not (Test-Path $Ks)) {
    & keytool -genkeypair -v -keystore $Ks -storepass android -alias hexa `
        -keypass android -keyalg RSA -keysize 2048 -validity 10000 `
        -dname 'CN=Hexa, O=HexagonQwen4, C=US' | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "keytool failed ($LASTEXITCODE)" }
}

& "$Bt\apksigner.bat" sign `
    --ks $Ks --ks-pass pass:android --key-pass pass:android --ks-key-alias hexa `
    --out "$Out\Hexa.apk" `
    "$Out\aligned.apk"
if ($LASTEXITCODE -ne 0) { throw "apksigner sign failed ($LASTEXITCODE)" }

& "$Bt\apksigner.bat" verify --verbose "$Out\Hexa.apk"
if ($LASTEXITCODE -ne 0) { throw "apksigner verify failed ($LASTEXITCODE)" }

Get-Item "$Out\Hexa.apk", "$Out\pkg\lib\arm64-v8a\libhexa_engine.so", "$Out\pkg\assets\libqwen4_skel.so" |
    Select-Object Name,@{n='SizeKB';e={[math]::Round($_.Length/1KB,1)}} | Format-Table -AutoSize
