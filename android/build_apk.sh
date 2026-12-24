#!/usr/bin/env bash
# Builds the Jetpack Compose Hexa app and writes android/build/Hexa.apk (same path as the old script).
# Embeds ../build/libhexa_engine.so and ../build/libqwen4_skel.so when present.
#   ./build_apk.sh            # release (R8, non-debuggable: the smooth one)
#   ./build_apk.sh debug
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
VARIANT="${1:-release}"
SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}"
[ -d "$SDK" ] || { echo "Android SDK not found at $SDK (set ANDROID_HOME)"; exit 1; }
export ANDROID_HOME="$SDK"
[ -f "$ROOT/local.properties" ] || echo "sdk.dir=$SDK" > "$ROOT/local.properties"
[ -f "$ROOT/../build/libhexa_engine.so" ] || echo "warning: ../build/libhexa_engine.so missing; APK will need a CLI HEXA-SRV daemon"
KS="$ROOT/debug.keystore"
if [ ! -f "$KS" ]; then
  keytool -genkeypair -v -keystore "$KS" -storepass android -alias hexa -keypass android \
    -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Hexa, O=HexagonQwen4, C=US" >/dev/null 2>&1
fi
cd "$ROOT"
TASK=assembleRelease; [ "$VARIANT" = debug ] && TASK=assembleDebug
./gradlew "$TASK"
mkdir -p "$ROOT/build"
cp "$ROOT/app/build/outputs/apk/$VARIANT/app-$VARIANT.apk" "$ROOT/build/Hexa.apk"
ls -lh "$ROOT/build/Hexa.apk"
echo "Install: adb install -r $ROOT/build/Hexa.apk"
