import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
    id("com.android.compose.screenshot")
}

// ---------------------------------------------------------------------------
// Native engine staging.
// scripts/build_all.ps1 writes build/libhexa_engine.so (JNI server) and
// build/libqwen4_skel.so (Hexagon v79 DSP skeleton) at the repo root. They are
// copied into generated source dirs so the APK embeds them exactly like the old
// aapt2/d8 pipeline did. If they are missing the app still builds and works
// against an external CLI HEXA-SRV daemon on 127.0.0.1:8765.
// ---------------------------------------------------------------------------
val repoBuildDir = rootProject.file("../build")
val engineStageDir = layout.buildDirectory.dir("engine")

val stageEngineLibs = tasks.register<Copy>("stageEngineLibs") {
    from(repoBuildDir) { include("libhexa_engine.so") }
    into(engineStageDir.map { it.dir("jniLibs/arm64-v8a") })
}
val stageEngineAssets = tasks.register<Copy>("stageEngineAssets") {
    from(repoBuildDir) { include("libqwen4_skel.so") }
    into(engineStageDir.map { it.dir("assets") })
}

val hexaKeystore = rootProject.file("debug.keystore")

android {
    namespace = "org.hexagonqwen4.hexa"
    compileSdk {
        version = release(37) { minorApiLevel = 2 }
    }

    defaultConfig {
        applicationId = "org.hexagonqwen4.hexa"
        minSdk = 31
        targetSdk = 36
        versionCode = 6
        versionName = "2.0-compose"
        ndk { abiFilters += "arm64-v8a" }
    }

    signingConfigs {
        // Same key as the legacy aapt2 build (android/debug.keystore, alias "hexa"), so
        // `adb install -r` upgrades the installed app in place and keeps chats + KV states.
        create("hexa") {
            storeFile = hexaKeystore
            storePassword = "android"
            keyAlias = "hexa"
            keyPassword = "android"
        }
    }

    buildTypes {
        getByName("release") {
            // Non-debuggable + R8 is what makes Compose scroll and stream smoothly.
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            if (hexaKeystore.exists()) signingConfig = signingConfigs.getByName("hexa")
        }
        getByName("debug") {
            if (hexaKeystore.exists()) signingConfig = signingConfigs.getByName("hexa")
        }
    }

    sourceSets {
        getByName("main") {
            jniLibs.directories.add(engineStageDir.get().dir("jniLibs").asFile.path)
            assets.directories.add(engineStageDir.get().dir("assets").asFile.path)
        }
    }

    packaging {
        // Equivalent of android:extractNativeLibs="true": libhexa_engine.so is extracted to disk.
        jniLibs { useLegacyPackaging = true }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures { compose = true }

    experimentalProperties["android.experimental.enableScreenshotTest"] = true

    lint {
        abortOnError = false
        checkReleaseBuilds = false
    }

    testOptions {
        unitTests {
            isIncludeAndroidResources = true
            all { t ->
                t.jvmArgs("-Xmx3g")
            }
        }
    }
}

kotlin {
    compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }
}

tasks.named("preBuild") { dependsOn(stageEngineLibs, stageEngineAssets) }

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2026.12.00")
    implementation(composeBom)
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.compose.ui:ui-tooling-preview")
    debugImplementation("androidx.compose.ui:ui-tooling")

    implementation("androidx.core:core-ktx:1.20.0")
    implementation("androidx.activity:activity-compose:1.13.1")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.11.1")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.11.1")
    implementation("androidx.lifecycle:lifecycle-process:2.11.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")
    implementation("androidx.profileinstaller:profileinstaller:1.4.1")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20250517")

    // Compose Preview Screenshot Testing (layoutlib). Render: ./gradlew updateDebugScreenshotTest
    screenshotTestImplementation(composeBom)
    screenshotTestImplementation("com.android.tools.screenshot:screenshot-validation-api:0.0.1-alpha16")
    screenshotTestImplementation("androidx.compose.ui:ui-tooling")
}
