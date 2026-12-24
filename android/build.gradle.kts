// Top-level build file. Module config lives in app/build.gradle.kts.
plugins {
    id("com.android.application") version "9.5.3" apply false
    // AGP 9 compiles Kotlin itself (built-in Kotlin); declaring KGP here pins the Kotlin
    // compiler version so it matches the Compose compiler plugin below.
    id("org.jetbrains.kotlin.android") version "2.4.21" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.4.21" apply false
    id("com.android.compose.screenshot") version "0.0.1-alpha16" apply false
}
