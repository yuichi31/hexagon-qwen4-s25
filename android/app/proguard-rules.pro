# JNI entry points implemented in libhexa_engine.so (Java_org_hexagonqwen4_hexa_EngineService_*)
-keepclasseswithmembernames,includedescriptorclasses class * { native <methods>; }
-keep class org.hexagonqwen4.hexa.EngineService { *; }

# Pure-Java Shizuku client (binder transactions + Parcelable CREATOR)
-keep class rikka.shizuku.** { *; }
-keep class moe.shizuku.** { *; }
-keep class org.hexagonqwen4.hexa.ShizukuBridge { *; }

-dontwarn org.jetbrains.annotations.**
