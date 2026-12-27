import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.ksp)
    alias(libs.plugins.hilt)
}

// Version: VERSION (repo root) holds X.Y.Z, raised by scripts/bump-version.sh. The release workflow builds with
// -Prelease: versionName X.Y.Z (its tag is vX.Y.Z) and versionCode X*10000 + Y*100 + Z, which grows with every
// bump and stays above the run numbers (up to 18) that earlier CI releases used. A local build is "X.Y.Z-dev".
val baseVersion = rootProject.file("VERSION").readText().trim()
val isRelease = providers.gradleProperty("release").isPresent
val releaseCode = baseVersion.split('.').map { it.toInt() }.let { (x, y, z) -> x * 10000 + y * 100 + z }

android {
    namespace = "io.github.thanhngochoang.voicetrans"
    compileSdk = 37
    ndkVersion = "28.2.13676358"

    defaultConfig {
        applicationId = "io.github.thanhngochoang.voicetrans"
        // A second install for testing model sharing between apps: ./gradlew assembleDebug -PappIdSuffix=.peer
        providers.gradleProperty("appIdSuffix").orNull?.let { applicationIdSuffix = it }
        minSdk = 29
        targetSdk = 37
        versionCode = if (isRelease) releaseCode else 1
        versionName = if (isRelease) baseVersion else "$baseVersion-dev"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk { abiFilters += "arm64-v8a" }
    }

    // Release signing comes from the environment (CI secrets). Without it the
    // release build falls back to the debug key so local builds keep working.
    val releaseKeystore = System.getenv("ANDROID_KEYSTORE_FILE")?.takeIf { it.isNotBlank() }

    signingConfigs {
        if (releaseKeystore != null) {
            create("release") {
                storeFile = file(releaseKeystore)
                storePassword = System.getenv("ANDROID_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("ANDROID_KEY_ALIAS")
                keyPassword = System.getenv("ANDROID_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName(if (releaseKeystore != null) "release" else "debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures { compose = true }

    androidResources { noCompress += listOf("onnx") }

    testOptions {
        unitTests {
            isIncludeAndroidResources = true
            isReturnDefaultValues = true
        }
    }
}

kotlin {
    jvmToolchain(21)
    compilerOptions { jvmTarget = JvmTarget.JVM_17 }
}

dependencies {
    implementation(files("libs/sherpa-onnx-${libs.versions.sherpaOnnx.get()}.aar"))
    implementation("${libs.jna.get()}@aar")

    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.androidx.core.splashscreen)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.lifecycle.service)
    implementation(libs.androidx.lifecycle.process)
    implementation(libs.androidx.navigation.compose)
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.compose.material.icons.core)
    implementation(libs.androidx.datastore.preferences)
    implementation(libs.hilt.android)
    ksp(libs.hilt.compiler)
    implementation(libs.androidx.hilt.navigation.compose)
    implementation(libs.kotlinx.coroutines.android)

    debugImplementation(libs.androidx.compose.ui.tooling)
    debugImplementation(libs.androidx.compose.ui.test.manifest)

    testImplementation(libs.junit)
    testImplementation(libs.robolectric)
    testImplementation(libs.androidx.test.ext.junit)
    testImplementation(libs.kotlinx.coroutines.test)
    testImplementation(libs.turbine)

    androidTestImplementation(libs.androidx.test.ext.junit)
    androidTestImplementation(libs.androidx.test.runner)
    // Compose tests pull espresso 3.5.0, which crashes on Android 17 (InputManager.getInstance is gone).
    androidTestImplementation(libs.androidx.test.espresso.core)
    androidTestImplementation(platform(libs.androidx.compose.bom))
    androidTestImplementation(libs.androidx.compose.ui.test.junit4)
    androidTestImplementation(libs.kotlinx.coroutines.test)
}

// Rust core: rust/crates/voicetrans-ffi → build/rustJniLibs/arm64-v8a/libvoicetrans_ffi.so (loaded by the UniFFI
// bindings in core/ffi), packed like any other jniLibs folder. Only the native-lib merge tasks depend on it, so
// JVM unit tests and other JVM-only builds need no Rust toolchain. Cargo rebuilds incrementally, so the task
// always runs (no declared outputs).
val rustJniLibs = layout.buildDirectory.dir("rustJniLibs")
val ndkDirectory = androidComponents.sdkComponents.ndkDirectory
val cargoNdkBuild = tasks.register<Exec>("cargoNdkBuild") {
    group = "build"
    description = "Builds libvoicetrans_ffi.so for arm64-v8a with cargo-ndk."
    workingDir = rootProject.file("rust")
    // Local rustup installs; CI has cargo on PATH already.
    val home = System.getProperty("user.home")
    val pathDirs = listOf("/opt/homebrew/opt/rustup/bin", "$home/.cargo/bin").filter { File(it).isDirectory } +
        System.getenv("PATH").orEmpty().split(File.pathSeparator).filter { it.isNotEmpty() }
    environment("PATH", pathDirs.joinToString(File.pathSeparator))
    val cargo = pathDirs.map { File(it, "cargo") }.firstOrNull { it.canExecute() }?.path ?: "cargo"
    commandLine(
        cargo, "ndk", "-t", "arm64-v8a", "--platform", "26", "-o", rustJniLibs.get().asFile.path,
        "build", "--release", "-p", "voicetrans-ffi",
    )
    doFirst { environment("ANDROID_NDK_HOME", ndkDirectory.get().asFile.path) }
}
android.sourceSets.getByName("main").jniLibs.srcDir(rustJniLibs.get().asFile)
tasks.matching { it.name.startsWith("merge") && it.name.endsWith("JniLibFolders") }.configureEach {
    dependsOn(cargoNdkBuild)
}
