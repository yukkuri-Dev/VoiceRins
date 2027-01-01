import java.util.Properties

plugins {
  alias(libs.plugins.android.application)
  alias(libs.plugins.compose.compiler)
}

// 署名鍵の場所とパスワード。git には入れない (keystore.properties.example を参照)
val keystoreProperties =
  rootProject.file("keystore.properties").takeIf { it.exists() }?.let { file ->
    Properties().apply { file.inputStream().use(::load) }
  }

android {
  namespace = "com.clovercookie.voicerins"
  compileSdk = 37
  defaultConfig {
    applicationId = "com.clovercookie.voicerins"
    minSdk = 24
    targetSdk = 37
    versionCode = 26
    versionName = "1.0"
    // 同梱の推論エンジンは arm64 のみ
    ndk { abiFilters += "arm64-v8a" }
  }

  signingConfigs {
    keystoreProperties?.let { properties ->
      create("release") {
        storeFile = rootProject.file(properties.getProperty("storeFile"))
        storePassword = properties.getProperty("storePassword")
        keyAlias = properties.getProperty("keyAlias")
        keyPassword = properties.getProperty("keyPassword")
      }
    }
  }

  buildTypes {
    release {
      // 鍵が無い環境では署名なしの APK ができる
      signingConfig = signingConfigs.findByName("release")
      isMinifyEnabled = true
      isShrinkResources = true
      proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
    }
  }
  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }
  buildFeatures {
    compose = true
    aidl = true
    buildConfig = true
    shaders = false
  }

  packaging {
    // libaudiocpp.so は実行ファイルなので、インストール時に展開させる
    jniLibs {
      useLegacyPackaging = true
      // Hexagon (DSP) 向けのライブラリは Arm の strip で扱えない
      keepDebugSymbols += "**/libggml-htp-*.so"
    }
    resources {
      excludes += "/META-INF/{AL2.0,LGPL2.1}"
    }
  }
}

kotlin {
  jvmToolchain(17)
}

dependencies {
  val composeBom = platform(libs.androidx.compose.bom)
  implementation(composeBom)

  implementation(libs.androidx.core.ktx)
  implementation(libs.androidx.activity.compose)
  implementation(libs.androidx.lifecycle.runtime.compose)
  implementation(libs.androidx.lifecycle.viewmodel.compose)

  implementation(libs.androidx.compose.ui)
  implementation(libs.androidx.compose.ui.tooling.preview)
  implementation(libs.androidx.compose.material3)
  debugImplementation(libs.androidx.compose.ui.tooling)

  implementation(libs.shizuku.api)
  implementation(libs.shizuku.provider)
}
