package com.clovercookie.voicerins.rvc

import android.content.Context
import android.os.Build
import android.util.Log
import androidx.annotation.RequiresApi
import com.clovercookie.voicerins.audio.SAMPLE_RATE
import java.io.File
import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runInterruptible

/**
 * 同梱の audio.cpp を別プロセスで実行して音声を変換する。
 * 推論のメモリはプロセス終了時にすべて解放され、落ちてもアプリは巻き込まれない。
 */
class RvcEngine(private val context: Context, private val models: ModelStore) {
  private val libraryDir = context.applicationInfo.nativeLibraryDir
  private val cpuBinary = File(libraryDir, "libaudiocpp.so")
  private val npuBinary = File(libraryDir, "libaudiocpp_hex.so")
  private val workDir = context.cacheDir

  // FCPE の重みは APK に入っている。エンジンはファイルから読むので最初の 1 回だけ書き出す
  private val fcpeWeights by lazy {
    File(context.filesDir, FCPE_ASSET).also { target ->
      if (!target.exists()) {
        val part = File(context.filesDir, "$FCPE_ASSET.part")
        context.assets.open(FCPE_ASSET).use { input -> part.outputStream().use { input.copyTo(it) } }
        if (!part.renameTo(target)) throw IOException("$FCPE_ASSET を保存できません")
      }
    }
  }

  val isSupported: Boolean
    get() = Build.VERSION.SDK_INT >= MIN_SDK && cpuBinary.exists()

  /** Hexagon v73 以降の SoC か。古い世代は DSP が応答しなくなることがあるので使わない。 */
  val isNpuSupported: Boolean
    get() =
      Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
        npuBinary.exists() &&
        NPU_SOCS.any { Build.SOC_MODEL.startsWith(it) }

  /** 変換して、Hexagon を使えたかを返す。Hexagon で失敗した場合は CPU でやり直す。 */
  @RequiresApi(MIN_SDK)
  suspend fun convert(
    input: File,
    output: File,
    semitones: Int,
    pitch: PitchMethod,
    useNpu: Boolean,
  ): Boolean {
    if (useNpu && isNpuSupported) {
      try {
        run(input, output, semitones, pitch, npu = true)
        return true
      } catch (e: IOException) {
        Log.w(TAG, "Hexagon での変換に失敗したので CPU でやり直す", e)
      }
    }
    run(input, output, semitones, pitch, npu = false)
    return false
  }

  @RequiresApi(MIN_SDK)
  private suspend fun run(
    input: File,
    output: File,
    semitones: Int,
    pitch: PitchMethod,
    npu: Boolean,
  ) {
    val log = File(workDir, if (npu) "rvc-npu.log" else "rvc.log")
    output.delete()
    runInterruptible(Dispatchers.IO) {
      val builder =
        processBuilder(semitones, pitch, npu, "--audio", input.path, "--out", output.path)
          .redirectErrorStream(true)
          .redirectOutput(log)
      val process = builder.start()
      val finished =
        try {
          process.waitFor(if (npu) NPU_TIMEOUT_SECONDS else CPU_TIMEOUT_SECONDS, TimeUnit.SECONDS)
        } finally {
          // キャンセルや時間切れでは推論も止める
          process.destroyForcibly()
        }
      if (!finished) throw IOException("変換が時間内に終わりませんでした")
      val code = process.exitValue()
      if (code != 0 || !output.exists()) {
        val detail = log.readLines().takeLast(3).joinToString("\n")
        // 137 は SIGKILL。端末のメモリ不足で止められた場合が多い
        val reason = if (code == 137) "メモリ不足で停止しました" else "変換に失敗しました ($code)"
        throw IOException("$reason\n$detail")
      }
    }
  }

  /** 常駐して繰り返し変換するエンジンを起動する。[RvcServer.awaitReady] を待ってから使う。 */
  @RequiresApi(MIN_SDK)
  fun startServer(semitones: Int, pitch: PitchMethod, npu: Boolean): RvcServer {
    val log = File(workDir, "rvc-serve.log")
    val builder = processBuilder(semitones, pitch, npu, "--serve").redirectError(log)
    // 既定の前後 1 秒の埋め草は、短い区間を続けて変換するには重すぎる
    builder.environment()["AUDIOCPP_RVC_PAD_MS"] = SERVER_PAD_MS
    // 先頭のコンテキストと前側パディングは Stitcher で使わないため、デコーダ計算を省く
    builder.environment()["AUDIOCPP_RVC_DECODE_SKIP_MS"] = SERVER_DECODE_SKIP_MS
    val process = builder.start()
    return RvcServer(process, log)
  }

  private fun processBuilder(
    semitones: Int,
    pitch: PitchMethod,
    npu: Boolean,
    vararg extra: String,
  ): ProcessBuilder {
    val builder =
      ProcessBuilder(
          (if (npu) npuBinary else cpuBinary).path,
          "--task", "vc",
          "--family", "rvc",
          "--model", models.baseModel.path,
          // rvc-f16.gguf を F32 に展開せず FP16 のまま保持してメモリ帯域と使用量を抑える
          "--session-option", "rvc.weight_type=f16",
          "--request-option", "voice_model_path=${models.voiceModel.path}",
          "--request-option", "semitone_shift=$semitones",
          // 32k や 40k のモデルでも、仮想マイクと同じ周波数で出す
          "--request-option", "output_sample_rate=$SAMPLE_RATE",
          // モデル配布元の推奨値
          "--request-option", "rms_mix_rate=0.5",
          "--request-option", "unvoiced_protection=0.33",
          "--backend", "cpu",
          "--threads", THREADS.toString(),
          *extra,
        )
        .directory(workDir)
    builder.environment()["LD_LIBRARY_PATH"] = libraryDir
    builder.environment()["AUDIOCPP_RVC_F0"] = pitch.id
    if (pitch == PitchMethod.FCPE) builder.environment()["AUDIOCPP_RVC_FCPE"] = fcpeWeights.path
    if (npu) {
      // 実行ファイルからは libcdsprpc.so があるベンダーの場所が検索されないので足す
      builder.environment()["LD_LIBRARY_PATH"] = "$libraryDir:/vendor/lib64"
      builder.environment()["AUDIOCPP_HEXAGON"] = "1"
      // DSP 側のライブラリを探す場所
      builder.environment()["ADSP_LIBRARY_PATH"] = libraryDir
    }
    return builder
  }

  companion object {
    const val MIN_SDK = 28
    private const val TAG = "RvcEngine"
    private const val THREADS = 4
    private const val FCPE_ASSET = "fcpe.safetensors"
    private const val SERVER_PAD_MS = "50"
    // 前側 pad (50ms) + CONTEXT (120ms) のうち先頭 90ms をデコーダから除外 (受容野マージン 30ms を残す)
    private const val SERVER_DECODE_SKIP_MS = "140"
    // DSP が応答しなくなった場合に CPU へ切り替えるまでの時間。30 秒の入力でも通常は 1 分以内
    private const val NPU_TIMEOUT_SECONDS = 180L
    private const val CPU_TIMEOUT_SECONDS = 600L
    private val NPU_SOCS = listOf("SM8550", "SM8635", "SM8650", "SM8750", "SM8850")
  }
}
