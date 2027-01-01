package com.clovercookie.voicerins.shizuku

import android.content.Context
import android.os.Binder
import android.os.Build
import android.os.ParcelFileDescriptor
import androidx.annotation.Keep
import com.clovercookie.voicerins.IShellService
import com.clovercookie.voicerins.audio.VoiceEffect
import kotlin.system.exitProcess

/**
 * Shizuku が起動する別プロセスで動く UserService。
 * shell (adb) または root の権限で実行される。
 */
class ShellService @Keep constructor(context: Context) : IShellService.Stub() {

  private val mic = if (Build.VERSION.SDK_INT >= 34) VirtualMic(context) else null

  override fun destroy() {
    stopMic()
    exitProcess(0)
  }

  @Synchronized
  override fun startMic(effect: Int): String = start(effect, null)

  @Synchronized
  override fun startBridge(micOut: ParcelFileDescriptor, injectIn: ParcelFileDescriptor): String {
    val pipes =
      Pipes(
        ParcelFileDescriptor.AutoCloseOutputStream(micOut),
        ParcelFileDescriptor.AutoCloseInputStream(injectIn),
      )
    val error = start(VoiceEffect.NONE.ordinal, pipes)
    if (error.isNotEmpty()) {
      pipes.micOut.close()
      pipes.injectIn.close()
    }
    return error
  }

  private fun start(effect: Int, pipes: Pipes?): String {
    if (mic == null || Build.VERSION.SDK_INT < 34) return "Android 14 以降が必要です"
    // 権限チェックが呼び出し元アプリではなく shell の UID で行われるようにする
    val identity = Binder.clearCallingIdentity()
    return try {
      mic.effect = VoiceEffect.entries[effect]
      mic.start(pipes)
      ""
    } catch (e: Throwable) {
      // リフレクション越しの例外は原因を取り出して返す
      (e.cause ?: e).toString()
    } finally {
      Binder.restoreCallingIdentity(identity)
    }
  }

  @Synchronized
  override fun stopMic() {
    if (Build.VERSION.SDK_INT >= 34) mic?.stop()
  }

  override fun setEffect(effect: Int) {
    if (Build.VERSION.SDK_INT >= 34) mic?.effect = VoiceEffect.entries[effect]
  }

  override fun isMicRunning(): Boolean = Build.VERSION.SDK_INT >= 34 && mic?.isRunning == true

  override fun exec(command: String): String {
    // 終わらないコマンドで Binder スレッドが塞がらないように時間制限をかける
    val process =
      ProcessBuilder("timeout", TIMEOUT_SECONDS, "sh", "-c", command)
        .redirectErrorStream(true)
        .start()
    val output = StringBuilder()
    process.inputStream.bufferedReader().use { reader ->
      val buffer = CharArray(4096)
      while (true) {
        val read = reader.read(buffer)
        if (read < 0) break
        // Binder の転送上限を超えないように切り詰める
        output.append(buffer, 0, minOf(read, MAX_OUTPUT_CHARS - output.length))
      }
    }
    return "$output\n[exit ${process.waitFor()}]"
  }

  private companion object {
    const val TIMEOUT_SECONDS = "10"
    const val MAX_OUTPUT_CHARS = 64 * 1024
  }
}
