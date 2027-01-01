package com.clovercookie.voicerins.rvc

import androidx.annotation.RequiresApi
import java.io.File
import java.io.IOException
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * モデルを読み込んだまま繰り返し変換するエンジンのプロセス (--serve)。
 * 呼び出しはブロックするので IO スレッドから使う。[close] は別スレッドから呼んで待ちを打ち切れる。
 */
@RequiresApi(RvcEngine.MIN_SDK)
class RvcServer(private val process: Process, private val log: File) : AutoCloseable {
  private val input = process.outputStream.bufferedWriter()
  private val output = process.inputStream.bufferedReader()
  private val watchdog = Executors.newSingleThreadScheduledExecutor()

  /** モデルの読み込みが終わるまで待つ。 */
  fun awaitReady() {
    awaitLine(READY_TIMEOUT_SECONDS) { it == "SERVE_READY" }
  }

  fun convert(source: File, target: File) {
    target.delete()
    input.write("${source.path}\t${target.path}\n")
    input.flush()
    val reply = awaitLine(CONVERT_TIMEOUT_SECONDS) { it.startsWith("SERVE_") }
    if (!reply.startsWith("SERVE_OK") || !target.exists()) throw IOException("変換に失敗しました: $reply")
  }

  private fun awaitLine(timeoutSeconds: Long, matches: (String) -> Boolean): String {
    // DSP が応答しなくなった場合に備えて、時間切れでプロセスを止める
    val timeout = watchdog.schedule({ process.destroyForcibly() }, timeoutSeconds, TimeUnit.SECONDS)
    try {
      while (true) {
        val line = output.readLine() ?: break
        if (matches(line)) return line
      }
    } finally {
      timeout.cancel(false)
    }
    val detail = runCatching { log.readLines().takeLast(3).joinToString("\n") }.getOrDefault("")
    throw IOException("変換エンジンが停止しました\n$detail")
  }

  override fun close() {
    process.destroyForcibly()
    watchdog.shutdownNow()
  }

  private companion object {
    const val READY_TIMEOUT_SECONDS = 120L
    const val CONVERT_TIMEOUT_SECONDS = 60L
  }
}
