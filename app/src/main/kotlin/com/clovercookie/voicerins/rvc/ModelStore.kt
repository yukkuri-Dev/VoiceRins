package com.clovercookie.voicerins.rvc

import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.zip.ZipInputStream
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

private class RemoteFile(val name: String, val url: String, val size: Long, val sha256: String)

// HuBERT と RMVPE を含む audio.cpp 用のパッケージ
private val BaseModel =
  RemoteFile(
    "rvc-f16.gguf",
    "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/0dc9c9307387635eb7731ae879671026c6994824/RVC-GGUF/rvc-f16.gguf",
    1_260_187_648,
    "09bd8f233e7ae82697826513c94d754c3904e58e30ad503b83437defccf99a72",
  )

/** 変換に使うモデルを [directory] で管理する。共通のモデルはダウンロードし、声のモデルは利用者が追加する。 */
class ModelStore(private val directory: File) {
  val baseModel = File(directory, BaseModel.name)
  private val voicesDirectory = File(directory, "voices")
  private val selection = File(directory, "selected-voice.txt")

  /** 利用者が追加した声の名前。 */
  val voices: List<String>
    get() =
      voicesDirectory
        .listFiles { file -> file.extension == "pth" }
        .orEmpty()
        .map { it.nameWithoutExtension }
        .sorted()

  /** 変換に使う声。選んだモデルが無くなっていれば残りの先頭、1 つも無ければ空。 */
  val selectedVoice: String
    get() =
      selection.takeIf { it.exists() }?.readText()?.takeIf { it in voices }
        ?: voices.firstOrNull().orEmpty()

  val voiceModel: File
    get() = voiceFile(selectedVoice)

  fun select(name: String) {
    directory.mkdirs()
    selection.writeText(name)
  }

  fun delete(name: String) {
    voiceFile(name).delete()
  }

  private fun voiceFile(name: String) = File(voicesDirectory, "$name.pth")

  /**
   * [open] で読める .pth (または .pth を含む zip) を声として追加し、付けた名前を返す。
   * 読めるモデルかどうかは確かめないので、呼び出し側で試しに変換すること。
   */
  suspend fun importVoice(fileName: String, open: () -> InputStream): String =
    withContext(Dispatchers.IO) {
      voicesDirectory.mkdirs()
      val part = File(voicesDirectory, "import.part")
      try {
        // .pth 自体も zip 形式なので、拡張子ではなく中に .pth があるかで見分ける
        val zipped =
          ZipInputStream(open().buffered()).use { zip ->
            generateSequence { zip.nextEntry }
              .any { entry ->
                entry.name.endsWith(".pth").also { found -> if (found) copyVoice(zip, part) }
              }
          }
        if (!zipped) open().use { copyVoice(it, part) }
        val name = unusedName(fileName)
        if (!part.renameTo(voiceFile(name))) throw IOException("音声モデルを保存できません")
        name
      } finally {
        part.delete()
      }
    }

  private suspend fun copyVoice(input: InputStream, target: File) {
    target.outputStream().use { output ->
      val buffer = ByteArray(256 * 1024)
      var total = 0L
      while (true) {
        coroutineContext.ensureActive()
        val read = input.read(buffer)
        if (read < 0) break
        total += read
        // RVC の声のモデルは大きくても 200MB 程度
        if (total > MAX_VOICE_BYTES) throw IOException("声のモデルにしては大きすぎます")
        output.write(buffer, 0, read)
      }
    }
  }

  private fun unusedName(fileName: String): String {
    val base =
      fileName
        .substringBeforeLast('.')
        .replace(Regex("[^\\p{L}\\p{N} _.-]"), "_")
        .take(40)
        .trim(' ', '.')
        .ifEmpty { "voice" }
    val taken = voices.map { it.lowercase() }.toSet()
    return generateSequence(1) { it + 1 }
      .map { if (it == 1) base else "$base ($it)" }
      .first { it.lowercase() !in taken }
  }

  /** どの声でも使う共通のモデルがあるか。 */
  val isBaseReady: Boolean
    get() = baseModel.length() == BaseModel.size

  val isReady: Boolean
    get() = isBaseReady && voiceModel.length() > 0

  val downloadBytes: Long = BaseModel.size

  /** 共通のモデルを取得する。中断しても次回は続きから再開する。 */
  suspend fun download(onProgress: (Long) -> Unit) =
    withContext(Dispatchers.IO) {
      directory.mkdirs()
      if (!isBaseReady) fetch(BaseModel, baseModel, onProgress)
    }

  private suspend fun fetch(remote: RemoteFile, target: File, onProgress: (Long) -> Unit) {
    val part = File(directory, "${remote.name}.part")
    var offset = part.length()
    if (offset > remote.size) offset = 0
    if (offset < remote.size) {
      val needed = remote.size - offset + SPARE_BYTES
      if (directory.usableSpace < needed) {
        throw IOException("空き容量が足りません (あと ${needed / 1_000_000}MB 必要)")
      }
      val connection = URL(remote.url).openConnection() as HttpURLConnection
      try {
        connection.connectTimeout = 30_000
        connection.readTimeout = 30_000
        if (offset > 0) connection.setRequestProperty("Range", "bytes=$offset-")
        val code = connection.responseCode
        if (code != HttpURLConnection.HTTP_OK && code != HttpURLConnection.HTTP_PARTIAL) {
          throw IOException("ダウンロードに失敗しました (HTTP $code)")
        }
        val resume = code == HttpURLConnection.HTTP_PARTIAL
        if (!resume) offset = 0
        connection.inputStream.use { input ->
          FileOutputStream(part, resume).use { output ->
            val buffer = ByteArray(256 * 1024)
            var total = offset
            var reported = 0L
            while (true) {
              coroutineContext.ensureActive()
              val read = input.read(buffer)
              if (read < 0) break
              output.write(buffer, 0, read)
              total += read
              if (total - reported >= 2_000_000) {
                reported = total
                onProgress(total)
              }
            }
          }
        }
      } finally {
        connection.disconnect()
      }
    }
    if (part.length() < remote.size) throw IOException("通信が途中で切れました。もう一度実行してください")
    if (sha256(part) != remote.sha256) {
      part.delete()
      throw IOException("${remote.name} の内容が想定と違います")
    }
    if (!part.renameTo(target)) throw IOException("${target.name} を保存できません")
  }

  private suspend fun sha256(file: File): String {
    val digest = MessageDigest.getInstance("SHA-256")
    file.inputStream().use { input ->
      val buffer = ByteArray(1024 * 1024)
      while (true) {
        coroutineContext.ensureActive()
        val read = input.read(buffer)
        if (read < 0) break
        digest.update(buffer, 0, read)
      }
    }
    return digest.digest().joinToString("") { "%02x".format(it) }
  }

  companion object {
    private const val MAX_VOICE_BYTES = 500_000_000L
    private const val SPARE_BYTES = 200_000_000L
  }
}
