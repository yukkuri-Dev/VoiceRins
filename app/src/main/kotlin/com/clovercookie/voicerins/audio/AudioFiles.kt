package com.clovercookie.voicerins.audio

import android.Manifest
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaRecorder
import android.net.Uri
import androidx.annotation.RequiresPermission
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** 16bit モノラル WAV を少しずつ書き出す。ヘッダーの長さは close() で確定する。 */
class WavWriter(file: File, private val sampleRate: Int) : AutoCloseable {
  private val output = RandomAccessFile(file, "rw")
  var sampleCount = 0L
    private set

  init {
    output.setLength(0)
    output.write(ByteArray(HEADER_SIZE))
  }

  fun write(samples: ShortArray, count: Int) {
    val bytes = ByteBuffer.allocate(count * 2).order(ByteOrder.LITTLE_ENDIAN)
    bytes.asShortBuffer().put(samples, 0, count)
    output.write(bytes.array())
    sampleCount += count
  }

  override fun close() {
    val dataSize = (sampleCount * 2).toInt()
    val header = ByteBuffer.allocate(HEADER_SIZE).order(ByteOrder.LITTLE_ENDIAN)
    header.put("RIFF".toByteArray()).putInt(36 + dataSize).put("WAVEfmt ".toByteArray())
    header.putInt(16).putShort(1).putShort(1).putInt(sampleRate).putInt(sampleRate * 2)
    header.putShort(2).putShort(16).put("data".toByteArray()).putInt(dataSize)
    output.seek(0)
    output.write(header.array())
    output.close()
  }

  private companion object {
    const val HEADER_SIZE = 44
  }
}

class WavData(val sampleRate: Int, val samples: ShortArray)

/** 16bit か 32bit float のモノラル WAV を読む。 */
fun readWav(file: File): WavData {
  val buffer = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
  var sampleRate = 0
  var bits = 0
  // 先頭の "RIFF サイズ WAVE" の後ろにチャンクが並ぶ
  buffer.position(12)
  while (buffer.remaining() >= 8) {
    val id = String(ByteArray(4).also { buffer.get(it) })
    val size = buffer.int
    val next = buffer.position() + size + size % 2
    if (id == "fmt ") {
      sampleRate = buffer.getInt(buffer.position() + 4)
      bits = buffer.getShort(buffer.position() + 14).toInt()
    } else if (id == "data") {
      val data = buffer.slice().order(ByteOrder.LITTLE_ENDIAN)
      data.limit(minOf(size, data.capacity()))
      val samples =
        when (bits) {
          16 -> ShortArray(data.remaining() / 2) { data.short }
          32 ->
            ShortArray(data.remaining() / 4) {
              (data.float * 32767f).coerceIn(-32768f, 32767f).toInt().toShort()
            }
          else -> throw IOException("未対応の WAV です (${bits}bit)")
        }
      return WavData(sampleRate, samples)
    }
    buffer.position(minOf(next, buffer.limit()))
  }
  throw IOException("WAV に音声データがありません")
}

/** [shouldContinue] が false になるまで、最長 [maxSeconds] 秒マイクを録音する。戻り値は秒数。 */
@RequiresPermission(Manifest.permission.RECORD_AUDIO)
fun recordWav(target: File, maxSeconds: Int, shouldContinue: () -> Boolean): Float {
  val minSize =
    AudioRecord.getMinBufferSize(
      SAMPLE_RATE,
      AudioFormat.CHANNEL_IN_MONO,
      AudioFormat.ENCODING_PCM_16BIT,
    )
  val record =
    AudioRecord(
      MediaRecorder.AudioSource.MIC,
      SAMPLE_RATE,
      AudioFormat.CHANNEL_IN_MONO,
      AudioFormat.ENCODING_PCM_16BIT,
      maxOf(minSize, SAMPLE_RATE),
    )
  try {
    record.startRecording()
    check(record.recordingState == AudioRecord.RECORDSTATE_RECORDING) { "マイクを開けません" }
    WavWriter(target, SAMPLE_RATE).use { wav ->
      val buffer = ShortArray(SAMPLE_RATE / 20)
      while (shouldContinue() && wav.sampleCount < maxSeconds.toLong() * SAMPLE_RATE) {
        val read = record.read(buffer, 0, buffer.size)
        if (read < 0) throw IOException("録音に失敗しました ($read)")
        wav.write(buffer, read)
      }
      return wav.sampleCount.toFloat() / SAMPLE_RATE
    }
  } finally {
    record.release()
  }
}

/** 端末で再生できる音声ファイルを、先頭 [maxSeconds] 秒までのモノラル WAV にする。戻り値は秒数。 */
fun decodeToWav(context: Context, source: Uri, target: File, maxSeconds: Int): Float {
  val extractor = MediaExtractor()
  var codec: MediaCodec? = null
  var wav: WavWriter? = null
  try {
    extractor.setDataSource(context, source, null)
    val track =
      (0 until extractor.trackCount).firstOrNull {
        extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
      } ?: throw IOException("音声が含まれていません")
    val inputFormat = extractor.getTrackFormat(track)
    extractor.selectTrack(track)
    val decoder = MediaCodec.createDecoderByType(inputFormat.getString(MediaFormat.KEY_MIME)!!)
    codec = decoder
    decoder.configure(inputFormat, null, null, 0)
    decoder.start()

    var sampleRate = 0
    var channels = 0
    var isFloat = false
    var inputDone = false
    val info = MediaCodec.BufferInfo()
    while (true) {
      if (!inputDone) {
        val index = decoder.dequeueInputBuffer(TIMEOUT_US)
        if (index >= 0) {
          val size = extractor.readSampleData(decoder.getInputBuffer(index)!!, 0)
          if (size < 0) {
            decoder.queueInputBuffer(index, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            inputDone = true
          } else {
            decoder.queueInputBuffer(index, 0, size, extractor.sampleTime, 0)
            extractor.advance()
          }
        }
      }
      val index = decoder.dequeueOutputBuffer(info, TIMEOUT_US)
      if (index < 0) continue
      if (wav == null) {
        val format = decoder.getOutputFormat(index)
        sampleRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
        isFloat =
          format.containsKey(MediaFormat.KEY_PCM_ENCODING) &&
            format.getInteger(MediaFormat.KEY_PCM_ENCODING) == AudioFormat.ENCODING_PCM_FLOAT
        wav = WavWriter(target, sampleRate)
      }
      val bytes = decoder.getOutputBuffer(index)!!
      bytes.position(info.offset).limit(info.offset + info.size)
      val mono = downmix(bytes.slice().order(ByteOrder.nativeOrder()), channels, isFloat)
      val remaining = maxSeconds.toLong() * sampleRate - wav.sampleCount
      wav.write(mono, minOf(mono.size.toLong(), remaining).toInt())
      decoder.releaseOutputBuffer(index, false)
      val ended = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
      if (ended || wav.sampleCount >= maxSeconds.toLong() * sampleRate) break
    }
    return (wav?.sampleCount ?: 0L).toFloat() / sampleRate
  } finally {
    wav?.close()
    codec?.release()
    extractor.release()
  }
}

private fun downmix(bytes: ByteBuffer, channels: Int, isFloat: Boolean): ShortArray {
  val bytesPerSample = if (isFloat) 4 else 2
  return ShortArray(bytes.remaining() / (bytesPerSample * channels)) {
    var sum = 0f
    repeat(channels) {
      sum += if (isFloat) bytes.float * 32767f else bytes.short.toFloat()
    }
    (sum / channels).coerceIn(-32768f, 32767f).toInt().toShort()
  }
}

private const val TIMEOUT_US = 10_000L
