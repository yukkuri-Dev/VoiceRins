package com.clovercookie.voicerins.audio

import android.Manifest
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.util.Log
import androidx.annotation.RequiresPermission
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sqrt

/** 一般アプリと同じ方法 (MIC) で 3 秒録音して再生し、音量とテスト音の割合を返す。 */
@RequiresPermission(Manifest.permission.RECORD_AUDIO)
fun runRecordingTest(): String {
  val samples = ShortArray(SAMPLE_RATE * 3)
  val record =
    AudioRecord(
      MediaRecorder.AudioSource.MIC,
      SAMPLE_RATE,
      AudioFormat.CHANNEL_IN_MONO,
      AudioFormat.ENCODING_PCM_16BIT,
      samples.size * 2,
    )
  var count = 0
  try {
    record.startRecording()
    while (count < samples.size) {
      val read = record.read(samples, count, samples.size - count, AudioRecord.READ_BLOCKING)
      if (read <= 0) break
      count += read
    }
  } finally {
    record.release()
  }
  val result = analyze(samples, count)
  Log.i("RecordingTest", result)
  play(samples, count)
  return result
}

private fun analyze(samples: ShortArray, count: Int): String {
  // 立ち上がりを除いた後半を Goertzel 法で調べる
  val start = count / 3
  val coefficient = 2 * cos(2 * PI * TEST_TONE_HZ / SAMPLE_RATE)
  var s1 = 0.0
  var s2 = 0.0
  var energy = 0.0
  for (i in start until count) {
    val s0 = samples[i] + coefficient * s1 - s2
    s2 = s1
    s1 = s0
    energy += samples[i].toDouble() * samples[i]
  }
  val n = (count - start).coerceAtLeast(1)
  val tonePower = s1 * s1 + s2 * s2 - coefficient * s1 * s2
  val toneRatio = if (energy > 0) 2 * tonePower / (n * energy) else 0.0
  return "録音 ${count}サンプル / RMS %.0f / テスト音の割合 %.0f%%"
    .format(sqrt(energy / n), toneRatio * 100)
}

private fun play(samples: ShortArray, count: Int) {
  if (count == 0) return
  val track =
    AudioTrack.Builder()
      .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).build())
      .setAudioFormat(
        AudioFormat.Builder()
          .setSampleRate(SAMPLE_RATE)
          .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
          .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
          .build()
      )
      .setTransferMode(AudioTrack.MODE_STATIC)
      .setBufferSizeInBytes(count * 2)
      .build()
  try {
    track.write(samples, 0, count)
    track.play()
    Thread.sleep(count * 1000L / SAMPLE_RATE)
  } finally {
    track.release()
  }
}
