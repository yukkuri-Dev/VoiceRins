package com.clovercookie.voicerins.audio

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin

const val SAMPLE_RATE = 48_000
const val TEST_TONE_HZ = 1_000

enum class VoiceEffect(val label: String) {
  NONE("そのまま"),
  HIGH("高い声"),
  LOW("低い声"),
  ROBOT("ロボット"),
  TEST_TONE("テスト音"),
}

/** PCM16 モノラルをその場で加工する。状態を持つので 1 スレッドから使う。 */
class VoiceProcessor {
  private val ring = FloatArray(RING_SIZE)
  private var writeIndex = 0
  private var delay = 0f
  private var phase = 0.0

  fun process(samples: ShortArray, count: Int, effect: VoiceEffect) {
    for (i in 0 until count) {
      val input = samples[i].toFloat()
      ring[writeIndex] = input
      val output =
        when (effect) {
          VoiceEffect.NONE -> input
          VoiceEffect.HIGH -> shiftPitch(1.5f)
          VoiceEffect.LOW -> shiftPitch(0.75f)
          VoiceEffect.ROBOT -> input * oscillate(60)
          VoiceEffect.TEST_TONE -> 8_000f * oscillate(TEST_TONE_HZ)
        }
      writeIndex = (writeIndex + 1) % RING_SIZE
      samples[i] = output.coerceIn(-32768f, 32767f).toInt().toShort()
    }
  }

  private fun oscillate(hz: Int): Float {
    phase = (phase + 2 * PI * hz / SAMPLE_RATE) % (2 * PI)
    return sin(phase).toFloat()
  }

  /** 読み出し位置を動かす 2 本のディレイラインをクロスフェードする簡易ピッチシフト。 */
  private fun shiftPitch(ratio: Float): Float {
    delay = (delay + 1f - ratio + WINDOW) % WINDOW
    val other = (delay + WINDOW / 2f) % WINDOW
    val gain = 1f - abs(2f * delay / WINDOW - 1f)
    return read(delay) * gain + read(other) * (1f - gain)
  }

  private fun read(delaySamples: Float): Float {
    val position = (writeIndex - delaySamples + RING_SIZE) % RING_SIZE
    val index = position.toInt()
    val fraction = position - index
    return ring[index % RING_SIZE] * (1f - fraction) + ring[(index + 1) % RING_SIZE] * fraction
  }

  private companion object {
    const val RING_SIZE = 4096
    const val WINDOW = 1920f // 40ms
  }
}
