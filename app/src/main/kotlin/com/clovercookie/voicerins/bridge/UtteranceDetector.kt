package com.clovercookie.voicerins.bridge

import com.clovercookie.voicerins.audio.SAMPLE_RATE
import kotlin.math.sqrt

/** 20ms ごとの音量を見て、無音で区切られた「ひと区切りの発話」を切り出す。 */
class UtteranceDetector {
  private val preRoll = ArrayDeque<ShortArray>()
  private val speech = ArrayList<ShortArray>()
  private var noiseFloor = 100.0
  private var loudRun = 0
  private var quietRun = 0
  private var loudFrames = 0

  /** [FRAME] サンプルを渡す。区切りがついたら発話全体を返す。 */
  fun push(frame: ShortArray): ShortArray? {
    val level = sqrt(frame.sumOf { it.toDouble() * it } / frame.size)
    val loud = level > maxOf(MIN_LEVEL, noiseFloor * NOISE_RATIO)

    if (speech.isEmpty()) {
      // 周囲の雑音の大きさを追いかける。下がるときはすぐ、上がるときはゆっくり
      noiseFloor = minOf(level, noiseFloor * 1.01 + 1)
      preRoll.addLast(frame)
      if (preRoll.size > PRE_ROLL_FRAMES) preRoll.removeFirst()
      loudRun = if (loud) loudRun + 1 else 0
      if (loudRun >= START_FRAMES) {
        speech.addAll(preRoll)
        preRoll.clear()
        loudFrames = loudRun
        quietRun = 0
      }
      return null
    }

    speech.add(frame)
    if (loud) {
      loudFrames++
      quietRun = 0
    } else {
      quietRun++
    }
    if (quietRun < END_FRAMES && speech.size < MAX_FRAMES) return null

    val keep = speech.size - maxOf(0, quietRun - TAIL_FRAMES)
    // 短すぎる音は物音とみなして捨てる
    val result =
      if (loudFrames >= MIN_LOUD_FRAMES) {
        ShortArray(keep * FRAME).also { joined ->
          for (i in 0 until keep) speech[i].copyInto(joined, i * FRAME)
        }
      } else {
        null
      }
    speech.clear()
    loudRun = 0
    return result
  }

  companion object {
    const val FRAME = SAMPLE_RATE / 50
    private const val MIN_LEVEL = 150.0
    private const val NOISE_RATIO = 3.0
    private const val PRE_ROLL_FRAMES = 10
    private const val START_FRAMES = 3
    // 0.5 秒黙ったら区切る
    private const val END_FRAMES = 25
    private const val TAIL_FRAMES = 5
    private const val MIN_LOUD_FRAMES = 10
    // 長く話し続けても 5 秒で区切る
    private const val MAX_FRAMES = 250
  }
}
