package com.clovercookie.voicerins.bridge

import com.clovercookie.voicerins.audio.SAMPLE_RATE
import kotlin.math.sqrt

private const val MS = SAMPLE_RATE / 1000

// つなぎ目で重ねる長さ
private const val FADE = 20 * MS
// 重ねる位置を、波形が合うようにずらせる幅
private const val SEARCH = 10 * MS
// エンジンの出力は入力よりこれだけ短い (末尾が欠ける)
private const val ENGINE_LOSS = 20 * MS
// 声の立ち上がりを自然にするために、前の音も一緒に変換する
private const val CONTEXT = 120 * MS
// 変換時間のぶれで途切れないように、話し始めに入れる無音
private const val CUSHION = 50 * MS
// 小さな声も拾えるように低めにする
private const val MIN_LEVEL = 60.0
private const val NOISE_RATIO = 2.0
// 短い間や弱い音で細切れにならないように、声が止んでもこの間は変換を続ける
private const val HANGOVER = 500 * MS

/**
 * 変換する範囲。[voiced] が false なら声が無いので変換しなくてよい。
 * [level] は新しい区間の最大音量、[threshold] はそのときの声の判定基準 (調整用)。
 */
class Window(
  val samples: ShortArray,
  val voiced: Boolean,
  val level: Int = 0,
  val threshold: Int = 0,
)

/** 届いた音を溜めて、[block] サンプル増えるたびに直近の範囲を切り出す。 */
class SlidingWindow(private val block: Int) {
  private val history = ShortArray(block + CONTEXT + FADE + SEARCH + ENGINE_LOSS)
  /** 切り出す範囲のサンプル数。 */
  val size: Int
    get() = history.size

  private var filled = 0
  private var noiseFloor = 100.0
  private var quiet = Int.MAX_VALUE / 2
  private var peak = 0.0

  fun push(frame: ShortArray): Window? {
    history.copyInto(history, 0, frame.size)
    frame.copyInto(history, history.size - frame.size)

    var sum = 0L
    for (s in frame) sum += s.toLong() * s
    val level = sqrt(sum.toDouble() / frame.size)
    val threshold = maxOf(MIN_LEVEL, noiseFloor * NOISE_RATIO)
    // 長時間の無音で桁あふれしないように上限を設ける
    quiet = if (level > threshold) 0 else minOf(quiet + frame.size, Int.MAX_VALUE / 2)
    peak = maxOf(peak, level)
    // 周囲の雑音の大きさを追いかける。下がるときはすぐ、上がるときはゆっくり
    noiseFloor = minOf(level, noiseFloor * 1.002 + 0.2)

    filled += frame.size
    if (filled < block) return null
    filled = 0
    // この区間に声があるか、止んで間もなければ変換する (無音区間は配列コピーを省く)
    val voiced = quiet < block + HANGOVER
    val window =
      Window(if (voiced) history.copyOf() else ShortArray(0), voiced, peak.toInt(), threshold.toInt())
    peak = 0.0
    return window
  }
}

/** 変換結果から新しい [block] サンプル分を取り出し、前の区間と重ねてつなぐ。 */
class Stitcher(private val block: Int) {
  private var tail: ShortArray? = null

  /** 声の無い区間が来たら呼ぶ。 */
  fun reset() {
    tail = null
  }

  fun stitch(converted: ShortArray): ShortArray {
    val latest = converted.size - block - FADE
    require(latest >= SEARCH) { "変換結果が短すぎます (${converted.size})" }
    val previous = tail
    val start = if (previous == null) latest else bestStart(converted, previous, latest)

    val lead = if (previous == null) CUSHION else 0
    val output = ShortArray(lead + block)
    converted.copyInto(output, lead, start, start + block)
    if (previous != null) {
      for (i in 0 until FADE) {
        val mix = i.toFloat() / FADE
        output[i] = (previous[i] * (1 - mix) + output[i] * mix).toInt().toShort()
      }
    }
    tail = converted.copyOfRange(start + block, start + block + FADE)
    return output
  }

  /** 前の区間の終わりと波形が一番似ている開始位置を探す (SOLA)。 */
  private fun bestStart(converted: ShortArray, previous: ShortArray, latest: Int): Int {
    var best = latest
    var bestScore = -Double.MAX_VALUE
    for (start in latest downTo latest - SEARCH) {
      var dot = 0.0
      var energy = 1.0
      // 計算量を抑えるために 4 サンプルおきに比べる
      for (i in 0 until FADE step 4) {
        val sample = converted[start + i].toDouble()
        dot += sample * previous[i]
        energy += sample * sample
      }
      val score = dot / sqrt(energy)
      if (score > bestScore) {
        bestScore = score
        best = start
      }
    }
    return best
  }
}

/** 変換が区切りの長さに追いつかない状態が続いているかを調べる。 */
class ConversionPace(private val blockSeconds: Float) {
  private val recent = ArrayDeque<Boolean>()
  private var reported = false

  /** 直近の半分以上が間に合っていなければ、一度だけ true を返す。 */
  fun isBehind(convertSeconds: Float): Boolean {
    if (reported) return false
    recent.addLast(convertSeconds > blockSeconds * LIMIT)
    if (recent.size > COUNT) recent.removeFirst()
    reported = recent.count { it } >= COUNT / 2
    return reported
  }

  private companion object {
    const val COUNT = 10
    const val LIMIT = 0.9f
  }
}
