package com.clovercookie.voicerins.shizuku

import android.annotation.SuppressLint
import android.content.AttributionSource
import android.content.Context
import android.content.ContextWrapper
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder.AudioSource
import android.os.Process
import androidx.annotation.RequiresApi
import com.clovercookie.voicerins.audio.SAMPLE_RATE
import com.clovercookie.voicerins.audio.VoiceEffect
import com.clovercookie.voicerins.audio.VoiceProcessor
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import kotlin.concurrent.thread

/** アプリとやり取りするパイプ。 */
class Pipes(val micOut: OutputStream, val injectIn: InputStream)

/** shell の UID と一致するパッケージ名を名乗る Context。 */
private class ShellContext(base: Context) : ContextWrapper(base) {
  override fun getPackageName() = "com.android.shell"

  override fun getOpPackageName() = "com.android.shell"

  override fun getApplicationContext(): Context = this

  @RequiresApi(31)
  override fun getAttributionSource(): AttributionSource =
    AttributionSource.Builder(Process.myUid()).setPackageName("com.android.shell").build()
}

/**
 * AudioPolicy (非公開 API) で他アプリの録音先を仮想入力に差し替え、
 * 実マイクの音を加工して流し込む。shell の MODIFY_AUDIO_ROUTING が必要。
 */
@RequiresApi(34)
@SuppressLint("PrivateApi", "MissingPermission", "WrongConstant")
class VirtualMic(context: Context) {
  private val context = ShellContext(context)

  @Volatile var effect = VoiceEffect.NONE
  @Volatile private var active = false
  private var worker: Thread? = null
  private var policy: Any? = null

  val isRunning: Boolean
    get() = active && worker?.isAlive == true

  /** [pipes] を渡すと加工はせず、録った音を外に出して、外から受け取った音を流す。 */
  fun start(pipes: Pipes? = null) {
    stop()
    var record: AudioRecord? = null
    var track: AudioTrack? = null
    try {
      track = registerPolicy()
      record = createRecord()
      record.startRecording()
      check(record.recordingState == AudioRecord.RECORDSTATE_RECORDING) { "実マイクを開けません" }
      track.play()
    } catch (e: Throwable) {
      record?.release()
      track?.release()
      unregisterPolicy()
      throw e
    }
    active = true
    worker =
      thread(name = "virtual-mic") {
        if (pipes == null) pump(record, track) else bridge(record, track, pipes)
      }
  }

  fun stop() {
    active = false
    worker?.join(1_000)
    worker = null
    unregisterPolicy()
  }

  private fun pump(record: AudioRecord, track: AudioTrack) {
    Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
    val processor = VoiceProcessor()
    val buffer = ShortArray(SAMPLE_RATE / 100)
    try {
      while (active) {
        val read = record.read(buffer, 0, buffer.size)
        if (read < 0) break
        processor.process(buffer, read, effect)
        if (track.write(buffer, 0, read) < 0) break
      }
    } finally {
      active = false
      record.release()
      track.release()
    }
  }

  private fun bridge(record: AudioRecord, track: AudioTrack, pipes: Pipes) {
    Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
    val injector = thread(name = "virtual-mic-inject") { inject(track, pipes.injectIn) }
    val buffer = ByteArray(SAMPLE_RATE / 50 * 2)
    try {
      while (active) {
        val read = record.read(buffer, 0, buffer.size)
        if (read < 0) break
        pipes.micOut.write(buffer, 0, read)
      }
    } catch (_: IOException) {
      // 受け手のアプリが終了した
    } finally {
      // アプリ側が落ちたときに仮想マイクが無音のまま残らないように、実マイクへ戻す
      if (active) {
        active = false
        unregisterPolicy()
      }
      record.release()
      runCatching { pipes.micOut.close() }
      injector.join(1_000)
    }
  }

  // 声がない間も無音を書き続けて、仮想マイクへの出力を途切れさせない
  private fun inject(track: AudioTrack, source: InputStream) {
    val buffer = ByteArray(SAMPLE_RATE / 50 * 2)
    val silence = ByteArray(SAMPLE_RATE / 100 * 2)
    var pending = 0
    try {
      while (active) {
        if (source.available() == 0) {
          if (track.write(silence, 0, silence.size) < 0) break
          continue
        }
        val read = source.read(buffer, pending, buffer.size - pending)
        if (read < 0) break
        // 16bit の途中で切れた分は次に回す
        val size = (pending + read) and 1.inv()
        if (track.write(buffer, 0, size) < 0) break
        pending = pending + read - size
        if (pending > 0) buffer[0] = buffer[size]
      }
    } catch (_: IOException) {} finally {
      runCatching { source.close() }
      track.release()
    }
  }

  // 他アプリが録音を始めても無音化されないように「仮想ソース」(FM_TUNER) を名乗り、入力元は内蔵マイクに固定する。
  // 仮想ソースは同時録音の順位付けから外れるので相手側も無音化されず、横取り対象にも含まれない。
  private fun createRecord(): AudioRecord {
    val format = format(AudioFormat.CHANNEL_IN_MONO)
    val minSize =
      AudioRecord.getMinBufferSize(SAMPLE_RATE, format.channelMask, format.encoding)
    // 公開 API の setAudioSource() は FM_TUNER を受け付けないので AudioAttributes で指定する
    val attributes = AudioAttributes.Builder()
    AudioAttributes.Builder::class
      .java
      .getMethod("setInternalCapturePreset", Int::class.javaPrimitiveType)
      .invoke(attributes, SOURCE_FM_TUNER)
    val builder = AudioRecord.Builder()
    AudioRecord.Builder::class
      .java
      .getMethod("setAudioAttributes", AudioAttributes::class.java)
      .invoke(builder, attributes.build())
    val record =
      builder
        .setContext(context)
        .setAudioFormat(format)
        .setBufferSizeInBytes(minSize * 2)
        .build()
    val builtinMic =
      context
        .getSystemService(AudioManager::class.java)
        .getDevices(AudioManager.GET_DEVICES_INPUTS)
        .firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_MIC }
    if (builtinMic == null || !record.setPreferredDevice(builtinMic)) {
      record.release()
      error("内蔵マイクを指定できません")
    }
    return record
  }

  private fun registerPolicy(): AudioTrack {
    val ruleClass = Class.forName("android.media.audiopolicy.AudioMixingRule")
    val ruleBuilderClass = Class.forName("android.media.audiopolicy.AudioMixingRule\$Builder")
    val mixClass = Class.forName("android.media.audiopolicy.AudioMix")
    val mixBuilderClass = Class.forName("android.media.audiopolicy.AudioMix\$Builder")
    val policyClass = Class.forName("android.media.audiopolicy.AudioPolicy")
    val policyBuilderClass = Class.forName("android.media.audiopolicy.AudioPolicy\$Builder")

    val ruleBuilder = ruleBuilderClass.getConstructor().newInstance()
    val addRule =
      ruleBuilderClass.getMethod("addRule", AudioAttributes::class.java, Int::class.javaPrimitiveType)
    val setCapturePreset =
      AudioAttributes.Builder::class.java
        .getMethod("setCapturePreset", Int::class.javaPrimitiveType)
    for (source in TARGET_SOURCES) {
      val attributes = AudioAttributes.Builder()
      setCapturePreset.invoke(attributes, source)
      addRule.invoke(ruleBuilder, attributes.build(), RULE_MATCH_ATTRIBUTE_CAPTURE_PRESET)
    }
    val rule = ruleBuilderClass.getMethod("build").invoke(ruleBuilder)

    val mixBuilder = mixBuilderClass.getConstructor(ruleClass).newInstance(rule)
    mixBuilderClass
      .getMethod("setFormat", AudioFormat::class.java)
      .invoke(mixBuilder, format(AudioFormat.CHANNEL_OUT_MONO))
    mixBuilderClass
      .getMethod("setRouteFlags", Int::class.javaPrimitiveType)
      .invoke(mixBuilder, ROUTE_FLAG_LOOP_BACK)
    val mix = mixBuilderClass.getMethod("build").invoke(mixBuilder)

    val policyBuilder = policyBuilderClass.getConstructor(Context::class.java).newInstance(context)
    policyBuilderClass.getMethod("addMix", mixClass).invoke(policyBuilder, mix)
    val newPolicy = policyBuilderClass.getMethod("build").invoke(policyBuilder)

    val register = AudioManager::class.java.getDeclaredMethod("registerAudioPolicyStatic", policyClass)
    register.isAccessible = true
    val result = register.invoke(null, newPolicy) as Int
    check(result == 0) { "AudioPolicy を登録できません ($result)" }
    policy = newPolicy

    val address = mixClass.getMethod("getRegistration").invoke(mix) as String
    return createInjectionTrack(address)
  }

  // AudioPolicy.createAudioTrackSource() と同じ属性の AudioTrack を作る。
  // あちらはアプリのパッケージ名を名乗り shell の UID と食い違うため、Context を指定して自作する。
  private fun createInjectionTrack(address: String): AudioTrack {
    val attributes = AudioAttributes.Builder().setUsage(USAGE_VIRTUAL_SOURCE)
    AudioAttributes.Builder::class
      .java
      .getMethod("addTag", String::class.java)
      .invoke(attributes, "addr=$address")
    val format = format(AudioFormat.CHANNEL_OUT_MONO)
    val minSize =
      AudioTrack.getMinBufferSize(SAMPLE_RATE, format.channelMask, format.encoding)
    return AudioTrack.Builder()
      .setContext(context)
      .setAudioAttributes(attributes.build())
      .setAudioFormat(format)
      .setBufferSizeInBytes(minSize)
      .build()
  }

  @Synchronized
  private fun unregisterPolicy() {
    val current = policy ?: return
    policy = null
    val unregister =
      AudioManager::class
        .java
        .getDeclaredMethod(
          "unregisterAudioPolicyAsyncStatic",
          Class.forName("android.media.audiopolicy.AudioPolicy"),
        )
    unregister.isAccessible = true
    unregister.invoke(null, current)
  }

  private fun format(channelMask: Int) =
    AudioFormat.Builder()
      .setSampleRate(SAMPLE_RATE)
      .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
      .setChannelMask(channelMask)
      .build()

  private companion object {
    const val RULE_MATCH_ATTRIBUTE_CAPTURE_PRESET = 0x2
    const val ROUTE_FLAG_LOOP_BACK = 0x2
    const val USAGE_VIRTUAL_SOURCE = 15
    const val SOURCE_FM_TUNER = 1998
    val TARGET_SOURCES =
      intArrayOf(
        AudioSource.DEFAULT,
        AudioSource.MIC,
        AudioSource.CAMCORDER,
        AudioSource.VOICE_RECOGNITION,
        AudioSource.VOICE_COMMUNICATION,
      )
  }
}
