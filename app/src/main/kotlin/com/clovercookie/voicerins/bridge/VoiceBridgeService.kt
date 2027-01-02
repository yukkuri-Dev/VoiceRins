package com.clovercookie.voicerins.bridge

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.os.ParcelFileDescriptor
import android.os.SystemClock
import android.util.Log
import androidx.annotation.RequiresApi
import com.clovercookie.voicerins.IShellService
import com.clovercookie.voicerins.MainActivity
import com.clovercookie.voicerins.audio.SAMPLE_RATE
import com.clovercookie.voicerins.audio.WavWriter
import com.clovercookie.voicerins.audio.readWav
import com.clovercookie.voicerins.rvc.ModelStore
import com.clovercookie.voicerins.rvc.PitchMethod
import com.clovercookie.voicerins.rvc.RvcEngine
import com.clovercookie.voicerins.rvc.RvcServer
import com.clovercookie.voicerins.shizuku.shellServiceArgs
import java.io.DataInputStream
import java.io.EOFException
import java.io.File
import java.io.IOException
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CopyOnWriteArrayList
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeout
import rikka.shizuku.Shizuku

/** 仮想マイクに流す音。[raw] が今の切り替えと合わないものは捨てる。 */
private class Chunk(val samples: ShortArray, val raw: Boolean)

/** 常駐エンジン 1 台と、その受け渡しに使うファイル。 */
private class Slot(var server: RvcServer, val source: File, val target: File)

private class Converted(val samples: ShortArray, val window: Window, val seconds: Float)

enum class BridgePhase {
  STOPPED,
  STARTING,
  LISTENING,
}

data class BridgeState(
  val phase: BridgePhase = BridgePhase.STOPPED,
  val message: String = "",
  val engine: String = "",
  val converting: Boolean = false,
  val count: Int = 0,
  // Hexagon なら一定の長さで流し続け、CPU は追いつかないので発話ごとに変換する
  val streaming: Boolean = false,
  // true なら変換せず、そのままの声を流す
  val raw: Boolean = false,
  val lastSpeechSeconds: Float = 0f,
  val lastConvertSeconds: Float = 0f,
) {
  val active: Boolean
    get() = phase != BridgePhase.STOPPED
}

/**
 * 実マイク → RVC で変換 → 仮想マイク、の流れを回すフォアグラウンドサービス。
 * 録音と差し込みは shell 権限の UserService が、変換はこのアプリのプロセスが受け持つ。
 */
@RequiresApi(34)
class VoiceBridgeService : Service() {
  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private var job: Job? = null
  private val servers = CopyOnWriteArrayList<RvcServer>()
  @Volatile private var shell: IShellService? = null
  // そのままの声を流した後は、前の変換結果とつなげない
  @Volatile private var interrupted = false
  private val overlay by lazy { VoiceOverlay(this, ::toggleRaw) }

  override fun onCreate() {
    super.onCreate()
    scope.launch(Dispatchers.Main) {
      state.collect { if (it.phase == BridgePhase.LISTENING) overlay.show(it.raw) else overlay.hide() }
    }
  }

  override fun onBind(intent: Intent?): IBinder? = null

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    if (intent?.action == ACTION_TOGGLE) {
      toggleRaw()
      return START_NOT_STICKY
    }
    if (intent == null || intent.action == ACTION_STOP) {
      shutdown("")
      return START_NOT_STICKY
    }
    startForeground(NOTIFICATION_ID, notification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
    if (job?.isActive == true) return START_NOT_STICKY
    val semitones = intent.getIntExtra(EXTRA_SEMITONES, 0)
    val blockMs = intent.getIntExtra(EXTRA_BLOCK_MS, DEFAULT_BLOCK_MS)
    val pitch =
      PitchMethod.entries.find { it.id == intent.getStringExtra(EXTRA_PITCH) } ?: PitchMethod.FCPE
    _state.value = BridgeState(phase = BridgePhase.STARTING)
    job =
      scope.launch {
        val error =
          try {
            run(semitones, pitch, blockMs)
            "仮想マイクが停止しました"
          } catch (e: Exception) {
            if (!isActive) return@launch
            Log.w(TAG, "声の変換を続けられない", e)
            e.message ?: e.toString()
          }
        shutdown(error)
      }
    return START_NOT_STICKY
  }

  private suspend fun run(semitones: Int, pitch: PitchMethod, blockMs: Int) = coroutineScope {
    val models = ModelStore(File(filesDir, "models"))
    if (!models.isBaseReady) throw IOException("先に「変換」タブでモデルをダウンロードしてください")
    if (!models.isReady) throw IOException("先に「変換」タブで声のモデルを追加してください")
    val engine = RvcEngine(applicationContext, models)
    var npu = engine.isNpuSupported

    fun startEngine(): RvcServer {
      val started = engine.startServer(semitones, pitch, npu)
      servers += started
      started.awaitReady()
      _state.update { it.copy(engine = if (npu) "Hexagon" else "CPU") }
      return started
    }

    var converter =
      try {
        startEngine()
      } catch (e: IOException) {
        if (!npu || !isActive) throw e
        Log.w(TAG, "Hexagon で起動できないので CPU を使う", e)
        npu = false
        startEngine()
      }

    val block = blockMs * (SAMPLE_RATE / 1000)
    val warmUp = File(cacheDir, "bridge-warmup.wav")
    val warmUpOut = File(cacheDir, "bridge-warmup-out.wav")
    if (npu) {
      // 最初の 1 回は時間がかかるので、話し始める前に済ませておく。ここで失敗したら CPU を使う
      // 実際に変換する長さに合わせる
      val silence = ShortArray(SlidingWindow(block).size)
      WavWriter(warmUp, SAMPLE_RATE).use { it.write(silence, silence.size) }
      try {
        converter.convert(warmUp, warmUpOut)
      } catch (e: IOException) {
        if (!isActive) throw e
        Log.w(TAG, "Hexagon で変換できないので CPU を使う", e)
        converter.close()
        npu = false
        converter = startEngine()
      }
    }
    val streaming = npu
    fun slot(index: Int, server: RvcServer) =
      Slot(server, File(cacheDir, "bridge-in-$index.wav"), File(cacheDir, "bridge-out-$index.wav"))
    // 普段は 1 台で変換し、区切りに追いつけないときだけ 2 台目を足して交互に変換する
    val free = Channel<Slot>(2)
    free.send(slot(0, converter))

    val (captured, injection) = openBridge()
    _state.update { it.copy(phase = BridgePhase.LISTENING, streaming = streaming) }

    // 変換が追いつかないときは古いものから捨てて、遅れが溜まらないようにする
    val windows = Channel<Window>(if (streaming) 1 else 3, BufferOverflow.DROP_OLDEST)
    val output = Channel<Chunk>(10, BufferOverflow.DROP_OLDEST)
    launch {
      if (streaming) {
        val sliding = SlidingWindow(block)
        listen(captured, windows, output) { sliding.push(it) }
      } else {
        val detector = UtteranceDetector()
        listen(captured, windows, output) { frame -> detector.push(frame)?.let { Window(it, true) } }
      }
    }
    launch { play(injection, output) }

    fun convert(slot: Slot, window: Window): Converted {
      val started = SystemClock.elapsedRealtime()
      WavWriter(slot.source, SAMPLE_RATE).use { it.write(window.samples, window.samples.size) }
      try {
        slot.server.convert(slot.source, slot.target)
      } catch (e: IOException) {
        // 流し続けている途中では、遅い CPU には切り替えられない
        if (streaming || !npu || !isActive) throw e
        Log.w(TAG, "Hexagon で変換できないので CPU に切り替える", e)
        slot.server.close()
        npu = false
        slot.server = startEngine()
        slot.server.convert(slot.source, slot.target)
      }
      val wav = readWav(slot.target)
      if (wav.sampleRate != SAMPLE_RATE) throw IOException("想定外の出力形式です (${wav.sampleRate}Hz)")
      return Converted(wav.samples, window, (SystemClock.elapsedRealtime() - started) / 1000f)
    }

    // 話した順に並べる。null は声の切れ目
    val results = Channel<Deferred<Converted>?>(Channel.UNLIMITED)
    launch {
      // 空いたエンジンを先に確保して、待つ間に古くなった区間は捨てられるようにする
      var slot = free.receive()
      for (window in windows) {
        if (interrupted || !window.voiced) {
          interrupted = false
          results.send(null)
        }
        if (!window.voiced || state.value.raw) {
          // しきい値に届かず捨てた小さな音
          if (!window.voiced && window.level > window.threshold / 2) {
            Log.i(TAG, "無音扱い: 音量 ${window.level} しきい値 ${window.threshold}")
          }
          continue
        }
        _state.update { it.copy(converting = true) }
        val current = slot
        results.send(
          async {
            val converted = convert(current, window)
            free.send(current)
            converted
          }
        )
        slot = free.receive()
      }
      results.close()
    }

    val stitcher = Stitcher(block)
    val pace = ConversionPace(blockMs / 1000f)
    for (result in results) {
      if (result == null) {
        stitcher.reset()
        continue
      }
      val converted = result.await()
      if (streaming && pace.isBehind(converted.seconds)) {
        Log.i(TAG, "変換が区切りに追いつかないので 2 台目のエンジンを起動する")
        launch {
          var second: RvcServer? = null
          try {
            second = startEngine()
            second.convert(warmUp, warmUpOut)
            free.send(slot(1, second))
          } catch (e: IOException) {
            second?.let {
              it.close()
              servers.remove(it)
            }
            if (!isActive) throw e
            Log.w(TAG, "2 台目のエンジンを使えないので 1 台で変換する", e)
          }
        }
      }
      val samples = converted.samples
      output.send(Chunk(if (streaming) stitcher.stitch(samples) else samples, raw = false))
      val window = converted.window
      val seconds = (if (streaming) block else window.samples.size).toFloat() / SAMPLE_RATE
      Log.i(
        TAG,
        "%.1f秒分を %.2f秒で変換 (音量 %d しきい値 %d)"
          .format(seconds, converted.seconds, window.level, window.threshold),
      )
      _state.update {
        it.copy(
          converting = false,
          count = it.count + 1,
          lastSpeechSeconds = seconds,
          lastConvertSeconds = converted.seconds,
        )
      }
    }
    output.close()
  }

  /** UserService に接続して、(録った音の読み口, 流す音の書き口) を返す。 */
  private suspend fun openBridge(): Pair<DataInputStream, OutputStream> {
    val service = connectShell()
    val (captureRead, captureWrite) = ParcelFileDescriptor.createPipe()
    val (injectRead, injectWrite) = ParcelFileDescriptor.createPipe()
    // 相手に渡した側は、こちらでは閉じないと終端が伝わらない
    val error = captureWrite.use { micOut -> injectRead.use { service.startBridge(micOut, it) } }
    if (error.isNotEmpty()) {
      captureRead.close()
      injectWrite.close()
      throw IOException(error)
    }
    shell = service
    return DataInputStream(ParcelFileDescriptor.AutoCloseInputStream(captureRead)) to
      ParcelFileDescriptor.AutoCloseOutputStream(injectWrite)
  }

  private suspend fun connectShell(): IShellService {
    if (!Shizuku.pingBinder()) throw IOException("Shizuku が起動していません")
    val binder = CompletableDeferred<IShellService>()
    connected = binder
    Shizuku.bindUserService(shellServiceArgs(), connection)
    return withTimeout(10_000) { binder.await() }
  }










  private fun listen(
    captured: DataInputStream,
    windows: Channel<Window>,
    output: Channel<Chunk>,
    segment: (ShortArray) -> Window?,
  ) {
    val bytes = ByteArray(UtteranceDetector.FRAME * 2)
    try {
      captured.use {
        while (true) {
          it.readFully(bytes)
          val frame = ShortArray(UtteranceDetector.FRAME)
          ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(frame)
          // そのままの声を流している間も、切り替えに備えて区切り位置は追い続ける
          val window = segment(frame)
          if (state.value.raw) {
            interrupted = true
            output.trySend(Chunk(frame, raw = true))
          } else {
            window?.let(windows::trySend)
          }
        }
      }
    } catch (_: EOFException) {
      // shell 側が止めた
    } finally {
      windows.close()
    }
  }

  private suspend fun play(injection: OutputStream, output: Channel<Chunk>) {
    // 実時間より先に書き込みすぎると、切り替えた後もパイプに残った音が流れて遅れが消えない
    var playedUntil = 0L
    injection.use {
      for (chunk in output) {
        var offset = 0
        while (offset < chunk.samples.size && chunk.raw == state.value.raw) {
          val count = minOf(UtteranceDetector.FRAME, chunk.samples.size - offset)
          val now = System.nanoTime()
          playedUntil = maxOf(playedUntil, now)
          delay((playedUntil - now - PLAY_LEAD_NANOS).coerceAtLeast(0) / 1_000_000)
          val bytes = ByteBuffer.allocate(count * 2).order(ByteOrder.LITTLE_ENDIAN)
          bytes.asShortBuffer().put(chunk.samples, offset, count)
          it.write(bytes.array())
          offset += count
          playedUntil += count * 1_000_000_000L / SAMPLE_RATE
        }
      }
    }
  }

  private fun shutdown(message: String) {
    job?.cancel()
    job = null
    // 実マイクに戻してから、エンジンを止める
    runCatching { shell?.stopMic() }
    shell = null
    servers.forEach { it.close() }
    servers.clear()
    _state.value = BridgeState(message = message)
    stopForeground(STOP_FOREGROUND_REMOVE)
    stopSelf()
  }

  override fun onDestroy() {
    if (job != null) shutdown("")
    overlay.hide()
    scope.cancel()
  }

  private fun notification(): Notification {
    val manager = getSystemService(NotificationManager::class.java)
    manager.createNotificationChannel(
      NotificationChannel(CHANNEL_ID, "声の変換", NotificationManager.IMPORTANCE_LOW)
    )
    val open =
      PendingIntent.getActivity(
        this,
        0,
        Intent(this, MainActivity::class.java),
        PendingIntent.FLAG_IMMUTABLE,
      )
    val stop =
      PendingIntent.getService(this, 1, stopIntent(this), PendingIntent.FLAG_IMMUTABLE)
    val toggle =
      PendingIntent.getService(
        this,
        2,
        Intent(this, VoiceBridgeService::class.java).setAction(ACTION_TOGGLE),
        PendingIntent.FLAG_IMMUTABLE,
      )
    return Notification.Builder(this, CHANNEL_ID)
      .setSmallIcon(android.R.drawable.ic_btn_speak_now)
      .setContentTitle("仮想マイクに声を流しています")
      .setContentIntent(open)
      .addAction(Notification.Action.Builder(null, "変換の切り替え", toggle).build())
      .addAction(Notification.Action.Builder(null, "停止", stop).build())
      .setOngoing(true)
      .build()
  }

  companion object {
    private const val TAG = "VoiceBridge"
    private const val CHANNEL_ID = "bridge"
    private const val NOTIFICATION_ID = 1
    private const val ACTION_STOP = "com.clovercookie.voicerins.STOP_BRIDGE"
    private const val ACTION_TOGGLE = "com.clovercookie.voicerins.TOGGLE_RAW"
    private const val PLAY_LEAD_NANOS = 100_000_000L
    private const val EXTRA_SEMITONES = "semitones"
    private const val EXTRA_BLOCK_MS = "block_ms"
    private const val EXTRA_PITCH = "pitch"
    const val DEFAULT_BLOCK_MS = 400

    private val _state = MutableStateFlow(BridgeState())
    val state = _state.asStateFlow()

    // Shizuku は接続先の登録を覚えているので、サービスを作り直しても同じものを使う
    @Volatile private var connected: CompletableDeferred<IShellService>? = null
    private val connection =
      object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName, binder: IBinder) {
          if (binder.pingBinder()) connected?.complete(IShellService.Stub.asInterface(binder))
        }

        override fun onServiceDisconnected(name: ComponentName) {}
      }

    /** 変換した声と、そのままの声を切り替える。 */
    fun toggleRaw() {
      _state.update { if (it.active) it.copy(raw = !it.raw) else it }
    }

    fun start(context: Context, semitones: Int, pitch: PitchMethod, blockMs: Int) {
      context.startForegroundService(
        Intent(context, VoiceBridgeService::class.java)
          .putExtra(EXTRA_SEMITONES, semitones)
          .putExtra(EXTRA_BLOCK_MS, blockMs)
          .putExtra(EXTRA_PITCH, pitch.id)
      )
    }

    fun stop(context: Context) {
      context.startService(stopIntent(context))
    }

    private fun stopIntent(context: Context) =
      Intent(context, VoiceBridgeService::class.java).setAction(ACTION_STOP)
  }
}
