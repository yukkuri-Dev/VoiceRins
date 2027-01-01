package com.clovercookie.voicerins.ui

import android.annotation.SuppressLint
import android.app.Application
import android.media.MediaPlayer
import android.net.Uri
import android.provider.OpenableColumns
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.clovercookie.voicerins.audio.SAMPLE_RATE
import com.clovercookie.voicerins.audio.WavWriter
import com.clovercookie.voicerins.audio.decodeToWav
import com.clovercookie.voicerins.audio.recordWav
import com.clovercookie.voicerins.rvc.ModelStore
import com.clovercookie.voicerins.rvc.PitchMethod
import com.clovercookie.voicerins.rvc.RvcEngine
import java.io.File
import java.io.IOException
import kotlin.coroutines.cancellation.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class RvcStage {
  IDLE,
  DOWNLOADING,
  RECORDING,
  IMPORTING,
  ADDING_VOICE,
  CONVERTING,
}

data class RvcUiState(
  val supported: Boolean = true,
  val modelsReady: Boolean = false,
  val downloadedBytes: Long = 0,
  val downloadBytes: Long = 0,
  val stage: RvcStage = RvcStage.IDLE,
  val inputSeconds: Float = 0f,
  val outputSeconds: Float = 0f,
  val elapsedSeconds: Int = 0,
  val semitones: Int = 0,
  val pitchMethod: PitchMethod = PitchMethod.FCPE,
  val voices: List<String> = emptyList(),
  val voice: String = "",
  val npuSupported: Boolean = false,
  val useNpu: Boolean = false,
  // 直近の変換で Hexagon を使えたか
  val convertedOnNpu: Boolean = false,
  val message: String = "",
)

/** 録音かファイルから読み込んだ音声を、端末内で RVC 変換する。 */
class RvcViewModel(application: Application) : AndroidViewModel(application) {
  private val models = ModelStore(File(application.filesDir, "models"))
  private val engine = RvcEngine(application, models)
  private val input = File(application.filesDir, "input.wav")
  private val output = File(application.filesDir, "output.wav")

  private val _uiState =
    MutableStateFlow(
      RvcUiState(
        supported = engine.isSupported,
        modelsReady = models.isBaseReady,
        downloadBytes = models.downloadBytes,
        npuSupported = engine.isNpuSupported,
        useNpu = engine.isNpuSupported,
        voices = models.voices,
        voice = models.selectedVoice,
      )
    )
  val uiState = _uiState.asStateFlow()

  private var job: Job? = null
  private var player: MediaPlayer? = null
  @Volatile private var recording = false

  fun setSemitones(value: Int) = _uiState.update { it.copy(semitones = value) }

  fun setPitchMethod(value: PitchMethod) = _uiState.update { it.copy(pitchMethod = value) }

  fun setUseNpu(value: Boolean) = _uiState.update { it.copy(useNpu = value) }

  fun selectVoice(name: String) {
    models.select(name)
    refreshVoices()
  }

  fun deleteVoice(name: String) {
    models.delete(name)
    refreshVoices()
  }

  /** 声のモデルを追加する。短い無音を試しに変換して、読めないモデルは残さない。 */
  @SuppressLint("NewApi") // supported が false の端末ではボタンを押せない
  fun addVoice(uri: Uri) = runStage(RvcStage.ADDING_VOICE) {
    val resolver = getApplication<Application>().contentResolver
    val fileName =
      withContext(Dispatchers.IO) {
        resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
          if (it.moveToFirst()) it.getString(0) else null
        }
      } ?: "voice"
    val previous = models.selectedVoice
    val name =
      models.importVoice(fileName) {
        resolver.openInputStream(uri) ?: throw IOException("ファイルを開けません")
      }
    val probeIn = File(getApplication<Application>().cacheDir, "probe-in.wav")
    val probeOut = File(getApplication<Application>().cacheDir, "probe-out.wav")
    var accepted = false
    try {
      withContext(Dispatchers.IO) {
        val silence = ShortArray(SAMPLE_RATE)
        WavWriter(probeIn, SAMPLE_RATE).use { it.write(silence, silence.size) }
      }
      models.select(name)
      engine.convert(probeIn, probeOut, 0, PitchMethod.FCPE, _uiState.value.useNpu)
      accepted = true
      _uiState.update { it.copy(message = "「$name」を追加しました") }
    } catch (e: IOException) {
      throw IOException("このモデルは使えません: ${e.message}", e)
    } finally {
      // 失敗や中止では元の声に戻す
      if (!accepted) {
        models.delete(name)
        models.select(previous)
      }
      refreshVoices()
    }
  }

  private fun refreshVoices() =
    _uiState.update { it.copy(voices = models.voices, voice = models.selectedVoice) }

  fun download() = runStage(RvcStage.DOWNLOADING) {
    models.download { bytes -> _uiState.update { it.copy(downloadedBytes = bytes) } }
    _uiState.update { it.copy(modelsReady = models.isBaseReady) }
  }

  @SuppressLint("MissingPermission") // 画面側で RECORD_AUDIO を取得してから呼ぶ
  fun startRecording() = runStage(RvcStage.RECORDING) {
    stopPlayback()
    recording = true
    resetAudio()
    val seconds =
      withContext(Dispatchers.IO) { recordWav(input, MAX_INPUT_SECONDS) { recording } }
    _uiState.update { it.copy(inputSeconds = seconds) }
  }

  fun stopRecording() {
    recording = false
  }

  fun importAudio(uri: Uri) = runStage(RvcStage.IMPORTING) {
    stopPlayback()
    resetAudio()
    val seconds =
      withContext(Dispatchers.IO) {
        decodeToWav(getApplication(), uri, input, MAX_INPUT_SECONDS)
      }
    _uiState.update { it.copy(inputSeconds = seconds) }
  }

  @SuppressLint("NewApi") // supported が false の端末ではボタンを押せない
  fun convert() = runStage(RvcStage.CONVERTING) {
    stopPlayback()
    _uiState.update { it.copy(outputSeconds = 0f, elapsedSeconds = 0) }
    val timer =
      viewModelScope.launch {
        while (true) {
          delay(1_000)
          _uiState.update { it.copy(elapsedSeconds = it.elapsedSeconds + 1) }
        }
      }
    val useNpu = _uiState.value.useNpu
    val onNpu =
      try {
        engine.convert(
          input,
          output,
          _uiState.value.semitones,
          _uiState.value.pitchMethod,
          useNpu,
        )
      } finally {
        timer.cancel()
      }
    _uiState.update {
      it.copy(
        outputSeconds = it.inputSeconds,
        convertedOnNpu = onNpu,
        message = if (useNpu && !onNpu) "Hexagon で変換できなかったため、CPU で変換しました" else "",
      )
    }
    play(output)
  }

  fun cancel() {
    job?.cancel()
  }

  fun playInput() = play(input)

  fun playOutput() = play(output)

  fun save(uri: Uri) {
    viewModelScope.launch {
      val message =
        withContext(Dispatchers.IO) {
          runCatching {
              val stream =
                getApplication<Application>().contentResolver.openOutputStream(uri, "wt")
                  ?: throw IOException("保存先を開けません")
              stream.use { target -> output.inputStream().use { it.copyTo(target) } }
              "保存しました"
            }
            .getOrElse { "保存できませんでした: ${it.message}" }
        }
      _uiState.update { it.copy(message = message) }
    }
  }

  private fun resetAudio() {
    input.delete()
    output.delete()
    _uiState.update { it.copy(inputSeconds = 0f, outputSeconds = 0f) }
  }

  private fun runStage(stage: RvcStage, block: suspend () -> Unit) {
    if (_uiState.value.stage != RvcStage.IDLE) return
    _uiState.update { it.copy(stage = stage, message = "") }
    job =
      viewModelScope.launch {
        try {
          block()
        } catch (e: CancellationException) {
          throw e
        } catch (e: Exception) {
          _uiState.update { it.copy(message = e.message ?: e.toString()) }
        } finally {
          _uiState.update { it.copy(stage = RvcStage.IDLE) }
        }
      }
  }

  private fun play(file: File) {
    stopPlayback()
    if (!file.exists()) return
    player =
      runCatching {
          MediaPlayer().apply {
            setDataSource(file.path)
            prepare()
            start()
          }
        }
        .getOrNull()
  }

  private fun stopPlayback() {
    player?.release()
    player = null
  }

  override fun onCleared() {
    recording = false
    stopPlayback()
  }

  private companion object {
    // 長い入力は推論のメモリが足りなくなるので区切る
    const val MAX_INPUT_SECONDS = 30
  }
}
