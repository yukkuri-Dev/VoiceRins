package com.clovercookie.voicerins.ui

import android.content.ComponentName
import android.content.ServiceConnection
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.os.IBinder
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.clovercookie.voicerins.IShellService
import com.clovercookie.voicerins.audio.VoiceEffect
import com.clovercookie.voicerins.audio.runRecordingTest
import com.clovercookie.voicerins.bridge.VoiceBridgeService
import com.clovercookie.voicerins.shizuku.shellServiceArgs
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import rikka.shizuku.Shizuku

enum class ShizukuStatus {
  NOT_RUNNING,
  UNSUPPORTED,
  PERMISSION_REQUIRED,
  PERMISSION_DENIED,
  CONNECTING,
  READY,
}

data class ShizukuUiState(
  val status: ShizukuStatus = ShizukuStatus.NOT_RUNNING,
  val serverUid: Int? = null,
  val running: Boolean = false,
  val output: String = "",
  val effect: VoiceEffect = VoiceEffect.NONE,
  val micRunning: Boolean = false,
  val micError: String = "",
  val testing: Boolean = false,
  val testResult: String = "",
)

class ShizukuViewModel : ViewModel() {

  private val _uiState = MutableStateFlow(ShizukuUiState())
  val uiState = _uiState.asStateFlow()

  private var service: IShellService? = null
  private var bound = false

  private val serviceArgs = shellServiceArgs()

  private val connection =
    object : ServiceConnection {
      override fun onServiceConnected(name: ComponentName, binder: IBinder) {
        if (!binder.pingBinder()) return
        service = IShellService.Stub.asInterface(binder)
        val micRunning = runCatching { service?.isMicRunning }.getOrNull() == true
        _uiState.update { it.copy(status = ShizukuStatus.READY, micRunning = micRunning) }
      }

      override fun onServiceDisconnected(name: ComponentName) {
        service = null
        bound = false
        refresh()
      }
    }

  private val binderReceivedListener = Shizuku.OnBinderReceivedListener { refresh() }

  private val binderDeadListener =
    Shizuku.OnBinderDeadListener {
      service = null
      bound = false
      refresh()
    }

  private val permissionResultListener =
    Shizuku.OnRequestPermissionResultListener { _, _ -> refresh() }

  init {
    Shizuku.addBinderReceivedListenerSticky(binderReceivedListener)
    Shizuku.addBinderDeadListener(binderDeadListener)
    Shizuku.addRequestPermissionResultListener(permissionResultListener)
  }

  /** 現在の状態を確認し、権限があれば UserService に接続する。 */
  fun refresh() {
    val status =
      when {
        !Shizuku.pingBinder() -> ShizukuStatus.NOT_RUNNING
        Shizuku.isPreV11() || Shizuku.getVersion() < 13 -> ShizukuStatus.UNSUPPORTED
        Shizuku.checkSelfPermission() == PackageManager.PERMISSION_GRANTED ->
          if (service != null) ShizukuStatus.READY else ShizukuStatus.CONNECTING
        // true は「今後表示しない」で拒否されたことを表す
        Shizuku.shouldShowRequestPermissionRationale() -> ShizukuStatus.PERMISSION_DENIED
        else -> ShizukuStatus.PERMISSION_REQUIRED
      }
    val uid = if (status == ShizukuStatus.NOT_RUNNING) null else Shizuku.getUid()
    _uiState.update {
      it.copy(
        status = status,
        serverUid = uid,
        micRunning = it.micRunning && status == ShizukuStatus.READY,
      )
    }

    if (status == ShizukuStatus.CONNECTING && !bound) {
      bound = true
      Shizuku.bindUserService(serviceArgs, connection)
    }
  }

  fun requestPermission() {
    if (Shizuku.pingBinder()) Shizuku.requestPermission(PERMISSION_REQUEST_CODE)
  }

  fun execute(command: String) {
    val target = service ?: return
    if (command.isBlank() || _uiState.value.running) return
    _uiState.update { it.copy(running = true) }
    viewModelScope.launch {
      val output =
        withContext(Dispatchers.IO) {
          runCatching { target.exec(command) }.getOrElse { "エラー: $it" }
        }
      _uiState.update { it.copy(running = false, output = output) }
    }
  }

  fun onBridgeStarted() {
    _uiState.update { it.copy(micRunning = false, micError = "") }
  }

  fun selectEffect(effect: VoiceEffect) {
    _uiState.update { it.copy(effect = effect) }
    runCatching { service?.setEffect(effect.ordinal) }
  }

  fun toggleMic() {
    val target = service ?: return
    val start = !_uiState.value.micRunning
    viewModelScope.launch {
      val error =
        withContext(Dispatchers.IO) {
          runCatching {
              if (start) target.startMic(_uiState.value.effect.ordinal)
              else "".also { target.stopMic() }
            }
            .getOrElse { it.toString() }
        }
      _uiState.update { it.copy(micRunning = start && error.isEmpty(), micError = error) }
    }
  }

  /** このアプリを「普通の録音アプリ」として 3 秒録音し、再生する。 */
  @SuppressLint("MissingPermission")
  fun testRecording() {
    if (_uiState.value.testing) return
    _uiState.update { it.copy(testing = true, testResult = "") }
    viewModelScope.launch {
      val result =
        withContext(Dispatchers.IO) {
          runCatching { runRecordingTest() }.getOrElse { "エラー: $it" }
        }
      _uiState.update { it.copy(testing = false, testResult = result) }
    }
  }

  override fun onCleared() {
    Shizuku.removeBinderReceivedListener(binderReceivedListener)
    Shizuku.removeBinderDeadListener(binderDeadListener)
    Shizuku.removeRequestPermissionResultListener(permissionResultListener)
    if (bound && Shizuku.pingBinder()) {
      // 仮想マイクの動作中はサービスを残す
      val inUse = _uiState.value.micRunning || VoiceBridgeService.state.value.active
      Shizuku.unbindUserService(serviceArgs, connection, !inUse)
    }
  }

  private companion object {
    const val PERMISSION_REQUEST_CODE = 1
  }
}
