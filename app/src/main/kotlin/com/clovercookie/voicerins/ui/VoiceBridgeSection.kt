package com.clovercookie.voicerins.ui

import android.Manifest
import android.content.Intent
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.RequiresApi
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.net.toUri
import androidx.lifecycle.compose.LifecycleResumeEffect
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.clovercookie.voicerins.bridge.BridgePhase
import com.clovercookie.voicerins.bridge.VoiceBridgeService
import com.clovercookie.voicerins.rvc.PitchMethod

private val BlockOptions = listOf(100, 200, 300, 400, 500, 600, 800, 1200)

/** マイクの声を選んだモデルの声に変換して仮想マイクに流す操作。 */
@RequiresApi(34)
@Composable
fun VoiceBridgeSection(shizukuReady: Boolean, onStarted: () -> Unit) {
  val context = LocalContext.current
  // 「変換」タブと同じ ViewModel で声の選択を共有する
  val rvc: RvcViewModel = viewModel()
  val rvcState by rvc.uiState.collectAsStateWithLifecycle()
  val state by VoiceBridgeService.state.collectAsStateWithLifecycle()
  var semitones by rememberSaveable { mutableIntStateOf(0) }
  var pitch by rememberSaveable { mutableStateOf(PitchMethod.FCPE) }
  var blockMs by rememberSaveable { mutableIntStateOf(VoiceBridgeService.DEFAULT_BLOCK_MS) }

  var canOverlay by remember { mutableStateOf(Settings.canDrawOverlays(context)) }
  // 設定画面で許可を変えて戻ってきた場合に備える
  LifecycleResumeEffect(context) {
    canOverlay = Settings.canDrawOverlays(context)
    onPauseOrDispose {}
  }

  // 通知の許可は、断られても変換は動く (通知が出ないだけ)
  val notificationPermission =
    rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
      VoiceBridgeService.start(context, semitones, pitch, blockMs)
      onStarted()
    }

  Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
    Text("声を変換して流す", style = MaterialTheme.typography.titleLarge)
    Text("話した声を少し遅れて仮想マイクに流します。Hexagon が使えない端末では、黙るまで待ってから流します。")
    VoiceChips(rvcState.voices, rvcState.voice, enabled = !state.active, onSelect = rvc::selectVoice)
    PitchSlider(semitones, enabled = !state.active, onChange = { semitones = it })
    PitchMethodChips(pitch, enabled = !state.active, onSelect = { pitch = it })
    Text("区切りの長さ (短いほど遅れが減りますが、途切れやすくなります)")
    Row(
      modifier = Modifier.horizontalScroll(rememberScrollState()),
      horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      for (option in BlockOptions) {
        FilterChip(
          selected = option == blockMs,
          onClick = { blockMs = option },
          enabled = !state.active,
          label = { Text("%.1f秒".format(option / 1000f)) },
        )
      }
    }
    Button(
      onClick = {
        if (state.active) {
          VoiceBridgeService.stop(context)
        } else {
          notificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
      },
      enabled = state.active || shizukuReady,
    ) {
      Text(if (state.active) "変換を停止" else "変換を開始")
    }
    if (!canOverlay) {
      Text("画面に浮かぶ切り替えボタンを出すには「他のアプリの上に重ねて表示」の許可が必要です。")
      OutlinedButton(
        onClick = {
          context.startActivity(
            Intent(
              Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
              "package:${context.packageName}".toUri(),
            )
          )
        }
      ) {
        Text("許可の設定を開く")
      }
    }
    if (state.active) {
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        for (raw in listOf(false, true)) {
          FilterChip(
            selected = state.raw == raw,
            onClick = { if (state.raw != raw) VoiceBridgeService.toggleRaw() },
            label = { Text(if (raw) "そのまま (生声)" else "RVC で変換") },
          )
        }
      }
    }
    when (state.phase) {
      BridgePhase.STOPPED -> {}
      BridgePhase.STARTING -> {
        LinearProgressIndicator(Modifier.fillMaxWidth())
        Text("モデルを読み込み中…")
      }
      BridgePhase.LISTENING -> {
        if (state.raw) {
          Text("そのままの声を流しています")
        } else if (state.converting) {
          LinearProgressIndicator(Modifier.fillMaxWidth())
          Text("変換中… (${state.engine})")
        } else {
          Text("話しかけてください (${state.engine})")
        }
        if (state.count > 0 && !state.raw) {
          Text(
            if (state.streaming) {
              "遅れ: 約%.1f秒 (%.1f秒ごとに %.2f秒で変換)"
                .format(
                  state.lastSpeechSeconds + state.lastConvertSeconds,
                  state.lastSpeechSeconds,
                  state.lastConvertSeconds,
                )
            } else {
              "直近: %.1f秒の声を %.1f秒で変換"
                .format(state.lastSpeechSeconds, state.lastConvertSeconds)
            }
          )
        }
      }
    }
    if (state.message.isNotEmpty()) Text(state.message, color = MaterialTheme.colorScheme.error)
  }
}
