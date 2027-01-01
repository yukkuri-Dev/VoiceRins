package com.clovercookie.voicerins.ui

import android.Manifest
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.LifecycleResumeEffect
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.clovercookie.voicerins.R
import com.clovercookie.voicerins.audio.VoiceEffect
import com.clovercookie.voicerins.bridge.VoiceBridgeService
import com.clovercookie.voicerins.ui.theme.VoiceRinsTheme

private val SampleCommands = listOf("id", "getprop ro.build.version.release", "pm list packages -3")

@Composable
fun ShizukuScreen(viewModel: ShizukuViewModel = viewModel()) {
  val uiState by viewModel.uiState.collectAsStateWithLifecycle()

  // Shizuku アプリ側で権限を変えて戻ってきた場合に備える
  LifecycleResumeEffect(viewModel) {
    viewModel.refresh()
    onPauseOrDispose {}
  }

  val audioPermission =
    rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
      if (granted) viewModel.testRecording()
    }

  ShizukuContent(
    uiState = uiState,
    onSelectEffect = viewModel::selectEffect,
    onToggleMic = viewModel::toggleMic,
    onTestRecording = { audioPermission.launch(Manifest.permission.RECORD_AUDIO) },
    onRequestPermission = viewModel::requestPermission,
    onExecute = viewModel::execute,
    onBridgeStarted = viewModel::onBridgeStarted,
  )
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ShizukuContent(
  uiState: ShizukuUiState,
  onSelectEffect: (VoiceEffect) -> Unit,
  onToggleMic: () -> Unit,
  onTestRecording: () -> Unit,
  onRequestPermission: () -> Unit,
  onExecute: (String) -> Unit,
  onBridgeStarted: () -> Unit,
) {
  var command by rememberSaveable { mutableStateOf(SampleCommands.first()) }

  Scaffold(topBar = { TopAppBar(title = { Text(stringResource(R.string.app_name)) }) }) { padding ->
    Column(
      modifier =
        Modifier.fillMaxSize()
          .padding(padding)
          .verticalScroll(rememberScrollState())
          .padding(16.dp),
      verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
      Text(uiState.status.message, style = MaterialTheme.typography.titleMedium)
      uiState.serverUid?.let { uid ->
        Text("サーバー UID: $uid (${if (uid == 0) "root" else "shell"})")
      }
      if (uiState.status == ShizukuStatus.PERMISSION_REQUIRED) {
        Button(onClick = onRequestPermission) { Text("権限をリクエスト") }
      }

      if (Build.VERSION.SDK_INT >= 34) {
        VoiceBridgeSection(
          shizukuReady = uiState.status == ShizukuStatus.READY,
          onStarted = onBridgeStarted,
        )
        HorizontalDivider()
      }

      Text("仮想マイク (簡易エフェクト)", style = MaterialTheme.typography.titleLarge)
      Row(
        modifier = Modifier.horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
      ) {
        VoiceEffect.entries.forEach { effect ->
          FilterChip(
            selected = effect == uiState.effect,
            onClick = { onSelectEffect(effect) },
            label = { Text(effect.label) },
          )
        }
      }
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        val bridge by VoiceBridgeService.state.collectAsStateWithLifecycle()
        Button(
          onClick = onToggleMic,
          enabled = uiState.status == ShizukuStatus.READY && !bridge.active,
        ) {
          Text(if (uiState.micRunning) "停止" else "開始")
        }
        OutlinedButton(onClick = onTestRecording, enabled = !uiState.testing) {
          Text(if (uiState.testing) "録音テスト中…" else "録音テスト")
        }
      }
      if (uiState.micError.isNotEmpty()) {
        Text(uiState.micError, color = MaterialTheme.colorScheme.error)
      }
      if (uiState.testResult.isNotEmpty()) Text(uiState.testResult)
      HorizontalDivider()

      OutlinedTextField(
        value = command,
        onValueChange = { command = it },
        label = { Text("コマンド") },
        modifier = Modifier.fillMaxWidth(),
      )
      Row(
        modifier = Modifier.horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
      ) {
        SampleCommands.forEach { sample ->
          AssistChip(onClick = { command = sample }, label = { Text(sample) })
        }
      }
      Button(
        onClick = { onExecute(command) },
        enabled = uiState.status == ShizukuStatus.READY && !uiState.running,
      ) {
        Text(if (uiState.running) "実行中…" else "実行")
      }
      SelectionContainer {
        Text(
          uiState.output,
          fontFamily = FontFamily.Monospace,
          style = MaterialTheme.typography.bodySmall,
        )
      }
    }
  }
}

private val ShizukuStatus.message: String
  get() =
    when (this) {
      ShizukuStatus.NOT_RUNNING -> "Shizuku が起動していません"
      ShizukuStatus.UNSUPPORTED -> "Shizuku を v11 以降に更新してください"
      ShizukuStatus.PERMISSION_REQUIRED -> "Shizuku の権限が必要です"
      ShizukuStatus.PERMISSION_DENIED -> "権限が拒否されています。Shizuku アプリから許可してください"
      ShizukuStatus.CONNECTING -> "UserService に接続中…"
      ShizukuStatus.READY -> "接続済み"
    }

@Preview(showBackground = true)
@Composable
private fun ShizukuContentPreview() {
  VoiceRinsTheme {
    ShizukuContent(
      uiState = ShizukuUiState(status = ShizukuStatus.READY, serverUid = 2000),
      onSelectEffect = {},
      onToggleMic = {},
      onTestRecording = {},
      onRequestPermission = {},
      onExecute = {},
      onBridgeStarted = {},
    )
  }
}
