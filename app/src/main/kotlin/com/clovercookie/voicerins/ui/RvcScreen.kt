package com.clovercookie.voicerins.ui

import android.Manifest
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
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.clovercookie.voicerins.rvc.PitchMethod
import com.clovercookie.voicerins.ui.theme.VoiceRinsTheme
import kotlin.math.roundToInt

private const val MAX_SEMITONES = 12

private data class RvcActions(
  val onDownload: () -> Unit = {},
  val onRecord: () -> Unit = {},
  val onStopRecording: () -> Unit = {},
  val onPickFile: () -> Unit = {},
  val onSelectSemitones: (Int) -> Unit = {},
  val onSelectPitchMethod: (PitchMethod) -> Unit = {},
  val onUseNpu: (Boolean) -> Unit = {},
  val onSelectVoice: (String) -> Unit = {},
  val onAddVoice: () -> Unit = {},
  val onDeleteVoice: (String) -> Unit = {},
  val onConvert: () -> Unit = {},
  val onCancel: () -> Unit = {},
  val onPlayInput: () -> Unit = {},
  val onPlayOutput: () -> Unit = {},
  val onSave: () -> Unit = {},
)

@Composable
fun RvcScreen(viewModel: RvcViewModel = viewModel()) {
  val uiState by viewModel.uiState.collectAsStateWithLifecycle()

  val audioPermission =
    rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
      if (granted) viewModel.startRecording()
    }
  val filePicker =
    rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
      if (uri != null) viewModel.importAudio(uri)
    }
  val voicePicker =
    rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
      if (uri != null) viewModel.addVoice(uri)
    }
  val fileSaver =
    rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("audio/wav")) { uri ->
      if (uri != null) viewModel.save(uri)
    }

  // ダウンロードや変換の途中で画面が消えて止められないようにする
  val view = LocalView.current
  DisposableEffect(uiState.stage) {
    view.keepScreenOn = uiState.stage != RvcStage.IDLE
    onDispose { view.keepScreenOn = false }
  }

  RvcContent(
    uiState = uiState,
    actions =
      RvcActions(
        onDownload = viewModel::download,
        onRecord = { audioPermission.launch(Manifest.permission.RECORD_AUDIO) },
        onStopRecording = viewModel::stopRecording,
        onPickFile = { filePicker.launch(arrayOf("audio/*")) },
        onSelectSemitones = viewModel::setSemitones,
        onSelectPitchMethod = viewModel::setPitchMethod,
        onUseNpu = viewModel::setUseNpu,
        onSelectVoice = viewModel::selectVoice,
        // .pth には決まった MIME タイプが無い
        onAddVoice = { voicePicker.launch(arrayOf("*/*")) },
        onDeleteVoice = viewModel::deleteVoice,
        onConvert = viewModel::convert,
        onCancel = viewModel::cancel,
        onPlayInput = viewModel::playInput,
        onPlayOutput = viewModel::playOutput,
        onSave = { fileSaver.launch("voicerins.wav") },
      ),
  )
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun RvcContent(uiState: RvcUiState, actions: RvcActions) {
  val idle = uiState.stage == RvcStage.IDLE

  Scaffold(topBar = { TopAppBar(title = { Text("声の変換 (RVC)") }) }) { padding ->
    Column(
      modifier =
        Modifier.fillMaxSize()
          .padding(padding)
          .verticalScroll(rememberScrollState())
          .padding(16.dp),
      verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
      if (!uiState.supported) {
        Text("この端末では使えません (Android 9 以降の arm64 が必要)")
        return@Column
      }
      if (!uiState.modelsReady) {
        DownloadSection(uiState, actions)
      } else {
        VoiceSection(uiState, actions)
        HorizontalDivider()

        Text("1. 音声を用意 (30秒まで)", style = MaterialTheme.typography.titleLarge)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          if (uiState.stage == RvcStage.RECORDING) {
            Button(onClick = actions.onStopRecording) { Text("録音を停止") }
          } else {
            Button(onClick = actions.onRecord, enabled = idle) { Text("録音") }
          }
          OutlinedButton(onClick = actions.onPickFile, enabled = idle) { Text("ファイルを選ぶ") }
        }
        if (uiState.stage == RvcStage.IMPORTING) LinearProgressIndicator(Modifier.fillMaxWidth())
        if (uiState.inputSeconds > 0) {
          OutlinedButton(onClick = actions.onPlayInput, enabled = idle) {
            Text("入力を再生 (%.1f秒)".format(uiState.inputSeconds))
          }
        }
        HorizontalDivider()

        Text("2. 変換", style = MaterialTheme.typography.titleLarge)
        PitchSlider(uiState.semitones, enabled = idle, onChange = actions.onSelectSemitones)
        PitchMethodChips(uiState.pitchMethod, enabled = idle, onSelect = actions.onSelectPitchMethod)
        if (uiState.npuSupported) {
          Row(
            modifier =
              Modifier.fillMaxWidth()
                .toggleable(
                  value = uiState.useNpu,
                  enabled = idle,
                  role = Role.Switch,
                  onValueChange = actions.onUseNpu,
                ),
            verticalAlignment = Alignment.CenterVertically,
          ) {
            Text("Hexagon (NPU) を使う", modifier = Modifier.weight(1f))
            Switch(checked = uiState.useNpu, onCheckedChange = null, enabled = idle)
          }
        }
        if (uiState.stage == RvcStage.CONVERTING) {
          LinearProgressIndicator(Modifier.fillMaxWidth())
          Text("変換中… ${uiState.elapsedSeconds}秒")
          OutlinedButton(onClick = actions.onCancel) { Text("中止") }
        } else {
          Button(onClick = actions.onConvert, enabled = idle && uiState.inputSeconds > 0 && uiState.voice.isNotEmpty()) {
            Text("変換")
          }
        }
        if (uiState.outputSeconds > 0) {
          val engine = if (uiState.convertedOnNpu) "Hexagon" else "CPU"
          Text("変換にかかった時間: ${uiState.elapsedSeconds}秒 ($engine)")
          Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = actions.onPlayOutput) { Text("結果を再生") }
            OutlinedButton(onClick = actions.onSave) { Text("保存") }
          }
        }
      }
      if (uiState.message.isNotEmpty()) Text(uiState.message)
    }
  }
}

@Composable
private fun VoiceSection(uiState: RvcUiState, actions: RvcActions) {
  val idle = uiState.stage == RvcStage.IDLE
  var confirmDelete by remember { mutableStateOf(false) }

  VoiceChips(uiState.voices, uiState.voice, enabled = idle, onSelect = actions.onSelectVoice)
  if (uiState.voices.isEmpty()) {
    Text("声のモデルがまだありません。追加してください")
  }
  Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
    OutlinedButton(onClick = actions.onAddVoice, enabled = idle) { Text("モデルを追加") }
    if (uiState.voice.isNotEmpty()) {
      TextButton(onClick = { confirmDelete = true }, enabled = idle) { Text("削除") }
    }
  }
  Text("RVC の .pth か、.pth を含む zip を選べます", style = MaterialTheme.typography.bodySmall)
  if (uiState.stage == RvcStage.ADDING_VOICE) {
    LinearProgressIndicator(Modifier.fillMaxWidth())
    Text("モデルを確認中…")
  }

  if (confirmDelete) {
    AlertDialog(
      onDismissRequest = { confirmDelete = false },
      title = { Text("「${uiState.voice}」を削除しますか？") },
      text = { Text("アプリに取り込んだコピーを削除します。元のファイルは残ります。") },
      confirmButton = {
        TextButton(
          onClick = {
            confirmDelete = false
            actions.onDeleteVoice(uiState.voice)
          }
        ) {
          Text("削除")
        }
      },
      dismissButton = { TextButton(onClick = { confirmDelete = false }) { Text("キャンセル") } },
    )
  }
}

@Composable
internal fun VoiceChips(
  voices: List<String>,
  selected: String,
  enabled: Boolean,
  onSelect: (String) -> Unit,
) {
  Column {
    Text("声のモデル")
    Row(
      modifier = Modifier.horizontalScroll(rememberScrollState()),
      horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      for (voice in voices) {
        FilterChip(
          selected = voice == selected,
          onClick = { onSelect(voice) },
          enabled = enabled,
          label = { Text(voice) },
        )
      }
    }
  }
}

@Composable
internal fun PitchMethodChips(
  selected: PitchMethod,
  enabled: Boolean,
  onSelect: (PitchMethod) -> Unit,
) {
  Column {
    Text("声の高さの抽出方式")
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      for (method in PitchMethod.entries) {
        FilterChip(
          selected = method == selected,
          onClick = { onSelect(method) },
          enabled = enabled,
          label = { Text(method.label) },
        )
      }
    }
    Text(selected.description, style = MaterialTheme.typography.bodySmall)
  }
}

@Composable
internal fun PitchSlider(semitones: Int, enabled: Boolean, onChange: (Int) -> Unit) {
  val label = if (semitones > 0) "+$semitones" else "$semitones"
  Column {
    Text("声の高さ: $label 半音")
    Slider(
      value = semitones.toFloat(),
      onValueChange = { onChange(it.roundToInt()) },
      valueRange = -MAX_SEMITONES.toFloat()..MAX_SEMITONES.toFloat(),
      // 両端を除いた目盛りの数
      steps = MAX_SEMITONES * 2 - 1,
      enabled = enabled,
    )
    Text(
      "12 半音で 1 オクターブ。低い声から変換するときは +12 が目安です",
      style = MaterialTheme.typography.bodySmall,
    )
  }
}

@Composable
private fun DownloadSection(uiState: RvcUiState, actions: RvcActions) {
  Text(
    "初回のみ、モデル (約 ${uiState.downloadBytes / 1_000_000}MB) を Hugging Face から取得します。" +
      "以後は通信せずに変換できます。"
  )
  if (uiState.stage == RvcStage.DOWNLOADING) {
    LinearProgressIndicator(
      progress = { uiState.downloadedBytes.toFloat() / uiState.downloadBytes },
      modifier = Modifier.fillMaxWidth(),
    )
    Text("${uiState.downloadedBytes / 1_000_000} / ${uiState.downloadBytes / 1_000_000} MB")
    OutlinedButton(onClick = actions.onCancel) { Text("中止") }
  } else {
    Button(onClick = actions.onDownload) { Text("ダウンロード") }
  }
}

@Preview(showBackground = true)
@Composable
private fun RvcContentPreview() {
  VoiceRinsTheme {
    RvcContent(
      uiState = RvcUiState(
        modelsReady = true,
        voices = listOf("声の例"),
        voice = "声の例",
        inputSeconds = 5f,
        outputSeconds = 5f,
      ),
      actions = RvcActions(),
    )
  }
}
