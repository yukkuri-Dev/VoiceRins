package com.clovercookie.voicerins

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import com.clovercookie.voicerins.ui.RvcScreen
import com.clovercookie.voicerins.ui.ShizukuScreen
import com.clovercookie.voicerins.ui.theme.VoiceRinsTheme

class MainActivity : ComponentActivity() {
  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)

    enableEdgeToEdge()
    setContent { VoiceRinsTheme { VoiceRinsApp() } }
  }
}

private val Tabs = listOf("変換", "仮想マイク")

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun VoiceRinsApp() {
  var selected by rememberSaveable { mutableIntStateOf(0) }

  Scaffold(
    bottomBar = {
      PrimaryTabRow(selectedTabIndex = selected, modifier = Modifier.navigationBarsPadding()) {
        Tabs.forEachIndexed { index, title ->
          Tab(selected = index == selected, onClick = { selected = index }, text = { Text(title) })
        }
      }
    }
  ) { padding ->
    Box(Modifier.padding(padding).consumeWindowInsets(padding)) {
      if (selected == 0) RvcScreen() else ShizukuScreen()
    }
  }
}
