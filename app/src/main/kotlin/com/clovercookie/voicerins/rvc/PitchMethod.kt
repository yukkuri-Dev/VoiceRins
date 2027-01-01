package com.clovercookie.voicerins.rvc

/** 声の高さ (F0) の抽出方式。[id] はエンジンの AUDIOCPP_RVC_F0 に渡す値。 */
enum class PitchMethod(val id: String, val label: String, val description: String) {
  FCPE("fcpe", "FCPE", "軽くて精度も高い標準の方式です"),
  RMVPE("rmvpe", "RMVPE", "高精度ですが、いちばん重い方式です"),
  YIN("yin", "YIN", "とても軽い方式です。声がかすれると高さが飛びやすくなります"),
  PM("pm", "自己相関", "とても軽い方式です。雑音があると高さが飛びやすくなります"),
}
