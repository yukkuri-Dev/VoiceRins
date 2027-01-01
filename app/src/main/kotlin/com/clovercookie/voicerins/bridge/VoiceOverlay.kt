package com.clovercookie.voicerins.bridge

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.provider.Settings
import android.view.Gravity
import android.view.MotionEvent
import android.view.ViewConfiguration
import android.view.WindowManager
import android.widget.TextView
import androidx.annotation.RequiresApi
import kotlin.math.abs

/**
 * 他のアプリの上に出す、変換する/しないを切り替える丸いボタン。ドラッグで動かせる。
 * 「他のアプリの上に重ねて表示」の許可が無ければ何もしない。メインスレッドから使う。
 */
@RequiresApi(26)
class VoiceOverlay(private val context: Context, private val onToggle: () -> Unit) {
  private val windowManager = context.getSystemService(WindowManager::class.java)
  private var view: TextView? = null

  fun show(raw: Boolean) {
    if (view == null && Settings.canDrawOverlays(context)) add()
    view?.apply {
      text = if (raw) "生声" else "RVC"
      contentDescription = if (raw) "そのままの声を流しています" else "変換した声を流しています"
      (background as GradientDrawable).setColor(if (raw) RAW_COLOR else CONVERT_COLOR)
    }
  }

  fun hide() {
    view?.let { windowManager.removeView(it) }
    view = null
  }

  @SuppressLint("ClickableViewAccessibility")
  private fun add() {
    val density = context.resources.displayMetrics.density
    val size = (SIZE_DP * density).toInt()
    val params =
      WindowManager.LayoutParams(
          size,
          size,
          WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
          // 下のアプリのキーボード入力を奪わない
          WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
          PixelFormat.TRANSLUCENT,
        )
        .apply {
          gravity = Gravity.TOP or Gravity.START
          x = (8 * density).toInt()
          y = (160 * density).toInt()
        }
    val button =
      TextView(context).apply {
        gravity = Gravity.CENTER
        textSize = 16f
        setTextColor(Color.WHITE)
        background = GradientDrawable().apply { shape = GradientDrawable.OVAL }
        setOnClickListener { onToggle() }
      }

    // 少ししか動いていなければタップ、大きく動けば移動
    val slop = ViewConfiguration.get(context).scaledTouchSlop
    var downX = 0f
    var downY = 0f
    var startX = 0
    var startY = 0
    var dragging = false
    button.setOnTouchListener { target, event ->
      when (event.actionMasked) {
        MotionEvent.ACTION_DOWN -> {
          downX = event.rawX
          downY = event.rawY
          startX = params.x
          startY = params.y
          dragging = false
        }
        MotionEvent.ACTION_MOVE -> {
          val dx = event.rawX - downX
          val dy = event.rawY - downY
          if (dragging || abs(dx) > slop || abs(dy) > slop) {
            dragging = true
            params.x = startX + dx.toInt()
            params.y = startY + dy.toInt()
            windowManager.updateViewLayout(target, params)
          }
        }
        MotionEvent.ACTION_UP -> if (!dragging) target.performClick()
      }
      true
    }
    windowManager.addView(button, params)
    view = button
  }

  private companion object {
    const val SIZE_DP = 64
    val CONVERT_COLOR = Color.rgb(0x1E, 0x6F, 0xD9)
    val RAW_COLOR = Color.rgb(0x5F, 0x63, 0x68)
  }
}
