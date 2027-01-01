package com.clovercookie.voicerins.shizuku

import android.content.ComponentName
import com.clovercookie.voicerins.BuildConfig
import rikka.shizuku.Shizuku

fun shellServiceArgs(): Shizuku.UserServiceArgs =
  Shizuku.UserServiceArgs(
      ComponentName(BuildConfig.APPLICATION_ID, ShellService::class.java.name)
    )
    // 他アプリを使っている間も仮想マイクを動かし続ける
    .daemon(true)
    .processNameSuffix("shell")
    .debuggable(BuildConfig.DEBUG)
    .version(BuildConfig.VERSION_CODE)
