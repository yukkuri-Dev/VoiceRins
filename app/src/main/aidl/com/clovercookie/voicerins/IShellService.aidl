package com.clovercookie.voicerins;

interface IShellService {
    // 16777114 は Shizuku が UserService 終了時に呼ぶ予約済みの番号
    void destroy() = 16777114;

    String exec(String command) = 1;

    // 成功なら空文字列、失敗ならエラー内容を返す
    String startMic(int effect) = 2;

    void stopMic() = 3;

    void setEffect(int effect) = 4;

    boolean isMicRunning() = 5;

    // 実マイクの PCM (48kHz 16bit モノラル) を micOut に書き、injectIn から読んだ音を仮想マイクに流す
    String startBridge(in ParcelFileDescriptor micOut, in ParcelFileDescriptor injectIn) = 6;
}
