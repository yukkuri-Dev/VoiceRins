#!/bin/sh
# audio.cpp の ggml-hexagon を上流 (llama.cpp) の版に載せ替えてビルドする。先に ../build-engine.sh を実行しておくこと (libomp.so を共用する)
# 対象は Hexagon v73 (8 Gen 2) 以上。上流版には v68 (888) 向けの DSP ライブラリが無い
set -e
here=$(cd "$(dirname "$0")" && pwd)
work="$here/../.work/hexagon"
audio_commit=1a5ef27a9ebd4931c2317804be7e891934657364
llama_commit=f48be4fe737031fc660e2fc8955b47f27f69af71
NDK=${NDK:-$HOME/Android/Sdk/ndk/30.0.16248370}
CMAKE=${CMAKE:-$HOME/Android/Sdk/cmake/3.31.6/bin/cmake}
: "${HEXAGON_SDK_ROOT:?Hexagon SDK CE 6.7.0.0 の場所を指定してください}"
export PATH="$(dirname "$CMAKE"):$PATH"

if [ ! -d "$work/audio.cpp" ]; then
  git clone https://github.com/0xShug0/audio.cpp "$work/audio.cpp"
  git -C "$work/audio.cpp" checkout -q "$audio_commit"
  git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp "$work/llama.cpp"
  git -C "$work/llama.cpp" checkout -q "$llama_commit" -- ggml/src/ggml-hexagon
  rm -rf "$work/audio.cpp/external/ggml/src/ggml-hexagon"
  cp -a "$work/llama.cpp/ggml/src/ggml-hexagon" "$work/audio.cpp/external/ggml/src/"
  git -C "$work/audio.cpp" apply "$here/audio.cpp-hexagon.patch"
fi

# ピッチ抽出は CPU の方が速いので Hexagon に送らない
python3 -I "$here/rmvpe-on-cpu.py" "$work/audio.cpp"
# 短い区間の転置畳み込みを NPU で実行できる演算に組み替える
python3 -I "$here/upsample-on-npu.py" "$work/audio.cpp"
# デコーダの畳み込みを DSP の畳み込みカーネルで実行する
python3 -I "$here/conv-on-dsp.py" "$work/audio.cpp"

# 常駐モード (--serve) と、埋め草の長さの指定 (AUDIOCPP_RVC_PAD_MS) を足す
git -C "$work/audio.cpp" apply --reverse --check "$here/../audio.cpp-serve.patch" 2>/dev/null || git -C "$work/audio.cpp" apply "$here/../audio.cpp-serve.patch"

# ピッチ抽出を選べるようにする (FCPE / YIN / 自己相関 / RMVPE)
python3 -I "$here/../f0/f0_patch.py" "$work/audio.cpp"

# HuBERT 混合精度 Q8_0・F0/HuBERT 並列化・デコーダ先頭スキップ
python3 -I "$here/../rvc-fast.py" "$work/audio.cpp"

"$CMAKE" -S "$work/audio.cpp" -B "$work/build" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 -DCMAKE_BUILD_TYPE=Release \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=rvc -DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=OFF \
  -DAUDIOCPP_GGML_SOURCE_DIR="$work/audio.cpp/external/ggml" \
  -DENGINE_ENABLE_NATIVE_CPU=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DGGML_OPENMP=ON \
  -DGGML_HEXAGON=ON -DPREBUILT_LIB_DIR=android_aarch64 \
  -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" -DHEXAGON_TOOLS_ROOT="$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04"
"$CMAKE" --build "$work/build" --target audiocpp_cli htp-v73 htp-v75 htp-v79 htp-v81

out="$here/../../app/src/main/jniLibs/arm64-v8a"
"$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" -o "$out/libaudiocpp_hex.so" "$work/build/bin/audiocpp_cli"
for v in 73 75 79 81; do
  cp "$work/build/ggml/src/ggml-hexagon/libggml-htp-v$v.so" "$out/"
done
