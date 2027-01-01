#!/bin/sh
# RVC の推論エンジン (audio.cpp, CPU) をビルドして app/src/main/jniLibs に置く
# 実行ファイルだが、Android が展開するのは lib*.so だけなので libaudiocpp.so という名前にする
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
work="$root/native/.work"
commit=1a5ef27a9ebd4931c2317804be7e891934657364
NDK=${NDK:-$HOME/Android/Sdk/ndk/30.0.16248370}
CMAKE=${CMAKE:-$HOME/Android/Sdk/cmake/3.31.6/bin/cmake}
llvm="$NDK/toolchains/llvm/prebuilt/linux-x86_64"
export PATH="$(dirname "$CMAKE"):$PATH"

if [ ! -d "$work/audio.cpp" ]; then
  git clone https://github.com/0xShug0/audio.cpp "$work/audio.cpp"
fi
git -C "$work/audio.cpp" checkout -q "$commit"

# 常駐モード (--serve) と、埋め草の長さの指定 (AUDIOCPP_RVC_PAD_MS) を足す
git -C "$work/audio.cpp" apply --reverse --check "$root/native/audio.cpp-serve.patch" 2>/dev/null || git -C "$work/audio.cpp" apply "$root/native/audio.cpp-serve.patch"

# ピッチ抽出を選べるようにする (FCPE / YIN / 自己相関 / RMVPE)
python3 -I "$root/native/f0/f0_patch.py" "$work/audio.cpp"

# HuBERT 混合精度 Q8_0・F0/HuBERT 並列化・デコーダ先頭スキップ
python3 -I "$root/native/rvc-fast.py" "$work/audio.cpp"

# android-28: posix_spawnp が必要
"$CMAKE" -S "$work/audio.cpp" -B "$work/build" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DCMAKE_BUILD_TYPE=Release \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=rvc -DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=OFF \
  -DENGINE_ENABLE_NATIVE_CPU=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16
"$CMAKE" --build "$work/build" --target audiocpp_cli

out="$root/app/src/main/jniLibs/arm64-v8a"
mkdir -p "$out" "$root/app/src/main/assets/licenses"
"$llvm/bin/llvm-strip" -o "$out/libaudiocpp.so" "$work/build/bin/audiocpp_cli"
cp "$(find "$llvm/lib/clang" -path '*/aarch64/libomp.so' | head -1)" "$out/libomp.so"
"$llvm/bin/llvm-strip" "$out/libomp.so"
cp "$work/audio.cpp/LICENSE" "$root/app/src/main/assets/licenses/audio.cpp.txt"
