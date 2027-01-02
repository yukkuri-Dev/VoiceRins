#!/usr/bin/env python3
"""RVC のピッチ抽出を選べるようにする (環境変数 AUDIOCPP_RVC_F0 = rmvpe | fcpe | yin | pm)。

fcpe の重みの場所は AUDIOCPP_RVC_FCPE で渡す。fcpe.h と light_f0.h はこのスクリプトと同じ場所に置く。
(request option はモデルファイル内の spec で決まっていて足せないので、環境変数にしている)
"""
import pathlib
import shutil
import sys

here = pathlib.Path(__file__).resolve().parent
root = pathlib.Path(sys.argv[1])
for name in ("fcpe.h", "light_f0.h"):
    shutil.copyfile(here / name, root / "include/engine/models/rvc" / name)

path = root / "src/models/rvc/native_pipeline.cpp"
source = path.read_text()
if "AUDIOCPP_RVC_F0" in source:
    sys.exit(0)


def sub(old, new):
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)


sub('#include "engine/models/rvc/rmvpe.h"\n',
    '#include "engine/models/rvc/fcpe.h"\n#include "engine/models/rvc/light_f0.h"\n#include "engine/models/rvc/rmvpe.h"\n')
sub("    RvcRmvpeF0Extractor rmvpe;\n",
    "    RvcRmvpeF0Extractor rmvpe;\n    std::unique_ptr<RvcFcpeF0Extractor> fcpe;\n    bool rmvpe_loaded = false;\n")
# RMVPE の重みは使うときに読み込む
sub("""    state_->rmvpe = RvcRmvpeF0Extractor(
        state_->assets->rmvpe,
        state_->backend,
        state_->storage_type);
""", "")
sub("        f0 = state_->rmvpe.infer_16k_mono(padded_audio, kRmvpeThreshold, threads);\n", """        const char * f0_env = std::getenv("AUDIOCPP_RVC_F0");
        const std::string method = f0_env != nullptr ? f0_env : "rmvpe";
        if (method == "fcpe") {
            if (state_->fcpe == nullptr) {
                const char * weights = std::getenv("AUDIOCPP_RVC_FCPE");
                if (weights == nullptr) {
                    throw std::runtime_error("AUDIOCPP_RVC_FCPE is not set");
                }
                state_->fcpe = std::make_unique<RvcFcpeF0Extractor>(weights, state_->backend, state_->storage_type);
            }
            f0 = state_->fcpe->infer_16k_mono(padded_audio);
        } else if (method == "yin") {
            f0 = light_f0::yin(padded_audio);
        } else if (method == "pm") {
            f0 = light_f0::pm(padded_audio);
        } else if (method == "rmvpe") {
            if (!state_->rmvpe_loaded) {
                state_->rmvpe = RvcRmvpeF0Extractor(state_->assets->rmvpe, state_->backend, state_->storage_type);
                state_->rmvpe_loaded = true;
            }
            f0 = state_->rmvpe.infer_16k_mono(padded_audio, kRmvpeThreshold, threads);
        } else {
            throw std::runtime_error("unknown AUDIOCPP_RVC_F0: " + method);
        }
""")
path.write_text(source)

# Hexagon 版では FCPE も CPU の方が速いので NPU に送らない
if "hexagon_bypass" in (root / "src/framework/core/backend.cpp").read_text():
    source = path.read_text()
    sub("            f0 = state_->fcpe->infer_16k_mono(padded_audio);\n",
        """            struct Bypass {
                bool prev = engine::core::hexagon_bypass;
                Bypass() { engine::core::hexagon_bypass = true; }
                ~Bypass() { engine::core::hexagon_bypass = prev; }
            } bypass;
            f0 = state_->fcpe->infer_16k_mono(padded_audio);
""")
    sub("namespace engine::models::rvc {\n", """namespace engine::core {
extern thread_local bool hexagon_bypass;
}

namespace engine::models::rvc {
""")
    path.write_text(source)
