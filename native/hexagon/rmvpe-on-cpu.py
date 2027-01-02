"""RMVPE (ピッチ抽出) だけは Hexagon に送らず CPU で実行する。引数は audio.cpp のディレクトリ。

8 Gen 3 では NPU より CPU の方が 2 倍以上速いため。Hexagon 版のツリーにだけ使う。
"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1])


def sub(path, old, new):
    file = root / path
    source = file.read_text()
    assert source.count(old) == 1, (path, old, source.count(old))
    file.write_text(source.replace(old, new))


backend = "src/framework/core/backend.cpp"
if "hexagon_bypass" not in (root / backend).read_text():
    sub(backend,
        "static ggml_status compute_hexagon_graph(ggml_backend_t npu, ggml_cgraph * graph) {\n",
        "// true の間、このスレッドの計算は Hexagon に送らない\n"
        "thread_local bool hexagon_bypass = false;\n\n"
        "static ggml_status compute_hexagon_graph(ggml_backend_t npu, ggml_cgraph * graph) {\n")
    sub(backend,
        "        if (is_view_at(i)) {\n            return false;\n        }\n",
        "        if (hexagon_bypass || is_view_at(i)) {\n            return false;\n        }\n")
    rmvpe = "src/models/rvc/rmvpe.cpp"
    sub(rmvpe,
        "namespace engine::models::rvc {\n\nstruct",
        "namespace engine::core {\nextern thread_local bool hexagon_bypass;\n}\n\n"
        "namespace engine::models::rvc {\n\nstruct")
    sub(rmvpe,
        "    return state_->component.infer_16k_mono(waveform_16k, threshold, threads);\n",
        "    // NPU より CPU の方が速い\n"
        "    struct Bypass {\n"
        "        bool prev = engine::core::hexagon_bypass;\n"
        "        Bypass() { engine::core::hexagon_bypass = true; }\n"
        "        ~Bypass() { engine::core::hexagon_bypass = prev; }\n"
        "    } bypass;\n"
        "    return state_->component.infer_16k_mono(waveform_16k, threshold, threads);\n")
print("patched", root)
