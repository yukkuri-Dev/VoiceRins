#!/usr/bin/env python3
"""RVC シンセサイザの推論負荷を下げるパッチ。

1. 環境変数 AUDIOCPP_RVC_DECODE_SKIP_MS (> 0) で、Flow 出力の潜在変数 z と sine の先頭を
   スライスしてからデコーダ (NSF-HiFiGAN) に渡し、出力先頭を 0 埋めして長さを保つ。
   ストリーミング変換で Stitcher が使わない先頭コンテキスト分のデコーダ計算を省く。
2. 固定シードの noise と定数 relative_embeddings の書き込みを、グラフ構築時の 1 回だけにする。
"""
import pathlib
import sys

path = pathlib.Path(sys.argv[1]) / "src/models/rvc/synthesizer.cpp"
source = path.read_text(encoding="utf-8")
if "AUDIOCPP_RVC_DECODE_SKIP_MS" in source:
    sys.exit(0)


def sub(old, new):
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)


if "#include <cstdlib>\n" not in source:
    sub("#include <cstdint>\n", "#include <cstdint>\n#include <cstdlib>\n")

sub("    mutable int speaker_id = -1;\n};",
    "    mutable int speaker_id = -1;\n    mutable int64_t decode_skip_frames = 0;\n};")

sub("""    const bool rebuild_graph =
        state_->graph_ctx == nullptr ||
        state_->frames != input.frames ||
        state_->feature_dim != input.feature_dim ||
        state_->speaker_id != input.speaker_id;""",
    """    const char * skip_env = std::getenv("AUDIOCPP_RVC_DECODE_SKIP_MS");
    const int64_t requested_skip_frames = skip_env != nullptr ? std::max(0, std::atoi(skip_env)) / 10 : 0;
    const int64_t decode_skip_frames =
        requested_skip_frames > 0 && requested_skip_frames < input.frames ? requested_skip_frames : 0;
    const bool rebuild_graph =
        state_->graph_ctx == nullptr ||
        state_->frames != input.frames ||
        state_->feature_dim != input.feature_dim ||
        state_->speaker_id != input.speaker_id ||
        state_->decode_skip_frames != decode_skip_frames;""")

sub("""        state_->speaker_id = input.speaker_id;""",
    """        state_->speaker_id = input.speaker_id;
        state_->decode_skip_frames = decode_skip_frames;""")

sub("""        state_->z = build_flow_reverse(ctx, state_->z_p, g, *state_->weights);
        state_->output = build_generator(ctx, state_->z, g, state_->sine, *state_->weights);""",
    """        state_->z = build_flow_reverse(ctx, state_->z_p, g, *state_->weights);
        TensorValue dec_z = state_->z;
        TensorValue dec_sine = state_->sine;
        if (decode_skip_frames > 0) {
            const int64_t keep_frames = input.frames - decode_skip_frames;
            dec_z = contiguous(ctx, engine::modules::SliceModule({2, decode_skip_frames, keep_frames}).build(ctx, dec_z));
            if (has_f0) {
                dec_sine = contiguous(
                    ctx,
                    engine::modules::SliceModule({1, decode_skip_frames * hop_samples, keep_frames * hop_samples})
                        .build(ctx, dec_sine));
            }
        }
        state_->output = build_generator(ctx, dec_z, g, dec_sine, *state_->weights);""")

sub("""        if (state_->gallocr == nullptr ||
            !ggml_gallocr_reserve(state_->gallocr, state_->graph) ||
            !ggml_gallocr_alloc_graph(state_->gallocr, state_->graph)) {
            throw std::runtime_error("failed to allocate RVC synthesizer graph tensors");
        }
    }
    engine::core::write_tensor_f32(state_->features, input.features);
    if (has_f0) {
        engine::core::write_tensor_i32(state_->pitch, input.pitch);
        engine::core::write_tensor_f32(state_->sine, input.sine_source);
    }
    auto noise = engine::sampling::generate_torch_cuda_randn(
        static_cast<size_t>(kInterChannels * input.frames),
        1234,
        engine::sampling::TorchRandnPrecision::Float32);
    engine::core::write_tensor_f32(state_->noise, noise);
    for (const auto & graph_input : state_->graph_inputs) {
        engine::core::write_tensor_f32(graph_input.tensor, graph_input.values);
    }""",
    """        ggml_set_input(state_->noise.tensor);
        for (const auto & graph_input : state_->graph_inputs) {
            ggml_set_input(graph_input.tensor.tensor);
        }
        if (state_->gallocr == nullptr ||
            !ggml_gallocr_reserve(state_->gallocr, state_->graph) ||
            !ggml_gallocr_alloc_graph(state_->gallocr, state_->graph)) {
            throw std::runtime_error("failed to allocate RVC synthesizer graph tensors");
        }
        // 固定シードのノイズと定数相対位置埋め込みはグラフ構築時に 1 回だけ書き込む
        auto noise = engine::sampling::generate_torch_cuda_randn(
            static_cast<size_t>(kInterChannels * input.frames),
            1234,
            engine::sampling::TorchRandnPrecision::Float32);
        engine::core::write_tensor_f32(state_->noise, noise);
        for (const auto & graph_input : state_->graph_inputs) {
            engine::core::write_tensor_f32(graph_input.tensor, graph_input.values);
        }
    }
    engine::core::write_tensor_f32(state_->features, input.features);
    if (has_f0) {
        engine::core::write_tensor_i32(state_->pitch, input.pitch);
        engine::core::write_tensor_f32(state_->sine, input.sine_source);
    }""")

sub("""    auto audio = engine::core::read_tensor_f32(state_->output.tensor);
    RvcSynthesizerOutput out;
    out.sample_rate = state_->weights->sample_rate;
    out.audio = std::move(audio);""",
    """    auto audio = engine::core::read_tensor_f32(state_->output.tensor);
    if (decode_skip_frames > 0) {
        const size_t pad = static_cast<size_t>(decode_skip_frames * hop_samples);
        std::vector<float> full(pad + audio.size(), 0.0F);
        std::copy(audio.begin(), audio.end(), full.begin() + static_cast<std::ptrdiff_t>(pad));
        audio = std::move(full);
    }
    RvcSynthesizerOutput out;
    out.sample_rate = state_->weights->sample_rate;
    out.audio = std::move(audio);""")

path.write_text(source, encoding="utf-8")
