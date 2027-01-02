#!/usr/bin/env python3
"""RVC 推論の高速化・低遅延化パッチ。

1. HuBERT 混合精度 Q8_0 (src/models/rvc/hubert.cpp):
   AUDIOCPP_HEXAGON 有効時、先頭 CNN 層は F32 のまま維持し、Transformer の線形層のみ
   Q8_0 でロードして Hexagon HMX (W8A8) を活用する。
2. F0 (CPU) と HuBERT (Hexagon NPU) の並列実行 (src/models/rvc/native_pipeline.cpp):
   短区間 (splits なし) かつ Hexagon 有効時、F0 抽出を別スレッドで走らせながら
   メインスレッドで HuBERT を並列実行し、CPU 側 F0 時間を隠蔽する。
3. デコーダ入力 z / sine の先頭スライス (src/models/rvc/synthesizer.cpp, native_pipeline.cpp):
   AUDIOCPP_RVC_DECODE_SKIP_MS (> 0) でデコーダ先頭の不要区間を省き、出力先頭を 0 埋めして
   長さを保つ。apply_rms_mix は 0 埋め区間を除外して適用し、音量変化を防ぐ。
"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1])


def patch_file(rel_path: str, marker: str, fn):
    path = root / rel_path
    source = path.read_text(encoding="utf-8")
    if marker in source:
        return
    source = fn(source)
    path.write_text(source, encoding="utf-8")


def sub(source: str, old: str, new: str) -> str:
    assert source.count(old) == 1, old
    return source.replace(old, new)


# 1. hubert.cpp: Hexagon 時は CNN を F32 維持、Transformer 線形層のみ Q8_0
def patch_hubert(source: str) -> str:
    if "#include <cstdlib>\n" not in source:
        source = sub(source, "#include <stdexcept>\n", "#include <cstdlib>\n#include <stdexcept>\n")
    source = sub(
        source,
        """    binding.conv_storage_type = storage_type;
    binding.positional_conv_storage_type = storage_type;
    binding.projection_storage_type = storage_type;
    binding.attention_storage_type = storage_type;
    binding.feed_forward_storage_type = storage_type;
    binding.final_projection_storage_type = storage_type;""",
        """    const bool hexagon = std::getenv("AUDIOCPP_HEXAGON") != nullptr;
    const auto linear_storage = hexagon ? engine::assets::TensorStorageType::Q8_0 : storage_type;
    binding.conv_storage_type = storage_type;
    binding.positional_conv_storage_type = storage_type;
    binding.projection_storage_type = linear_storage;
    binding.attention_storage_type = linear_storage;
    binding.feed_forward_storage_type = linear_storage;
    binding.final_projection_storage_type = storage_type;""",
    )
    return source


# 2. synthesizer.cpp: AUDIOCPP_RVC_DECODE_SKIP_MS によるデコーダ先頭スキップ
def patch_synthesizer(source: str) -> str:
    if "#include <cstdlib>\n" not in source:
        source = sub(source, "#include <cstdint>\n", "#include <cstdint>\n#include <cstdlib>\n")

    source = sub(
        source,
        "    mutable int speaker_id = -1;\n};",
        "    mutable int speaker_id = -1;\n    mutable int64_t decode_skip_frames = 0;\n};",
    )

    source = sub(
        source,
        """    const bool rebuild_graph =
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
        state_->decode_skip_frames != decode_skip_frames;""",
    )

    source = sub(
        source,
        "        state_->output = build_generator(ctx, state_->z, g, state_->sine, *state_->weights);",
        """        TensorValue z_dec = state_->z;
        TensorValue sine_dec = state_->sine;
        if (decode_skip_frames > 0) {
            const int64_t dec_frames = input.frames - decode_skip_frames;
            const size_t z_offset = static_cast<size_t>(decode_skip_frames) * state_->z.tensor->nb[0];
            z_dec = TensorValue{
                ggml_cont(
                    state_->graph_ctx,
                    ggml_view_3d(
                        state_->graph_ctx,
                        state_->z.tensor,
                        dec_frames,
                        state_->z.shape.dims[1],
                        state_->z.shape.dims[0],
                        state_->z.tensor->nb[1],
                        state_->z.tensor->nb[2],
                        z_offset)),
                TensorShape::from_dims({state_->z.shape.dims[0], state_->z.shape.dims[1], dec_frames})};
            if (has_f0) {
                const int64_t skip_samples = decode_skip_frames * hop_samples;
                const int64_t dec_samples = dec_frames * hop_samples;
                const size_t sine_offset = static_cast<size_t>(skip_samples) * state_->sine.tensor->nb[0];
                sine_dec = TensorValue{
                    ggml_cont(
                        state_->graph_ctx,
                        ggml_view_2d(
                            state_->graph_ctx,
                            state_->sine.tensor,
                            dec_samples,
                            1,
                            state_->sine.tensor->nb[1],
                            sine_offset)),
                    TensorShape::from_dims({1, dec_samples, 1})};
            }
        }
        state_->output = build_generator(ctx, z_dec, g, sine_dec, *state_->weights);""",
    )

    source = sub(
        source,
        """        state_->frames = input.frames;
        state_->feature_dim = input.feature_dim;
        state_->speaker_id = input.speaker_id;""",
        """        state_->frames = input.frames;
        state_->feature_dim = input.feature_dim;
        state_->speaker_id = input.speaker_id;
        state_->decode_skip_frames = decode_skip_frames;""",
    )

    source = sub(
        source,
        """    auto audio = engine::core::read_tensor_f32(state_->output.tensor);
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
    out.audio = std::move(audio);""",
    )
    return source


# 3. native_pipeline.cpp: F0/HuBERT 並列化 & apply_rms_mix の 0 埋め区間除外
def patch_pipeline(source: str) -> str:
    if "#include <future>\n" not in source:
        source = sub(source, "#include <mutex>\n", "#include <future>\n#include <mutex>\n")

    # 3a. 短区間 (splits なし) かつ Hexagon 時、F0 (CPU) と HuBERT (NPU) を並列実行
    source = sub(
        source,
        """    std::vector<float> f0;
    RvcInferenceConfig synth_config = config;
    if (voice.has_f0) {""",
        """    const auto splits = quiet_split_points(
        content_audio,
        config.split_query_sec,
        config.split_center_sec,
        config.split_threshold_sec);
    std::vector<float> f0;
    RvcHubertFeatures precomputed_content;
    bool has_precomputed_content = false;
    RvcInferenceConfig synth_config = config;
    if (voice.has_f0) {
        const char * f0_env_p = std::getenv("AUDIOCPP_RVC_F0");
        const std::string f0_method_p = f0_env_p != nullptr ? f0_env_p : "rmvpe";
        const bool f0_ready =
            f0_method_p == "yin" || f0_method_p == "pm" ||
            (f0_method_p == "fcpe" && state_->fcpe != nullptr) ||
            (f0_method_p == "rmvpe" && state_->rmvpe_loaded);
        const bool parallel_hubert = splits.empty() && std::getenv("AUDIOCPP_HEXAGON") != nullptr && f0_ready;
        auto run_f0 = [&]() {""",
    )

    source = sub(
        source,
        """        engine::debug::trace_log_f32(
            "rvc.f0.pitchf",
            {static_cast<int64_t>(f0.size())},
            f0);
    }""",
        """        engine::debug::trace_log_f32(
            "rvc.f0.pitchf",
            {static_cast<int64_t>(f0.size())},
            f0);
        };
        if (parallel_hubert) {
            auto f0_future = std::async(std::launch::async, run_f0);
            precomputed_content = state_->hubert.encode_16k_mono(padded_audio, voice.version == "v1");
            has_precomputed_content = true;
            f0_future.get();
        } else {
            run_f0();
        }
    }""",
    )

    # 重複した splits 計算を削除
    source = sub(
        source,
        """    const auto splits = quiet_split_points(
        content_audio,
        config.split_query_sec,
        config.split_center_sec,
        config.split_threshold_sec);
    const int64_t target_pad_samples =""",
        "    const int64_t target_pad_samples =",
    )

    # run_segment 内で precomputed_content を再利用
    source = sub(
        source,
        "        auto content = state_->hubert.encode_16k_mono(segment_audio, voice.version == \"v1\");",
        """        auto content = has_precomputed_content
            ? std::move(precomputed_content)
            : state_->hubert.encode_16k_mono(segment_audio, voice.version == "v1");
        has_precomputed_content = false;""",
    )

    # 3b. apply_rms_mix からデコーダスキップ由来の先頭 0 埋め区間を除外
    source = sub(
        source,
        "    apply_rms_mix(content_audio, converted, output_sample_rate, config.rms_mix_rate);",
        """    const char * skip_env = std::getenv("AUDIOCPP_RVC_DECODE_SKIP_MS");
    const int64_t skip_ms = skip_env != nullptr ? (std::max<int64_t>(0, std::atoi(skip_env)) / 10) * 10 : 0;
    const int64_t effective_pad_ms = content_pad_samples * 1000 / kContentSampleRate;
    const int64_t zero_ms = std::max<int64_t>(0, skip_ms - effective_pad_ms);
    if (zero_ms > 0) {
        const size_t src_off = static_cast<size_t>(zero_ms) * static_cast<size_t>(kContentSampleRate) / 1000;
        const size_t dst_off = static_cast<size_t>(zero_ms) * static_cast<size_t>(output_sample_rate) / 1000;
        if (src_off < content_audio.size() && dst_off < converted.size()) {
            std::vector<float> src_tail(content_audio.begin() + static_cast<std::ptrdiff_t>(src_off), content_audio.end());
            std::vector<float> dst_tail(converted.begin() + static_cast<std::ptrdiff_t>(dst_off), converted.end());
            apply_rms_mix(src_tail, dst_tail, output_sample_rate, config.rms_mix_rate);
            std::copy(dst_tail.begin(), dst_tail.end(), converted.begin() + static_cast<std::ptrdiff_t>(dst_off));
        } else {
            apply_rms_mix(content_audio, converted, output_sample_rate, config.rms_mix_rate);
        }
    } else {
        apply_rms_mix(content_audio, converted, output_sample_rate, config.rms_mix_rate);
    }""",
    )
    return source


# 4. backend.cpp (Hexagon ビルド時のみ): F0/HuBERT 並列実行時の CPU フォールバックとログ集合を排他制御
def patch_backend(source: str) -> str:
    if "compute_hexagon_graph" not in source:
        return source
    if "#include <mutex>\n" not in source:
        source = sub(source, "#include <set>\n", "#include <mutex>\n#include <set>\n")
    source = sub(
        source,
        "    static std::set<std::string> reported;",
        "    static std::mutex cpu_mutex;\n    static std::mutex reported_mutex;\n    static std::set<std::string> reported;",
    )
    source = sub(
        source,
        """        if (!supported && reported.insert(ggml_op_desc(node)).second) {
            std::fprintf(stderr, "hexagon: CPU fallback for %s (%s)\\n", ggml_op_desc(node), ggml_type_name(node->type));
        }""",
        """        if (!supported) {
            std::lock_guard<std::mutex> lock(reported_mutex);
            if (reported.insert(ggml_op_desc(node)).second) {
                std::fprintf(stderr, "hexagon: CPU fallback for %s (%s)\\n", ggml_op_desc(node), ggml_type_name(node->type));
            }
        }""",
    )
    source = sub(
        source,
        "        const ggml_status status = ggml_backend_graph_compute(npu_segment ? npu : cpu, &segment);",
        """        ggml_status status;
        if (npu_segment) {
            status = ggml_backend_graph_compute(npu, &segment);
        } else {
            std::lock_guard<std::mutex> lock(cpu_mutex);
            status = ggml_backend_graph_compute(cpu, &segment);
        }""",
    )
    return source


patch_file("src/models/rvc/hubert.cpp", "linear_storage", patch_hubert)
patch_file("src/models/rvc/synthesizer.cpp", "AUDIOCPP_RVC_DECODE_SKIP_MS", patch_synthesizer)
patch_file("src/models/rvc/native_pipeline.cpp", "parallel_hubert", patch_pipeline)
patch_file("src/framework/core/backend.cpp", "cpu_mutex", patch_backend)
