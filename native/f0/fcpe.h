#pragma once

// FCPE (torchfcpe, MIT) の推論。同梱モデル fcpe_c_v001.pt (convert-fcpe.py で safetensors にしたもの) は畳み込みだけの構成 (conv_only)。
// 入力は 16 kHz モノラル、10 ms ごとに 1 個の周波数を返す (無声は 0)。
// 層の中の並びは ggml の [チャンネル, 時間] にそろえている。

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/modules/weight_binding.h"

#include <ggml-alloc.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engine::models::rvc {

class RvcFcpeF0Extractor {
public:
    RvcFcpeF0Extractor(
        const std::string & path,
        engine::core::BackendConfig backend,
        engine::assets::TensorStorageType storage_type)
        : context_(std::make_shared<engine::core::ExecutionContext>(std::move(backend))) {
        store_ = std::make_shared<engine::core::BackendWeightStore>(
            context_->backend(), context_->backend_type(), "rvc.fcpe.weights", 16ull * 1024ull * 1024ull);
        const auto source = engine::assets::open_tensor_source(path);
        for (const auto & info : source->tensors()) {
            // 復号用の定数はこちらで持っているので読まない (片方は 0 次元で読み込めない)
            if (info.name == "cent_table" || info.name == "gaussian_blurred_cent_mask") {
                continue;
            }
            // bias・正規化・畳み込み・WeightNorm は F32 維持し、1x1 全結合 (mul_mat) のみ storage_type を適用する
            const bool quantizable =
                info.name.find(".conformer.net.2.weight") != std::string::npos ||
                info.name.find(".conformer.net.6.weight") != std::string::npos;
            weights_.emplace(info.name,
                (quantizable
                    ? engine::modules::binding::tensor_from_named_source(*store_, *source, info.name, storage_type)
                    : engine::modules::binding::f32_tensor_from_named_source(*store_, *source, info.name)).tensor);
        }
        store_->upload();
        build_filterbank();
    }

    ~RvcFcpeF0Extractor() { release(); }
    RvcFcpeF0Extractor(const RvcFcpeF0Extractor &) = delete;
    RvcFcpeF0Extractor & operator=(const RvcFcpeF0Extractor &) = delete;

    std::vector<float> infer_16k_mono(const std::vector<float> & wave) {
        const int64_t frames = static_cast<int64_t>(wave.size()) / kHop + 1;
        const auto mel = log_mel(wave, frames);
        if (frames != frames_) {
            build(frames);
        }
        ggml_backend_tensor_set(input_, mel.data(), 0, mel.size() * sizeof(float));
        if (engine::core::compute_backend_graph(context_->backend(), graph_) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("FCPE graph compute failed");
        }
        std::vector<float> latent(static_cast<size_t>(frames * kBins));
        ggml_backend_tensor_get(output_, latent.data(), 0, latent.size() * sizeof(float));
        return decode(latent, frames);
    }

private:
    static constexpr int64_t kHop = 160;
    static constexpr int64_t kFft = 1024;
    static constexpr int64_t kMels = 128;
    static constexpr int64_t kHidden = 512;
    static constexpr int64_t kInner = 1024;
    static constexpr int64_t kBins = 360;
    static constexpr int kLayers = 6;

    ggml_tensor * weight(const std::string & name) const {
        const auto it = weights_.find(name);
        if (it == weights_.end()) {
            throw std::runtime_error("FCPE missing tensor: " + name);
        }
        return it->second;
    }

    // ---- メル ----

    static float hz_to_mel(float hz) {
        const float linear = hz / (200.0F / 3.0F);
        return hz < 1000.0F ? linear : 15.0F + std::log(hz / 1000.0F) / (std::log(6.4F) / 27.0F);
    }

    static float mel_to_hz(float mel) {
        return mel < 15.0F ? mel * (200.0F / 3.0F) : 1000.0F * std::exp((std::log(6.4F) / 27.0F) * (mel - 15.0F));
    }

    // librosa.filters.mel の既定 (slaney)
    void build_filterbank() {
        const float top = hz_to_mel(8000.0F);
        std::vector<float> points(kMels + 2);
        for (int64_t i = 0; i < kMels + 2; ++i) {
            points[i] = mel_to_hz(top * i / (kMels + 1));
        }
        filterbank_.assign(kMels * (kFft / 2 + 1), 0.0F);
        for (int64_t m = 0; m < kMels; ++m) {
            const float norm = 2.0F / (points[m + 2] - points[m]);
            for (int64_t k = 0; k <= kFft / 2; ++k) {
                const float hz = k * 16000.0F / kFft;
                const float up = (hz - points[m]) / (points[m + 1] - points[m]);
                const float down = (points[m + 2] - hz) / (points[m + 2] - points[m + 1]);
                filterbank_[m * (kFft / 2 + 1) + k] = std::max(0.0F, std::min(up, down)) * norm;
            }
        }
    }

    static void fft(std::vector<std::complex<float>> & x, const std::vector<std::complex<float>> & twiddle) {
        const size_t n = x.size();
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1;
            for (; j & bit; bit >>= 1) {
                j ^= bit;
            }
            j ^= bit;
            if (i < j) {
                std::swap(x[i], x[j]);
            }
        }
        for (size_t len = 2; len <= n; len <<= 1) {
            for (size_t i = 0; i < n; i += len) {
                for (size_t k = 0; k < len / 2; ++k) {
                    const auto u = x[i + k];
                    const auto v = x[i + k + len / 2] * twiddle[k * (n / len)];
                    x[i + k] = u + v;
                    x[i + k + len / 2] = u - v;
                }
            }
        }
    }

    // [時間, メル] の順 (torch の (1, 128, T) と同じ)
    std::vector<float> log_mel(const std::vector<float> & wave, int64_t frames) const {
        constexpr int64_t pad = (kFft - kHop) / 2;
        const int64_t n = static_cast<int64_t>(wave.size());
        const auto sample = [&](int64_t i) {
            // 前後の折り返し
            if (i < 0) {
                i = -i;
            }
            if (i >= n) {
                i = 2 * (n - 1) - i;
            }
            return i >= 0 && i < n ? wave[static_cast<size_t>(i)] : 0.0F;
        };
        std::vector<float> window(kFft);
        std::vector<std::complex<float>> twiddle(kFft / 2);
        for (int64_t i = 0; i < kFft; ++i) {
            window[i] = 0.5F - 0.5F * std::cos(2.0F * 3.14159265358979F * i / kFft);
        }
        for (int64_t i = 0; i < kFft / 2; ++i) {
            const float angle = -2.0F * 3.14159265358979F * i / kFft;
            twiddle[i] = {std::cos(angle), std::sin(angle)};
        }
        std::vector<float> out(static_cast<size_t>(frames * kMels));
        std::vector<std::complex<float>> buffer(kFft);
        std::vector<float> magnitude(kFft / 2 + 1);
        const int64_t computed = std::max<int64_t>(1, std::min(frames, (n + 2 * pad - kFft) / kHop + 1));
        for (int64_t t = 0; t < computed; ++t) {
            for (int64_t i = 0; i < kFft; ++i) {
                buffer[i] = {sample(t * kHop - pad + i) * window[i], 0.0F};
            }
            fft(buffer, twiddle);
            for (int64_t k = 0; k <= kFft / 2; ++k) {
                magnitude[k] = std::sqrt(std::norm(buffer[k]) + 1e-9F);
            }
            for (int64_t m = 0; m < kMels; ++m) {
                const float * filter = filterbank_.data() + m * (kFft / 2 + 1);
                float sum = 0.0F;
                for (int64_t k = 0; k <= kFft / 2; ++k) {
                    sum += filter[k] * magnitude[k];
                }
                out[static_cast<size_t>(m * frames + t)] = std::log(std::max(sum, 1e-5F));
            }
        }
        for (int64_t t = computed; t < frames; ++t) {
            for (int64_t m = 0; m < kMels; ++m) {
                out[static_cast<size_t>(m * frames + t)] = out[static_cast<size_t>(m * frames + computed - 1)];
            }
        }
        return out;
    }

    // ---- グラフ ----

    ggml_tensor * add_bias(ggml_tensor * x, const std::string & name) const {
        return ggml_add(ctx_, x, ggml_reshape_2d(ctx_, weight(name), x->ne[0], 1));
    }

    // 1x1 畳み込み / 全結合: [in, T] -> [out, T]
    ggml_tensor * dense(ggml_tensor * x, const std::string & prefix) const {
        ggml_tensor * w = weight(prefix + ".weight");
        const int64_t in = x->ne[0];
        w = ggml_reshape_2d(ctx_, w, in, ggml_nelements(w) / in);
        return add_bias(ggml_mul_mat(ctx_, w, x), prefix + ".bias");
    }

    ggml_tensor * layer_norm(ggml_tensor * x, const std::string & prefix) const {
        return add_bias(ggml_mul(ctx_, ggml_norm(ctx_, x, 1e-5F), weight(prefix + ".weight")), prefix + ".bias");
    }

    // [T, in] -> [T, out] (カーネル 3、前後 1 埋め)
    ggml_tensor * conv3(ggml_tensor * x, const std::string & prefix) const {
        ggml_tensor * y = ggml_conv_1d(ctx_, weight(prefix + ".weight"), x, 1, 1, 1);
        ggml_tensor * bias = weight(prefix + ".bias");
        return ggml_add(ctx_, y, ggml_reshape_3d(ctx_, bias, 1, ggml_nelements(bias), 1));
    }

    ggml_tensor * transpose(ggml_tensor * x) const {
        return ggml_cont(ctx_, ggml_transpose(ctx_, x));
    }

    void release() {
        if (allocator_ != nullptr) {
            ggml_gallocr_free(allocator_);
            allocator_ = nullptr;
        }
        if (ctx_ != nullptr) {
            ggml_free(ctx_);
            ctx_ = nullptr;
        }
        frames_ = 0;
    }

    void build(int64_t frames) {
        release();
        ctx_ = ggml_init({8ull * 1024ull * 1024ull, nullptr, true});
        input_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, frames, kMels);
        ggml_set_input(input_);

        ggml_tensor * x = conv3(input_, "input_stack.0");  // [T, 512]
        x = ggml_group_norm(ctx_, ggml_reshape_3d(ctx_, x, frames, 1, kHidden), 4, 1e-5F);
        x = ggml_add(ctx_,
            ggml_mul(ctx_, x, ggml_reshape_3d(ctx_, weight("input_stack.1.weight"), 1, 1, kHidden)),
            ggml_reshape_3d(ctx_, weight("input_stack.1.bias"), 1, 1, kHidden));
        x = ggml_leaky_relu(ctx_, ggml_reshape_2d(ctx_, x, frames, kHidden), 0.01F, false);
        x = transpose(conv3(x, "input_stack.3"));  // [512, T]

        for (int i = 0; i < kLayers; ++i) {
            const std::string net = "net.encoder_layers." + std::to_string(i) + ".conformer.net.";
            ggml_tensor * y = dense(layer_norm(x, net + "0"), net + "2");  // [2048, T]
            ggml_tensor * value = ggml_cont(ctx_, ggml_view_2d(ctx_, y, kInner, frames, y->nb[1], 0));
            ggml_tensor * gate = ggml_cont(ctx_,
                ggml_view_2d(ctx_, y, kInner, frames, y->nb[1], kInner * y->nb[0]));
            y = transpose(ggml_mul(ctx_, value, ggml_sigmoid(ctx_, gate)));  // [T, 1024]
            y = ggml_conv_1d_dw(ctx_,
                ggml_reshape_3d(ctx_, weight(net + "4.conv.weight"), 31, 1, kInner),
                ggml_reshape_3d(ctx_, y, frames, kInner, 1), 1, 15, 1);
            y = transpose(ggml_cont(ctx_, ggml_reshape_2d(ctx_, y, frames, kInner)));  // [1024, T]
            y = add_bias(y, net + "4.conv.bias");
            x = ggml_add(ctx_, x, dense(ggml_silu(ctx_, y), net + "6"));
        }

        x = layer_norm(x, "norm");
        ggml_tensor * v = weight("output_proj.weight_v");  // [512, 360]
        ggml_tensor * scale = ggml_div(ctx_,
            ggml_reshape_2d(ctx_, weight("output_proj.weight_g"), 1, kBins),
            ggml_sqrt(ctx_, ggml_sum_rows(ctx_, ggml_sqr(ctx_, v))));
        ggml_tensor * w = ggml_mul(ctx_, v, ggml_repeat(ctx_, scale, v));
        output_ = ggml_sigmoid(ctx_, add_bias(ggml_mul_mat(ctx_, w, x), "output_proj.bias"));
        ggml_set_output(output_);

        graph_ = ggml_new_graph(ctx_);
        ggml_build_forward_expand(graph_, output_);
        allocator_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(context_->backend()));
        if (allocator_ == nullptr || !ggml_gallocr_alloc_graph(allocator_, graph_)) {
            throw std::runtime_error("failed to allocate FCPE graph");
        }
        frames_ = frames;
    }

    // 最大の前後 4 個で重み付き平均 (torchfcpe の local_argmax)
    static std::vector<float> decode(const std::vector<float> & latent, int64_t frames) {
        constexpr float kThreshold = 0.006F;
        const float low = 1200.0F * std::log2(32.7F / 10.0F);
        const float high = 1200.0F * std::log2(1975.5F / 10.0F);
        std::vector<float> f0(static_cast<size_t>(frames), 0.0F);
        for (int64_t t = 0; t < frames; ++t) {
            const float * row = latent.data() + t * kBins;
            const int64_t best = std::max_element(row, row + kBins) - row;
            if (row[best] <= kThreshold) {
                continue;
            }
            float sum = 0.0F;
            float weighted = 0.0F;
            for (int64_t i = best - 4; i <= best + 4; ++i) {
                const int64_t j = std::clamp<int64_t>(i, 0, kBins - 1);
                sum += row[j];
                weighted += row[j] * (low + (high - low) * j / (kBins - 1));
            }
            f0[static_cast<size_t>(t)] = 10.0F * std::exp2(weighted / sum / 1200.0F);
        }
        return f0;
    }

    std::shared_ptr<engine::core::ExecutionContext> context_;
    std::shared_ptr<engine::core::BackendWeightStore> store_;
    std::unordered_map<std::string, ggml_tensor *> weights_;
    std::vector<float> filterbank_;
    ggml_context * ctx_ = nullptr;
    ggml_gallocr_t allocator_ = nullptr;
    ggml_cgraph * graph_ = nullptr;
    ggml_tensor * input_ = nullptr;
    ggml_tensor * output_ = nullptr;
    int64_t frames_ = 0;
};

}  // namespace engine::models::rvc
