#pragma once

// 重みの要らない軽いピッチ抽出。入力は 16 kHz モノラル、10 ms ごとに 1 個の周波数を返す (無声は 0)。

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace engine::models::rvc::light_f0 {

constexpr int kRate = 16000;
constexpr int kHop = 160;
constexpr int kMinLag = kRate / 1100;  // 上限 1100 Hz
constexpr int kMaxLag = kRate / 50;    // 下限 50 Hz
constexpr float kSilenceRms = 0.003F;

// 中心が center の長さ size の区間。範囲外は 0
inline std::vector<float> frame_at(const std::vector<float> & x, int64_t center, int size) {
    std::vector<float> out(static_cast<size_t>(size), 0.0F);
    const int64_t begin = center - size / 2;
    const int64_t from = std::max<int64_t>(0, -begin);
    const int64_t to = std::min<int64_t>(size, static_cast<int64_t>(x.size()) - begin);
    for (int64_t i = from; i < to; ++i) {
        out[static_cast<size_t>(i)] = x[static_cast<size_t>(begin + i)];
    }
    return out;
}

inline float rms(const std::vector<float> & frame) {
    float sum = 0.0F;
    for (float v : frame) {
        sum += v * v;
    }
    return std::sqrt(sum / static_cast<float>(frame.size()));
}

inline float dot(const float * a, const float * b, int n) {
#pragma clang fp reassociate(on)  // 総和を SIMD 化できるようにする
    float sum = 0.0F;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// 放物線で山 (谷) の位置を補間する
inline float refine(const std::vector<float> & v, int i) {
    if (i <= 0 || i + 1 >= static_cast<int>(v.size())) {
        return static_cast<float>(i);
    }
    const float denom = v[i - 1] - 2.0F * v[i] + v[i + 1];
    return std::abs(denom) < 1e-12F ? static_cast<float>(i) : i + 0.5F * (v[i - 1] - v[i + 1]) / denom;
}

// 前後 1 個ずつの中央値。単発の飛びを消す
inline void smooth(std::vector<float> & f0) {
    const std::vector<float> src = f0;
    for (size_t i = 1; i + 1 < src.size(); ++i) {
        const float a = src[i - 1], b = src[i], c = src[i + 1];
        f0[i] = std::max(std::min(a, b), std::min(std::max(a, b), c));
    }
}

// YIN (de Cheveigne & Kawahara 2002)
inline std::vector<float> yin(const std::vector<float> & x) {
    constexpr int kWindow = 640;
    constexpr float kThreshold = 0.15F;
    constexpr float kUnvoiced = 0.35F;
    const int64_t frames = static_cast<int64_t>(x.size()) / kHop + 1;
    std::vector<float> f0(static_cast<size_t>(frames), 0.0F);
    std::vector<float> d(kMaxLag + 1, 1.0F);
    for (int64_t t = 0; t < frames; ++t) {
        const auto frame = frame_at(x, t * kHop, kWindow + kMaxLag);
        if (rms(frame) < kSilenceRms) {
            continue;
        }
        const float * p = frame.data();
        const float base = dot(p, p, kWindow);
        float shifted = base;
        float running = 0.0F;
        for (int lag = 1; lag <= kMaxLag; ++lag) {
            shifted += p[lag + kWindow - 1] * p[lag + kWindow - 1] - p[lag - 1] * p[lag - 1];
            const float diff = std::max(0.0F, base + shifted - 2.0F * dot(p, p + lag, kWindow));
            running += diff;
            d[lag] = running > 0.0F ? diff * lag / running : 1.0F;
        }
        int best = -1;
        for (int lag = kMinLag; lag < kMaxLag; ++lag) {
            if (d[lag] < kThreshold) {
                while (lag + 1 < kMaxLag && d[lag + 1] < d[lag]) {
                    ++lag;
                }
                best = lag;
                break;
            }
        }
        if (best < 0) {
            best = static_cast<int>(std::min_element(d.begin() + kMinLag, d.begin() + kMaxLag) - d.begin());
        }
        if (d[best] < kUnvoiced) {
            f0[static_cast<size_t>(t)] = kRate / refine(d, best);
        }
    }
    smooth(f0);
    return f0;
}

// 窓の自己相関で正規化した自己相関法 (Boersma 1993、Praat の方式を簡略化)
inline std::vector<float> pm(const std::vector<float> & x) {
    constexpr int kWindow = 960;  // 60 ms
    constexpr float kVoicing = 0.45F;
    constexpr float kOctaveCost = 0.02F;
    std::vector<float> window(kWindow);
    for (int i = 0; i < kWindow; ++i) {
        window[i] = 0.5F - 0.5F * std::cos(2.0F * 3.14159265F * i / (kWindow - 1));
    }
    std::vector<float> window_ac(kMaxLag + 2);
    for (int lag = 0; lag <= kMaxLag + 1; ++lag) {
        window_ac[lag] = dot(window.data(), window.data() + lag, kWindow - lag);
    }
    const int64_t frames = static_cast<int64_t>(x.size()) / kHop + 1;
    std::vector<float> f0(static_cast<size_t>(frames), 0.0F);
    std::vector<float> r(kMaxLag + 2, 0.0F);
    for (int64_t t = 0; t < frames; ++t) {
        auto frame = frame_at(x, t * kHop, kWindow);
        if (rms(frame) < kSilenceRms) {
            continue;
        }
        float mean = 0.0F;
        for (float v : frame) {
            mean += v;
        }
        mean /= kWindow;
        for (int i = 0; i < kWindow; ++i) {
            frame[i] = (frame[i] - mean) * window[i];
        }
        const float energy = dot(frame.data(), frame.data(), kWindow);
        if (energy <= 0.0F) {
            continue;
        }
        for (int lag = kMinLag - 1; lag <= kMaxLag + 1; ++lag) {
            r[lag] = dot(frame.data(), frame.data() + lag, kWindow - lag) / energy * window_ac[0] / window_ac[lag];
        }
        int best = -1;
        float best_score = -1e9F;
        for (int lag = kMinLag; lag <= kMaxLag; ++lag) {
            if (r[lag] > r[lag - 1] && r[lag] >= r[lag + 1]) {
                const float score = r[lag] - kOctaveCost * std::log2(static_cast<float>(lag) / kMinLag);
                if (score > best_score) {
                    best_score = score;
                    best = lag;
                }
            }
        }
        if (best > 0 && r[best] > kVoicing) {
            f0[static_cast<size_t>(t)] = kRate / refine(r, best);
        }
    }
    smooth(f0);
    return f0;
}

}  // namespace engine::models::rvc::light_f0
