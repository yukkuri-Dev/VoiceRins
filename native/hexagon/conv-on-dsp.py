#!/usr/bin/env python3
"""RVC のデコーダの 1 次元畳み込みを、DSP の畳み込みカーネルで実行する。

Conv1dModule は im2col + mul_mat に展開するが、中間データが大きく遅い。
ggml-hexagon には HMX を使う conv2d カーネルがあるので、高さ 1 の 2 次元畳み込みとして呼ぶ。
8 Gen 3 で 0.4 秒の区間の変換が約 167ms から約 101ms になった。出力の差は約 -60dB。
AUDIOCPP_HEXAGON=1 のときだけ使う。upsample-on-npu.py の後に実行する。
"""
import pathlib
import re
import sys

path = pathlib.Path(sys.argv[1]) / "src/models/rvc/synthesizer.cpp"
source = path.read_text()
if "decoder_conv1d" in source:
    sys.exit(0)

HELPER = """// デコーダの 1 次元畳み込み。Hexagon では im2col + mul_mat ではなく DSP の conv2d カーネルを使う
TensorValue decoder_conv1d(
    engine::core::ModuleBuildContext & ctx,
    const engine::modules::Conv1dConfig & config,
    const TensorValue & x,
    const engine::modules::Conv1dWeights & weights) {
    static const bool hexagon = std::getenv("AUDIOCPP_HEXAGON") != nullptr;
    if (!hexagon) {
        return engine::modules::Conv1dModule(config).build(ctx, x, weights);
    }
    ggml_context * g = ctx.ggml;
    ggml_tensor * input = contiguous(ctx, x).tensor;
    ggml_tensor * weight = weights.weight.tensor;
    if (weight->type != GGML_TYPE_F32) {
        weight = ggml_cast(g, weight, GGML_TYPE_F32);
    }
    ggml_tensor * out = ggml_conv_2d_direct(
        g,
        ggml_reshape_4d(g, weight, weight->ne[0], 1, weight->ne[1], weight->ne[2]),
        ggml_reshape_4d(g, input, input->ne[0], 1, input->ne[1], 1),
        config.stride, 1, config.padding, 0, config.dilation, 1);
    const int64_t frames = out->ne[0];
    const int64_t channels = out->ne[2];
    out = ggml_reshape_3d(g, out, frames, channels, 1);
    if (config.use_bias) {
        out = ggml_add(g, out, ggml_reshape_3d(g, weights.bias.value().tensor, 1, channels, 1));
    }
    return engine::core::wrap_tensor(
        out, engine::core::TensorShape::from_dims({1, channels, frames}), GGML_TYPE_F32);
}

"""

start = source.index("TensorValue resblock1(")
end = source.index("}  // namespace\n\nstruct RvcSynthesizer::State")
region, count = re.subn(
    r"engine::modules::Conv1dModule\((\{[^{}]*\})\)\s*\.build\(ctx, ",
    r"decoder_conv1d(ctx, \1, ",
    source[start:end])
assert count == 6, count
helper_at = source.index("TensorValue source_module(")
source = source[:helper_at] + HELPER + source[helper_at:start] + region + source[end:]

# Hexagon の decoder_conv1d で毎推論 ggml_cast が走らないよう、ロード時にデコーダ畳み込み重みを F32 化する
old_force_f32 = """            tensor.name == "enc_p.emb_pitch.weight";"""
new_force_f32 = """            tensor.name == "enc_p.emb_pitch.weight" ||
            (std::getenv("AUDIOCPP_HEXAGON") != nullptr &&
             tensor.name.rfind("dec.", 0) == 0 &&
             tensor.name.rfind("dec.ups.", 0) != 0);"""
assert source.count(old_force_f32) == 1
source = source.replace(old_force_f32, new_force_f32)

old_folded = """        weights->tensors[prefix + ".weight"] = weights->store->make_from_f32(
            shape_from_vector(tensor.shape),
            storage_type,
            folded);"""
new_folded = """        const auto weight_storage =
            (std::getenv("AUDIOCPP_HEXAGON") != nullptr &&
             prefix.rfind("dec.", 0) == 0 &&
             prefix.rfind("dec.ups.", 0) != 0)
                ? engine::assets::TensorStorageType::F32
                : storage_type;
        weights->tensors[prefix + ".weight"] = weights->store->make_from_f32(
            shape_from_vector(tensor.shape),
            weight_storage,
            folded);"""
assert source.count(old_folded) == 1
source = source.replace(old_folded, new_folded)

path.write_text(source)
