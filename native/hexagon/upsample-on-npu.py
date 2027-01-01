#!/usr/bin/env python3
"""RVC の転置畳み込み (CONV_TRANSPOSE_1D) を、NPU が対応する演算に組み替える。

ggml-hexagon は CONV_TRANSPOSE_1D を実行できず CPU に落ちる。
RVC のアップサンプルは kernel = 2 * stride、padding = stride / 2 なので、
行列積で各入力フレームの出力 (2 * stride 個) を作り、後ろ半分を 1 フレームずらして
足せば同じ結果になる。AUDIOCPP_HEXAGON=1 で短い区間を変換するときだけ使う。
組み替えで必要になる、幅の狭い並べ替え (CONT) は CPU で実行させる (backend.cpp)。
"""
import pathlib
import sys

path = pathlib.Path(sys.argv[1]) / "src/models/rvc/synthesizer.cpp"
source = path.read_text()
if "upsample_by_mul_mat" in source:
    sys.exit(0)


def sub(old, new):
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)


sub("TensorValue conv_transpose1d_pytorch_padding(\n", """// x: [1, in, T] -> [1, out, T * stride]。kernel == 2 * stride、padding == stride / 2 のときだけ使える
TensorValue upsample_by_mul_mat(
    engine::core::ModuleBuildContext & ctx,
    const TensorValue & x,
    const engine::modules::ConvTranspose1dWeights & weights,
    ggml_tensor * pretransposed_weight,
    int64_t in_channels,
    int64_t out_channels,
    int64_t stride) {
    ggml_context * g = ctx.ggml;
    ggml_tensor * input = contiguous(ctx, x).tensor;
    const int64_t frames = input->ne[0];
    const int64_t kernel = 2 * stride;

    ggml_tensor * weight = pretransposed_weight;
    if (weight == nullptr) {
        weight = weights.weight.tensor;
        if (weight->type != GGML_TYPE_F32) {
            weight = ggml_cast(g, weight, GGML_TYPE_F32);
        }
        weight = ggml_cont(g, ggml_transpose(g, ggml_reshape_2d(g, weight, kernel * out_channels, in_channels)));
    }
    ggml_tensor * columns = ggml_cont(g, ggml_transpose(g, ggml_reshape_2d(g, input, frames, in_channels)));
    // [kernel * out, T]
    ggml_tensor * product = ggml_reshape_3d(g, ggml_mul_mat(g, weight, columns), kernel, out_channels, frames);

    // カーネルの前半/後半を取り出して時間順に並べる: [stride * T, out]
    const auto half = [&](int64_t offset) {
        ggml_tensor * view = ggml_view_3d(g, product, stride, out_channels, frames,
            product->nb[1], product->nb[2], offset * product->nb[0]);
        return ggml_reshape_2d(g, ggml_cont(g, ggml_permute(g, view, 0, 2, 1, 3)), stride * frames, out_channels);
    };
    ggml_tensor * head = half(0);
    ggml_tensor * tail = half(stride);
    ggml_tensor * zero = ggml_scale(g,
        ggml_cont(g, ggml_view_2d(g, head, stride, out_channels, head->nb[1], 0)), 0.0F);
    ggml_tensor * sum = ggml_add(g, ggml_concat(g, head, zero, 0), ggml_concat(g, zero, tail, 0));
    ggml_tensor * out = ggml_cont(g, ggml_view_2d(g, sum, stride * frames, out_channels,
        sum->nb[1], (stride / 2) * sum->nb[0]));
    out = ggml_reshape_3d(g, out, stride * frames, out_channels, 1);
    out = ggml_add(g, out, ggml_reshape_3d(g, weights.bias.value().tensor, 1, out_channels, 1));
    return engine::core::wrap_tensor(
        out, engine::core::TensorShape::from_dims({1, out_channels, stride * frames}), GGML_TYPE_F32);
}

TensorValue conv_transpose1d_pytorch_padding(
""")

sub("""    int64_t padding) {
    auto raw = engine::modules::ConvTranspose1dModule({""", """    int64_t padding) {
    static const bool hexagon = std::getenv("AUDIOCPP_HEXAGON") != nullptr;
    // 組み替えは中間データが増え、長い音声では DSP に割り当てられなくなるので短い区間だけにする
    constexpr int64_t kMaxElements = 4 * 1000 * 1000;
    if (hexagon && x.shape.dims[2] * stride * out_channels <= kMaxElements &&
        kernel == 2 * stride && stride % 2 == 0 &&
        padding == stride / 2 && x.shape.dims[0] == 1) {
        const auto hex_it = weights.tensors.find(prefix + ".weight.hex_t");
        ggml_tensor * pretransposed = hex_it != weights.tensors.end() ? hex_it->second.tensor : nullptr;
        return upsample_by_mul_mat(
            ctx, x, conv_transpose1d_weights(weights, prefix), pretransposed, in_channels, out_channels, stride);
    }
    auto raw = engine::modules::ConvTranspose1dModule({""")
sub("""        weights->tensors[prefix + ".weight"] = weights->store->make_from_f32(
            shape_from_vector(tensor.shape),
            storage_type,
            folded);
    }""", """        weights->tensors[prefix + ".weight"] = weights->store->make_from_f32(
            shape_from_vector(tensor.shape),
            storage_type,
            folded);
        // Hexagon の upsample_by_mul_mat 用に、ロード時に 1 回だけ転置済み F32 重みを作っておく
        if (std::getenv("AUDIOCPP_HEXAGON") != nullptr &&
            prefix.rfind("dec.ups.", 0) == 0 &&
            tensor.shape.size() == 3) {
            const int64_t in_ch = tensor.shape[0];
            const int64_t cols = tensor.shape[1] * tensor.shape[2];
            std::vector<float> transposed(static_cast<size_t>(in_ch * cols));
            for (int64_t ic = 0; ic < in_ch; ++ic) {
                for (int64_t j = 0; j < cols; ++j) {
                    transposed[static_cast<size_t>(j * in_ch + ic)] = folded[static_cast<size_t>(ic * cols + j)];
                }
            }
            weights->tensors[prefix + ".weight.hex_t"] = weights->store->make_from_f32(
                TensorShape::from_dims({cols, in_ch}),
                engine::assets::TensorStorageType::F32,
                transposed);
        }
    }""")
sub("#include <cstdint>\n", "#include <cstdint>\n#include <cstdlib>\n")
path.write_text(source)

path = pathlib.Path(sys.argv[1]) / "src/framework/core/backend.cpp"
source = path.read_text()
sub("        const bool supported = allowed && ggml_nelements(node) >= min_elements &&\n",
    """        // 先頭の次元が小さいコピーは NPU だと極端に遅いので CPU で行う
        const bool narrow_copy = node->op == GGML_OP_CONT && node->ne[0] < 16;
        const bool supported = allowed && !narrow_copy && ggml_nelements(node) >= min_elements &&
""")
path.write_text(source)
