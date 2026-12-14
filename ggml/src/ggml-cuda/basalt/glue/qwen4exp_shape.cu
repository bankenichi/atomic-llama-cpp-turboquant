// Glue (round L, row 3 of the Basalt port, src/basalt/PORTED.md): the pack shapes Basalt's qwen4exp kernels are compiled
// for (include/basalt/models/qwen4exp/shape.hpp, a C++20 header) for ggml-cuda's C++17 glue (basalt-hc.cu): the index
// of the compiled shape whose widths are an op's, and the shape the kernels launch with next. Written for the fork by an
// AI agent (Claude Opus 5.5); no Basalt code here.
#include "basalt/models/qwen4exp/shape.hpp"

namespace ggml_basalt_glue {

// the index in kShapes of the shape of this hidden size and hyper-connection rank, -1 when none is compiled
int qwen4exp_shape_index(int embd, int lr) {
    namespace bq = basalt::models::qwen4exp;
    for (int i = 0; i < bq::kShapeCount; ++i) {
        if (bq::kShapes[i].embd == embd && bq::kShapes[i].lr == lr) {
            return i;
        }
    }
    return -1;
}

// the shape the next launches of the shape-dispatched kernels run with (Basalt: the loaded pack's, one model a process)
void qwen4exp_set_shape(int index) {
    basalt::models::qwen4exp::active_shape_index_ref() = index;
}

}  // namespace ggml_basalt_glue
