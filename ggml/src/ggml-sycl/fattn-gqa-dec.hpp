#pragma once

#include "common.hpp"

// GQA-grouped flash-attention decode for 1..4 query tokens (see fattn-gqa-dec.cpp)
bool ggml_sycl_fattn_gqa_decode_supported(const ggml_tensor * dst);
void ggml_sycl_fattn_gqa_decode(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
