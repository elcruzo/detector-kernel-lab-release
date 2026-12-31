#include <cuda_fp16.h>

typedef INPUT_TYPE input_t;

__device__ float load_value(input_t value) {
    return CONVERT_INPUT;
}

extern "C" __global__ void extract_candidates(
    const input_t* dense, float* boxes, float* scores,
    long long* labels, bool* mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8400) return;
    float best = load_value(dense[4 * 8400 + i]);
    long long label = 0;
    for (int c = 1; c < 80; ++c) {
        float value = load_value(dense[(c + 4) * 8400 + i]);
        if (value > best) {
            best = value;
            label = c;
        }
    }
    float x = load_value(dense[i]);
    float y = load_value(dense[8400 + i]);
    float half_w = load_value(dense[2 * 8400 + i]) / 2.0f;
    float half_h = load_value(dense[3 * 8400 + i]) / 2.0f;
    boxes[4 * i] = x - half_w;
    boxes[4 * i + 1] = y - half_h;
    boxes[4 * i + 2] = x + half_w;
    boxes[4 * i + 3] = y + half_h;
    scores[i] = best;
    labels[i] = label;
    mask[i] = best >= 0.5f;
}
