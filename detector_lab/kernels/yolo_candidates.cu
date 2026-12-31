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

extern "C" __global__ void prepare_offsets(
    const float* boxes, const long long* labels,
    const bool* mask, float* offset_boxes) {
    __shared__ float maxima[256];
    int t = threadIdx.x;
    float maximum = -3.402823466e+38F;
    for (int i = t; i < 8400; i += 256) {
        if (mask[i]) {
            for (int j = 0; j < 4; ++j) maximum = fmaxf(maximum, boxes[4 * i + j]);
        }
    }
    maxima[t] = maximum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride /= 2) {
        if (t < stride) maxima[t] = fmaxf(maxima[t], maxima[t + stride]);
        __syncthreads();
    }
    for (int i = t; i < 8400; i += 256) {
        if (mask[i]) {
            float offset = static_cast<float>(labels[i]) * (maxima[0] + 1.0f);
            for (int j = 0; j < 4; ++j) offset_boxes[4 * i + j] = boxes[4 * i + j] + offset;
        }
    }
}

extern "C" __global__ void gather_detections(
    const float* boxes, const float* scores, const long long* labels,
    const long long* candidates, const long long* selected,
    float* out_boxes, float* out_scores, long long* out_labels, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    long long source = candidates[selected[i]];
    for (int j = 0; j < 4; ++j) out_boxes[4 * i + j] = boxes[4 * source + j];
    out_scores[i] = scores[source];
    out_labels[i] = labels[source];
}
