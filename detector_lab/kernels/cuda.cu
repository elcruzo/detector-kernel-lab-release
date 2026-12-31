extern "C" __global__ void direct(const unsigned char* src, OUT* dst, const Axis* xs,
                                  const Axis* ys, const Params* params) {
    Params p = *params;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned plane = p.oh * p.ow;
    if (i >= 3 * plane) return;
    int c = i / plane, y = (i % plane) / p.ow, x = i % p.ow;
    float v = p.pad;
    if (inside(p, x, y)) {
        Axis ax = coordinate(x - p.left, p.iw, p.rw);
        Axis ay = coordinate(y - p.top, p.ih, p.rh);
        v = sample_channel(src, p, ax, ay, p.bgr ? 2-c : c);
    }
    dst[i] = CONVERT(v * p.scale);
}

extern "C" __global__ void table_planar(const unsigned char* src, OUT* dst, const Axis* xs,
                                       const Axis* ys, const Params* params) {
    Params p = *params;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned plane = p.oh * p.ow;
    if (i >= 3 * plane) return;
    int c = i / plane, y = (i % plane) / p.ow, x = i % p.ow;
    float v = p.pad;
    if (inside(p, x, y)) {
        v = sample_channel(src, p, xs[x-p.left], ys[y-p.top], p.bgr ? 2-c : c);
    }
    dst[i] = CONVERT(v * p.scale);
}

extern "C" __global__ void table_pixel(const unsigned char* src, OUT* dst, const Axis* xs,
                                       const Axis* ys, const Params* params) {
    Params p = *params;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned plane = p.oh * p.ow;
    if (i >= plane) return;
    int y = i / p.ow, x = i % p.ow;
    bool valid = inside(p, x, y);
    for (int c = 0; c < 3; ++c) {
        float v = p.pad;
        if (valid) v = sample_channel(src, p, xs[x-p.left], ys[y-p.top], p.bgr ? 2-c : c);
        dst[c*plane+i] = CONVERT(v * p.scale);
    }
}

extern "C" __global__ void aligned_planar(const unsigned char* src, OUT* dst, const Axis* xs,
                                          const Axis* ys, const Params* params) {
    Params p = *params;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned plane = p.oh * p.ow;
    if (i >= 3 * plane) return;
    int c = i / plane, y = (i % plane) / p.ow, x = i % p.ow;
    float v = p.pad;
    if (inside(p, x, y)) v = aligned_channel(src, p, x, y, p.bgr ? 2-c : c);
    dst[i] = CONVERT(v * p.scale);
}

extern "C" __global__ void aligned_pixel(const unsigned char* src, OUT* dst, const Axis* xs,
                                         const Axis* ys, const Params* params) {
    Params p = *params;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned plane = p.oh * p.ow;
    if (i >= plane) return;
    int y = i / p.ow, x = i % p.ow;
    bool valid = inside(p, x, y);
    for (int c = 0; c < 3; ++c) {
        float v = p.pad;
        if (valid) v = aligned_channel(src, p, x, y, p.bgr ? 2-c : c);
        dst[c*plane+i] = CONVERT(v * p.scale);
    }
}

extern "C" __global__ void table_grid(const unsigned char* src, OUT* dst, const Axis* xs,
                                       const Axis* ys, const Params* params) {
    Params p = *params;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.ow || y >= p.oh) return;
    int plane = p.ow * p.oh, i = y * p.ow + x;
    bool valid = inside(p, x, y);
    for (int c = 0; c < 3; ++c) {
        float v = p.pad;
        if (valid) v = sample_channel(src, p, xs[x-p.left], ys[y-p.top], p.bgr ? 2-c : c);
        dst[c*plane+i] = CONVERT(v * p.scale);
    }
}

extern "C" __global__ void aligned_grid(const unsigned char* src, OUT* dst, const Axis* xs,
                                         const Axis* ys, const Params* params) {
    Params p = *params;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.ow || y >= p.oh) return;
    int plane = p.ow * p.oh, i = y * p.ow + x;
    bool valid = inside(p, x, y);
    for (int c = 0; c < 3; ++c) {
        float v = p.pad;
        if (valid) v = aligned_channel(src, p, x, y, p.bgr ? 2-c : c);
        dst[c*plane+i] = CONVERT(v * p.scale);
    }
}

extern "C" __global__ void even_grid(const unsigned char* src, OUT* dst, const Axis* xs,
                                      const Axis* ys, const Params* params) {
    Params p = *params;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.ow || y >= p.oh) return;
    int plane = p.ow * p.oh, i = y * p.ow + x;
    bool valid = inside(p, x, y);
    for (int c = 0; c < 3; ++c) {
        float v = p.pad;
        if (valid) v = even_channel(src, p, x, y, p.bgr ? 2-c : c);
        dst[c*plane+i] = CONVERT(v * p.scale);
    }
}
