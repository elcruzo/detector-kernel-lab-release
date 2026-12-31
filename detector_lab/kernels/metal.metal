kernel void direct(device const uchar* src [[buffer(0)]], device OUT* dst [[buffer(1)]],
                   device const Axis* xs [[buffer(2)]], device const Axis* ys [[buffer(3)]],
                   constant Params& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint plane = p.oh * p.ow;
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

kernel void table_planar(device const uchar* src [[buffer(0)]], device OUT* dst [[buffer(1)]],
                         device const Axis* xs [[buffer(2)]], device const Axis* ys [[buffer(3)]],
                         constant Params& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint plane = p.oh * p.ow;
    if (i >= 3 * plane) return;
    int c = i / plane, y = (i % plane) / p.ow, x = i % p.ow;
    float v = p.pad;
    if (inside(p, x, y)) {
        v = sample_channel(src, p, xs[x-p.left], ys[y-p.top], p.bgr ? 2-c : c);
    }
    dst[i] = CONVERT(v * p.scale);
}

kernel void table_pixel(device const uchar* src [[buffer(0)]], device OUT* dst [[buffer(1)]],
                        device const Axis* xs [[buffer(2)]], device const Axis* ys [[buffer(3)]],
                        constant Params& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint plane = p.oh * p.ow;
    if (i >= plane) return;
    int y = i / p.ow, x = i % p.ow;
    bool valid = inside(p, x, y);
    for (int c = 0; c < 3; ++c) {
        float v = p.pad;
        if (valid) v = sample_channel(src, p, xs[x-p.left], ys[y-p.top], p.bgr ? 2-c : c);
        dst[c*plane+i] = CONVERT(v * p.scale);
    }
}

kernel void aligned_planar(device const uchar* src [[buffer(0)]], device OUT* dst [[buffer(1)]],
                           device const Axis* xs [[buffer(2)]], device const Axis* ys [[buffer(3)]],
                           constant Params& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint plane = p.oh * p.ow;
    if (i >= 3 * plane) return;
    int c = i / plane, y = (i % plane) / p.ow, x = i % p.ow;
    float v = p.pad;
    if (inside(p, x, y)) v = aligned_channel(src, p, x, y, p.bgr ? 2-c : c);
    dst[i] = CONVERT(v * p.scale);
}

kernel void aligned_pixel(device const uchar* src [[buffer(0)]], device OUT* dst [[buffer(1)]],
                          device const Axis* xs [[buffer(2)]], device const Axis* ys [[buffer(3)]],
                          constant Params& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint plane = p.oh * p.ow;
    if (i >= plane) return;
    int y = i / p.ow, x = i % p.ow;
    bool valid = inside(p, x, y);
    for (int c = 0; c < 3; ++c) {
        float v = p.pad;
        if (valid) v = aligned_channel(src, p, x, y, p.bgr ? 2-c : c);
        dst[c*plane+i] = CONVERT(v * p.scale);
    }
}

kernel void table_grid(device const uchar* src [[buffer(0)]], device OUT* dst [[buffer(1)]],
                       device const Axis* xs [[buffer(2)]], device const Axis* ys [[buffer(3)]],
                       constant Params& p [[buffer(4)]], uint2 xy [[thread_position_in_grid]]) {
    int x = xy.x, y = xy.y;
    if (x >= p.ow || y >= p.oh) return;
    int plane = p.ow * p.oh, i = y * p.ow + x;
    bool valid = inside(p, x, y);
    for (int c = 0; c < 3; ++c) {
        float v = p.pad;
        if (valid) v = sample_channel(src, p, xs[x-p.left], ys[y-p.top], p.bgr ? 2-c : c);
        dst[c*plane+i] = CONVERT(v * p.scale);
    }
}

kernel void aligned_grid(device const uchar* src [[buffer(0)]], device OUT* dst [[buffer(1)]],
                         device const Axis* xs [[buffer(2)]], device const Axis* ys [[buffer(3)]],
                         constant Params& p [[buffer(4)]], uint2 xy [[thread_position_in_grid]]) {
    int x = xy.x, y = xy.y;
    if (x >= p.ow || y >= p.oh) return;
    int plane = p.ow * p.oh, i = y * p.ow + x;
    bool valid = inside(p, x, y);
    for (int c = 0; c < 3; ++c) {
        float v = p.pad;
        if (valid) v = aligned_channel(src, p, x, y, p.bgr ? 2-c : c);
        dst[c*plane+i] = CONVERT(v * p.scale);
    }
}

kernel void even_grid(device const uchar* src [[buffer(0)]], device OUT* dst [[buffer(1)]],
                      device const Axis* xs [[buffer(2)]], device const Axis* ys [[buffer(3)]],
                      constant Params& p [[buffer(4)]], uint2 xy [[thread_position_in_grid]]) {
    int x = xy.x, y = xy.y;
    if (x >= p.ow || y >= p.oh) return;
    int plane = p.ow * p.oh, i = y * p.ow + x;
    bool valid = inside(p, x, y);
    for (int c = 0; c < 3; ++c) {
        float v = p.pad;
        if (valid) v = even_channel(src, p, x, y, p.bgr ? 2-c : c);
        dst[c*plane+i] = CONVERT(v * p.scale);
    }
}
