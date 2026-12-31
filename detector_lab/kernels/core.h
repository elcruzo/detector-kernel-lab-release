struct Params {
    int ih, iw, oh, ow, rh, rw, top, left, bgr;
    float pad, scale;
    int step_x, step_y;
};

struct Axis {
    int base;
    float weight;
};

INLINE Axis coordinate(int position, int input, int resized) {
    COORD_T value = ((COORD_T)position + (COORD_T)0.5) * input / resized - (COORD_T)0.5;
    if (value < 0) value = 0;
    Axis a;
    a.base = (int)value;
    a.weight = (float)(value - a.base);
    return a;
}

INLINE float sample_channel(SPACE const unsigned char* src, Params p,
                            Axis x, Axis y, int channel) {
    int x1 = x.base + 1 < p.iw ? x.base + 1 : p.iw - 1;
    int y1 = y.base + 1 < p.ih ? y.base + 1 : p.ih - 1;
    float a = src[(y.base * p.iw + x.base) * 3 + channel];
    float b = src[(y.base * p.iw + x1) * 3 + channel];
    float c = src[(y1 * p.iw + x.base) * 3 + channel];
    float d = src[(y1 * p.iw + x1) * 3 + channel];
    float upper = a * (1.0f - x.weight) + b * x.weight;
    float lower = c * (1.0f - x.weight) + d * x.weight;
    return upper * (1.0f - y.weight) + lower * y.weight;
}

INLINE bool inside(Params p, int x, int y) {
    return x >= p.left && x < p.left + p.rw && y >= p.top && y < p.top + p.rh;
}

INLINE float aligned_channel(SPACE const unsigned char* src, Params p, int x, int y, int channel) {
    int sx = (x - p.left) * p.step_x + p.step_x / 2;
    int sy = (y - p.top) * p.step_y + p.step_y / 2;
    return (float)src[(sy * p.iw + sx) * 3 + channel];
}

INLINE float even_channel(SPACE const unsigned char* src, Params p, int x, int y, int channel) {
    int sx = (x - p.left) * p.step_x + p.step_x / 2 - 1;
    int sy = (y - p.top) * p.step_y + p.step_y / 2 - 1;
    int i = (sy * p.iw + sx) * 3 + channel;
    int row = p.iw * 3;
    int sum = (int)src[i] + (int)src[i+3] + (int)src[i+row] + (int)src[i+row+3];
    return (float)sum * 0.25f;
}
