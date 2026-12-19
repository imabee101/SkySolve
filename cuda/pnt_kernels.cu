// CUDA 13.5 PTX training kernels for SkySolve Physics-Gated Perception Micro-Nets (RTX 4090 sm_89).
extern "C" {

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float sigf(float x) {
    float c = clampf(x, -20.0f, 20.0f);
    return 1.0f / (1.0f + expf(-c));
}

__device__ __forceinline__ float siluf(float x) {
    return x * sigf(x);
}

__device__ __forceinline__ float dsiluf(float x) {
    float s = sigf(x);
    return s * (1.0f + x * (1.0f - s));
}

__global__ void zero_buf(float* buf, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = 0.0f;
}

__global__ void adamw_step(
    float* w,
    const float* grad,
    float* m,
    float* v,
    int n,
    float lr,
    float beta1,
    float beta2,
    float bc1,
    float bc2,
    float wd,
    float inv_batch
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = clampf(grad[i] * inv_batch, -5.0f, 5.0f);
    float mi = beta1 * m[i] + (1.0f - beta1) * g;
    float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi / bc1;
    float v_hat = vi / bc2;
    w[i] = w[i] * (1.0f - lr * wd) - lr * m_hat / (sqrtf(v_hat) + 1e-8f);
}

// ---------------------------------------------------------------------------
// 1. StarPatchNet: 52 -> 32 (SiLU) -> 16 (SiLU) -> 3
//    Target y[3]: [is_celestial (0/1), dx_px, dy_px]
//    Params layout (2275 floats):
//      W1[32*52]=1664, b1[32], W2[16*32]=512, b2[16], W3[3*16]=48, b3[3]
// ---------------------------------------------------------------------------
__global__ void train_starpatch_batch(
    const float* __restrict__ x_all,
    const float* __restrict__ y_all,
    const int* __restrict__ indices,
    int batch_size,
    const float* __restrict__ p,
    float* __restrict__ dp,
    float* __restrict__ loss_acc
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;
    int idx = indices[tid];
    const float* x = x_all + idx * 52;
    const float* y = y_all + idx * 3;

    const float* W1 = p;
    const float* b1 = W1 + 1664;
    const float* W2 = b1 + 32;
    const float* b2 = W2 + 512;
    const float* W3 = b2 + 16;
    const float* b3 = W3 + 48;

    float* dW1 = dp;
    float* db1 = dW1 + 1664;
    float* dW2 = db1 + 32;
    float* db2 = dW2 + 512;
    float* dW3 = db2 + 16;
    float* db3 = dW3 + 48;

    float z1[32], h1[32];
    for (int o = 0; o < 32; ++o) {
        float acc = b1[o];
        const float* r = W1 + o * 52;
        for (int i = 0; i < 52; ++i) acc += r[i] * x[i];
        z1[o] = acc;
        h1[o] = siluf(acc);
    }

    float z2[16], h2[16];
    for (int o = 0; o < 16; ++o) {
        float acc = b2[o];
        const float* r = W2 + o * 32;
        for (int i = 0; i < 32; ++i) acc += r[i] * h1[i];
        z2[o] = acc;
        h2[o] = siluf(acc);
    }

    float out[3];
    for (int o = 0; o < 3; ++o) {
        float acc = b3[o];
        const float* r = W3 + o * 16;
        for (int i = 0; i < 16; ++i) acc += r[i] * h2[i];
        out[o] = acc;
    }

    float prob = sigf(out[0]);
    float t_cls = y[0];
    // Weight false-positives slightly higher (1.35x) to guarantee ~0 false-star locks
    float w_cls = (t_cls > 0.5f) ? 1.0f : 1.35f;
    float d_out0 = w_cls * (prob - t_cls);
    float bce = -w_cls * (t_cls * logf(fmaxf(prob, 1e-7f)) + (1.0f - t_cls) * logf(fmaxf(1.0f - prob, 1e-7f)));

    float th1 = tanhf(clampf(out[1], -8.0f, 8.0f));
    float th2 = tanhf(clampf(out[2], -8.0f, 8.0f));
    float pred_dx = 0.75f * th1;
    float pred_dy = 0.75f * th2;

    float d_out1 = 0.0f, d_out2 = 0.0f, reg_loss = 0.0f;
    if (t_cls > 0.5f) {
        float ex = pred_dx - y[1];
        float ey = pred_dy - y[2];
        reg_loss = 4.0f * (ex * ex + ey * ey);
        d_out1 = 8.0f * ex * 0.75f * (1.0f - th1 * th1);
        d_out2 = 8.0f * ey * 0.75f * (1.0f - th2 * th2);
    }
    atomicAdd(loss_acc, bce + reg_loss);

    float dout[3] = {d_out0, d_out1, d_out2};
    float dh2[16];
    for (int i = 0; i < 16; ++i) dh2[i] = 0.0f;
    for (int o = 0; o < 3; ++o) {
        atomicAdd(db3 + o, dout[o]);
        for (int i = 0; i < 16; ++i) {
            atomicAdd(dW3 + o * 16 + i, dout[o] * h2[i]);
            dh2[i] += W3[o * 16 + i] * dout[o];
        }
    }

    float dh1[32];
    for (int i = 0; i < 32; ++i) dh1[i] = 0.0f;
    for (int o = 0; o < 16; ++o) {
        float dz2 = dh2[o] * dsiluf(z2[o]);
        atomicAdd(db2 + o, dz2);
        for (int i = 0; i < 32; ++i) {
            atomicAdd(dW2 + o * 32 + i, dz2 * h1[i]);
            dh1[i] += W2[o * 32 + i] * dz2;
        }
    }

    for (int o = 0; o < 32; ++o) {
        float dz1 = dh1[o] * dsiluf(z1[o]);
        atomicAdd(db1 + o, dz1);
        for (int i = 0; i < 52; ++i) {
            atomicAdd(dW1 + o * 52 + i, dz1 * x[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. ImuMotionNet: 24 -> 48 (SiLU) -> 32 (SiLU) -> 5
//    Target y[2]: [regime_id (0,1,2 as float), speed_mps]
//    Params layout (2933 floats):
//      W1[48*24]=1152, b1[48], W2[32*48]=1536, b2[32], W3[5*32]=160, b3[5]
// ---------------------------------------------------------------------------
__global__ void train_imu_batch(
    const float* __restrict__ x_all,
    const float* __restrict__ y_all,
    const int* __restrict__ indices,
    int batch_size,
    const float* __restrict__ p,
    float* __restrict__ dp,
    float* __restrict__ loss_acc
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;
    int idx = indices[tid];
    const float* x = x_all + idx * 24;
    int cls = (int)(y_all[idx * 2 + 0] + 0.5f);
    float v_gt = y_all[idx * 2 + 1];

    const float* W1 = p;
    const float* b1 = W1 + 1152;
    const float* W2 = b1 + 48;
    const float* b2 = W2 + 1536;
    const float* W3 = b2 + 32;
    const float* b3 = W3 + 160;

    float* dW1 = dp;
    float* db1 = dW1 + 1152;
    float* dW2 = db1 + 48;
    float* db2 = dW2 + 1536;
    float* dW3 = db2 + 32;
    float* db3 = dW3 + 160;

    float z1[48], h1[48];
    for (int o = 0; o < 48; ++o) {
        float acc = b1[o];
        const float* r = W1 + o * 24;
        for (int i = 0; i < 24; ++i) acc += r[i] * x[i];
        z1[o] = acc;
        h1[o] = siluf(acc);
    }

    float z2[32], h2[32];
    for (int o = 0; o < 32; ++o) {
        float acc = b2[o];
        const float* r = W2 + o * 48;
        for (int i = 0; i < 48; ++i) acc += r[i] * h1[i];
        z2[o] = acc;
        h2[o] = siluf(acc);
    }

    float out[5];
    for (int o = 0; o < 5; ++o) {
        float acc = b3[o];
        const float* r = W3 + o * 32;
        for (int i = 0; i < 32; ++i) acc += r[i] * h2[i];
        out[o] = acc;
    }

    float mx = fmaxf(out[0], fmaxf(out[1], out[2]));
    float e0 = expf(out[0] - mx), e1 = expf(out[1] - mx), e2 = expf(out[2] - mx);
    float es = e0 + e1 + e2;
    float pr[3] = {e0 / es, e1 / es, e2 / es};

    float ce = -logf(fmaxf(pr[cls], 1e-7f));
    float dout[5];
    dout[0] = pr[0] - (cls == 0 ? 1.0f : 0.0f);
    dout[1] = pr[1] - (cls == 1 ? 1.0f : 0.0f);
    dout[2] = pr[2] - (cls == 2 ? 1.0f : 0.0f);

    float v_pred = fmaxf(siluf(out[3]), 0.0f);
    float dv_raw = (siluf(out[3]) > 0.0f) ? dsiluf(out[3]) : 0.05f * dsiluf(out[3]);
    float ls = clampf(out[4], -3.5f, 2.5f);
    float inv_var = expf(-2.0f * ls);
    float err = v_pred - v_gt;
    float nll = 0.5f * err * err * inv_var + ls + 0.25f * err * err;

    dout[3] = (err * inv_var + 0.5f * err) * dv_raw;
    dout[4] = (out[4] > -3.5f && out[4] < 2.5f) ? (1.0f - err * err * inv_var) * 0.35f : 0.0f;

    atomicAdd(loss_acc, ce + nll);

    float dh2[32];
    for (int i = 0; i < 32; ++i) dh2[i] = 0.0f;
    for (int o = 0; o < 5; ++o) {
        atomicAdd(db3 + o, dout[o]);
        for (int i = 0; i < 32; ++i) {
            atomicAdd(dW3 + o * 32 + i, dout[o] * h2[i]);
            dh2[i] += W3[o * 32 + i] * dout[o];
        }
    }

    float dh1[48];
    for (int i = 0; i < 48; ++i) dh1[i] = 0.0f;
    for (int o = 0; o < 32; ++o) {
        float dz2 = dh2[o] * dsiluf(z2[o]);
        atomicAdd(db2 + o, dz2);
        for (int i = 0; i < 48; ++i) {
            atomicAdd(dW2 + o * 48 + i, dz2 * h1[i]);
            dh1[i] += W2[o * 48 + i] * dz2;
        }
    }

    for (int o = 0; o < 48; ++o) {
        float dz1 = dh1[o] * dsiluf(z1[o]);
        atomicAdd(db1 + o, dz1);
        for (int i = 0; i < 24; ++i) {
            atomicAdd(dW1 + o * 24 + i, dz1 * x[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. SkyDomeNet:
//    l1: 8 -> 24 (192 + 24 = 216)
//    l2: 72 -> 24 (1728 + 24 = 1752)
//    mask: 24 -> 1 (24 + 1 = 25)
//    g1: 52 -> 48 (2496 + 48 = 2544)
//    g2: 48 -> 4 (192 + 4 = 196)
//    Total params = 4733 floats.
//    Workspace per batch item:
//      z1[128*24], h1[128*24], z2[128*24], h2[128*24], dh1[128*24], dh2[128*24] = 6 * 3072 = 18432 floats
// ---------------------------------------------------------------------------
__global__ void train_skydome_batch(
    const float* __restrict__ x_all,    // [N, 128, 8]
    const float* __restrict__ m_gt_all, // [N, 128]
    const float* __restrict__ s_gt_all, // [N, 3]
    const int* __restrict__ indices,
    int batch_size,
    const float* __restrict__ p,
    float* __restrict__ dp,
    float* __restrict__ ws_all,         // [batch_size, 18432]
    float* __restrict__ loss_acc
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float s_dp[4733];
    for (int i = threadIdx.x; i < 4733; i += blockDim.x) {
        s_dp[i] = 0.0f;
    }
    __syncthreads();

    if (tid < batch_size) {
    int idx = indices[tid];
    const float* x = x_all + idx * (128 * 8);
    const float* m_gt = m_gt_all + idx * 128;
    const float* s_gt = s_gt_all + idx * 3;

    float* ws = ws_all + tid * 18432;
    float* z1 = ws;
    float* h1 = z1 + 3072;
    float* z2 = h1 + 3072;
    float* h2 = z2 + 3072;
    float* dh1 = h2 + 3072;
    float* dh2 = dh1 + 3072;

    const float* W1 = p;               const float* b1 = W1 + 192;
    const float* W2 = b1 + 24;         const float* b2 = W2 + 1728;
    const float* Wm = b2 + 24;         const float* bm = Wm + 24;
    const float* Wg1 = bm + 1;         const float* bg1 = Wg1 + 2496;
    const float* Wg2 = bg1 + 48;       const float* bg2 = Wg2 + 192;

    float* dW1 = s_dp;                 float* db1 = dW1 + 192;
    float* dW2 = db1 + 24;             float* db2 = dW2 + 1728;
    float* dWm = db2 + 24;             float* dbm = dWm + 24;
    float* dWg1 = dbm + 1;             float* dbg1 = dWg1 + 2496;
    float* dWg2 = dbg1 + 48;           float* dbg2 = dWg2 + 192;

    // Layer 1
    for (int b = 0; b < 128; ++b) {
        const float* xb = x + b * 8;
        float* z1b = z1 + b * 24;
        float* h1b = h1 + b * 24;
        for (int c = 0; c < 24; ++c) {
            dh1[b * 24 + c] = 0.0f;
            dh2[b * 24 + c] = 0.0f;
        }
        if (xb[4] > 0.01f) {
            for (int o = 0; o < 24; ++o) {
                float acc = b1[o];
                const float* r = W1 + o * 8;
                for (int i = 0; i < 8; ++i) acc += r[i] * xb[i];
                z1b[o] = acc;
                h1b[o] = siluf(acc);
            }
        } else {
            for (int o = 0; o < 24; ++o) { z1b[o] = 0.0f; h1b[o] = 0.0f; }
        }
    }

    // Layer 2 + Mask
    float w[128];
    float sig_m[128];
    float bce_sum = 0.0f;
    float cov_cnt = 0.0f;

    for (int el = 0; el < 8; ++el) {
        for (int az = 0; az < 16; ++az) {
            int b = el * 16 + az;
            float cov = x[b * 8 + 4];
            float* z2b = z2 + b * 24;
            float* h2b = h2 + b * 24;
            if (cov <= 0.01f) {
                w[b] = 0.0f;
                sig_m[b] = 0.0f;
                for (int o = 0; o < 24; ++o) { z2b[o] = 0.0f; h2b[o] = 0.0f; }
                continue;
            }
            cov_cnt += 1.0f;
            int az_l = el * 16 + ((az + 15) & 15);
            int az_r = el * 16 + ((az + 1) & 15);
            int el_d = (el > 0 ? el - 1 : 0) * 16 + az;
            int el_u = (el < 7 ? el + 1 : 7) * 16 + az;

            float cat[72];
            for (int c = 0; c < 24; ++c) {
                cat[c] = h1[b * 24 + c];
                cat[24 + c] = 0.5f * (h1[az_l * 24 + c] + h1[az_r * 24 + c]);
                cat[48 + c] = 0.5f * (h1[el_d * 24 + c] + h1[el_u * 24 + c]);
            }
            for (int o = 0; o < 24; ++o) {
                float acc = b2[o];
                const float* r = W2 + o * 72;
                for (int i = 0; i < 72; ++i) acc += r[i] * cat[i];
                z2b[o] = acc;
                h2b[o] = siluf(acc);
            }
            float ml = bm[0];
            for (int i = 0; i < 24; ++i) ml += Wm[i] * h2b[i];
            float sm = sigf(ml);
            sig_m[b] = sm;
            w[b] = sm * cov;
            float tgt = m_gt[b];
            bce_sum += -(tgt * logf(fmaxf(sm, 1e-7f)) + (1.0f - tgt) * logf(fmaxf(1.0f - sm, 1e-7f)));
        }
    }

    // Global pool
    float pool[52];
    int argmax_b[24];
    for (int c = 0; c < 24; ++c) {
        pool[c] = 0.0f;
        pool[24 + c] = -1e4f;
        argmax_b[c] = -1;
    }
    float w_sum = 0.0f;
    float dir_acc[3] = {0.0f, 0.0f, 0.0f};

    for (int b = 0; b < 128; ++b) {
        float wb = w[b];
        if (wb <= 1e-5f) continue;
        w_sum += wb;
        for (int c = 0; c < 24; ++c) {
            float wh = wb * h2[b * 24 + c];
            pool[c] += wh;
            if (wh > pool[24 + c]) {
                pool[24 + c] = wh;
                argmax_b[c] = b;
            }
        }
        float lum_f = clampf(x[b * 8 + 0], -3.0f, 4.0f) + 3.1f;
        float lw = wb * lum_f;
        dir_acc[0] += lw * x[b * 8 + 5];
        dir_acc[1] += lw * x[b * 8 + 6];
        dir_acc[2] += lw * x[b * 8 + 7];
    }
    if (w_sum > 1e-4f) {

    for (int c = 0; c < 24; ++c) {
        pool[c] /= w_sum;
        if (argmax_b[c] < 0) pool[24 + c] = 0.0f;
    }
    float dn = fmaxf(sqrtf(dir_acc[0]*dir_acc[0] + dir_acc[1]*dir_acc[1] + dir_acc[2]*dir_acc[2]), 1e-6f);
    pool[48] = dir_acc[0] / dn;
    pool[49] = dir_acc[1] / dn;
    pool[50] = dir_acc[2] / dn;
    pool[51] = cov_cnt / 128.0f;

    float zg1[48], gmid[48];
    for (int o = 0; o < 48; ++o) {
        float acc = bg1[o];
        const float* r = Wg1 + o * 52;
        for (int i = 0; i < 52; ++i) acc += r[i] * pool[i];
        zg1[o] = acc;
        gmid[o] = siluf(acc);
    }
    float gout[4];
    for (int o = 0; o < 4; ++o) {
        float acc = bg2[o];
        const float* r = Wg2 + o * 48;
        for (int i = 0; i < 48; ++i) acc += r[i] * gmid[i];
        gout[o] = acc;
    }

    float r0 = gout[0], r1 = gout[1], r2 = gout[2];
    float rn = fmaxf(sqrtf(r0*r0 + r1*r1 + r2*r2), 1e-5f);
    float s0 = r0 / rn, s1 = r1 / rn, s2 = r2 / rn;

    float e0 = s0 - s_gt[0], e1 = s1 - s_gt[1], e2 = s2 - s_gt[2];
    float e2_sq = e0*e0 + e1*e1 + e2*e2;

    float ls = clampf(gout[3], -4.5f, 0.8f);
    float inv_var = expf(-2.0f * ls);
    float reg_norm = 0.01f * (rn - 1.0f) * (rn - 1.0f);
    float mask_loss = 0.45f * (bce_sum / fmaxf(cov_cnt, 1.0f));
    float sun_loss = 2.5f * e2_sq + 0.30f * (0.5f * e2_sq * inv_var + ls) + reg_norm;

    atomicAdd(loss_acc, sun_loss + mask_loss);

    // Backprop through gout
    float scale_e = 2.0f * (2.5f + 0.15f * inv_var);
    float ds0 = scale_e * e0, ds1 = scale_e * e1, ds2 = scale_e * e2;
    float dot_ds_s = ds0 * s0 + ds1 * s1 + ds2 * s2;
    float drn = 0.02f * (rn - 1.0f);
    float dgout[4];
    dgout[0] = (ds0 - s0 * dot_ds_s) / rn + drn * s0;
    dgout[1] = (ds1 - s1 * dot_ds_s) / rn + drn * s1;
    dgout[2] = (ds2 - s2 * dot_ds_s) / rn + drn * s2;
    dgout[3] = (gout[3] > -4.5f && gout[3] < 0.8f) ? 0.30f * (1.0f - e2_sq * inv_var) : 0.0f;

    float dgmid[48];
    for (int i = 0; i < 48; ++i) dgmid[i] = 0.0f;
    for (int o = 0; o < 4; ++o) {
        atomicAdd(dbg2 + o, dgout[o]);
        for (int i = 0; i < 48; ++i) {
            atomicAdd(dWg2 + o * 48 + i, dgout[o] * gmid[i]);
            dgmid[i] += Wg2[o * 48 + i] * dgout[o];
        }
    }

    float dpool[52];
    for (int i = 0; i < 52; ++i) dpool[i] = 0.0f;
    for (int o = 0; o < 48; ++o) {
        float dz = dgmid[o] * dsiluf(zg1[o]);
        atomicAdd(dbg1 + o, dz);
        for (int i = 0; i < 52; ++i) {
            atomicAdd(dWg1 + o * 52 + i, dz * pool[i]);
            dpool[i] += Wg1[o * 52 + i] * dz;
        }
    }

    // Backprop through global pooling to h2 and w
    float dw[128];
    for (int b = 0; b < 128; ++b) dw[b] = 0.0f;

    float dot_dp_dir = dpool[48]*pool[48] + dpool[49]*pool[49] + dpool[50]*pool[50];
    float ddir[3] = {
        (dpool[48] - pool[48]*dot_dp_dir) / dn,
        (dpool[49] - pool[49]*dot_dp_dir) / dn,
        (dpool[50] - pool[50]*dot_dp_dir) / dn
    };

    for (int b = 0; b < 128; ++b) {
        float wb = w[b];
        if (wb <= 1e-5f) continue;
        for (int c = 0; c < 24; ++c) {
            float dpc = dpool[c] / w_sum;
            dh2[b * 24 + c] += dpc * wb;
            dw[b] += dpc * (h2[b * 24 + c] - pool[c]);
        }
        float lum_f = clampf(x[b * 8 + 0], -3.0f, 4.0f) + 3.1f;
        dw[b] += lum_f * (ddir[0]*x[b*8+5] + ddir[1]*x[b*8+6] + ddir[2]*x[b*8+7]);
    }
    for (int c = 0; c < 24; ++c) {
        int ab = argmax_b[c];
        if (ab >= 0) {
            float dp_max = dpool[24 + c];
            dh2[ab * 24 + c] += dp_max * w[ab];
            dw[ab] += dp_max * h2[ab * 24 + c];
        }
    }

    // Backprop through mask & l2 to dh1
    float mask_scale = 0.45f / fmaxf(cov_cnt, 1.0f);
    for (int el = 0; el < 8; ++el) {
        for (int az = 0; az < 16; ++az) {
            int b = el * 16 + az;
            float cov = x[b * 8 + 4];
            if (cov <= 0.01f) continue;

            float sm = sig_m[b];
            float dml = mask_scale * (sm - m_gt[b]) + dw[b] * cov * sm * (1.0f - sm);
            atomicAdd(dbm, dml);
            for (int c = 0; c < 24; ++c) {
                atomicAdd(dWm + c, dml * h2[b * 24 + c]);
                dh2[b * 24 + c] += Wm[c] * dml;
            }

            int az_l = el * 16 + ((az + 15) & 15);
            int az_r = el * 16 + ((az + 1) & 15);
            int el_d = (el > 0 ? el - 1 : 0) * 16 + az;
            int el_u = (el < 7 ? el + 1 : 7) * 16 + az;

            float cat[72];
            float dcat[72];
            for (int c = 0; c < 24; ++c) {
                cat[c] = h1[b * 24 + c];
                cat[24 + c] = 0.5f * (h1[az_l * 24 + c] + h1[az_r * 24 + c]);
                cat[48 + c] = 0.5f * (h1[el_d * 24 + c] + h1[el_u * 24 + c]);
            }
            for (int i = 0; i < 72; ++i) dcat[i] = 0.0f;

            for (int o = 0; o < 24; ++o) {
                float dz2 = dh2[b * 24 + o] * dsiluf(z2[b * 24 + o]);
                atomicAdd(db2 + o, dz2);
                const float* r = W2 + o * 72;
                float* dr = dW2 + o * 72;
                for (int i = 0; i < 72; ++i) {
                    atomicAdd(dr + i, dz2 * cat[i]);
                    dcat[i] += r[i] * dz2;
                }
            }
            for (int c = 0; c < 24; ++c) {
                dh1[b * 24 + c] += dcat[c];
                dh1[az_l * 24 + c] += 0.5f * dcat[24 + c];
                dh1[az_r * 24 + c] += 0.5f * dcat[24 + c];
                dh1[el_d * 24 + c] += 0.5f * dcat[48 + c];
                dh1[el_u * 24 + c] += 0.5f * dcat[48 + c];
            }
        }
    }

    // Backprop through l1
    for (int b = 0; b < 128; ++b) {
        const float* xb = x + b * 8;
        if (xb[4] <= 0.01f) continue;
        for (int o = 0; o < 24; ++o) {
            float dz1 = dh1[b * 24 + o] * dsiluf(z1[b * 24 + o]);
            atomicAdd(db1 + o, dz1);
            float* dr = dW1 + o * 8;
            for (int i = 0; i < 8; ++i) {
                atomicAdd(dr + i, dz1 * xb[i]);
            }
        }
    }
    } // end if (w_sum > 1e-4f)
    } // end if (tid < batch_size)
    __syncthreads();
    for (int i = threadIdx.x; i < 4733; i += blockDim.x) {
        if (s_dp[i] != 0.0f) {
            atomicAdd(dp + i, s_dp[i]);
        }
    }
}

} // extern "C"
