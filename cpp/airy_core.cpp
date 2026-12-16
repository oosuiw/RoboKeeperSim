// Airy 센서 핫패스 (C API, ctypes 로 파이썬에서 사용).
// - 프레임 = n_blocks x n_rings 빔. 블록을 chunk 로 나눠 센서별 RGL 그래프를 재사용하고, 캡처 때 chunk 마다
//   scene 콜백(물체 포즈 갱신) → 레이캐스트 → 서브레이 반환 선택 → 조직화 배열 채우기.
// - 빔 발산: 중심 + 원뿔 둘레 (n_sub-1) 서브레이. strongest = 추정 세기(반사율 x 가중 x cos(입사) / d^2) 합이 큰 묶음.
// 출력: dist/ent/inc/wgt (n_blocks*n_rings). 미반환은 dist = NaN, ent = 0.
#include <rgl/api/core.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

extern "C" {
typedef void (*airy_scene_cb)(double t_abs, void* user);

struct AiryParams {
    int32_t n_blocks, n_rings, chunk_blocks;
    float min_range, max_range;
    float beam_div;          // rad, 0 = 중심 광선만
    int32_t n_sub;           // 서브레이 수 (중심 포함), beam_div>0 일 때
    int32_t sensor_id;
    int32_t return_mode;     // 0 strongest, 1 first, 2 last
    float range_noise_sd;    // m
    uint32_t seed;
    float dropout_cos;       // cos(입사각) 이 이보다 작으면 미반환
    float group_gap;         // 같은 묶음으로 보는 거리 간격 (m)
    float center_weight;     // 중심 서브레이 가중
};
}

namespace {

struct Chunk {
    int b0, b1;
    std::vector<rgl_mat3x4f> poses;
    int n_rays = 0;
    double t_mid = 0;
};

struct Core {
    rgl_node_t rays = nullptr, range = nullptr, tf = nullptr, trace = nullptr, yld = nullptr;
    AiryParams p;
    std::vector<float> dirs;        // B*R*3
    std::vector<float> origins;     // rotating SDK optical origin, B*R*3
    std::vector<uint8_t> valid;     // B*R
    std::vector<double> block_t;    // B
    std::vector<float> refl;        // LUT
    std::vector<Chunk> chunks;
    std::mt19937 rng;
    std::string err;
    // 작업 버퍼
    std::vector<int32_t> hit, ent;
    std::vector<float> dist, inc;
};

bool check(Core& c, rgl_status_t s, const char* what) {
    if (s == RGL_SUCCESS) return true;
    const char* msg = nullptr;
    rgl_get_last_error_string(&msg);
    c.err = std::string(what) + ": " + (msg ? msg : "?");
    return false;
}

// 방향 d(단위) → ray pose (+Z = d), row-major 3x4
void pose_from_dir(const float* d, const float* origin, rgl_mat3x4f& m) {
    float up[3] = {0, 0, 1};
    float x[3] = {up[1] * d[2] - up[2] * d[1], up[2] * d[0] - up[0] * d[2], up[0] * d[1] - up[1] * d[0]};
    float n = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    if (n < 1e-9f) { x[0] = 1; x[1] = 0; x[2] = 0; n = 1; }
    for (auto& v : x) v /= n;
    float y[3] = {d[1] * x[2] - d[2] * x[1], d[2] * x[0] - d[0] * x[2], d[0] * x[1] - d[1] * x[0]};
    for (int r = 0; r < 3; ++r) {
        m.value[r][0] = x[r]; m.value[r][1] = y[r]; m.value[r][2] = d[r]; m.value[r][3] = origin[r];
    }
}

// 중심 방향 d 와 원뿔 각 a, 둘레 각 phi → 서브레이 방향
void subray_dir(const float* d, float a, float phi, float* out) {
    float up[3] = {0, 0, 1};
    float u[3] = {up[1] * d[2] - up[2] * d[1], up[2] * d[0] - up[0] * d[2], up[0] * d[1] - up[1] * d[0]};
    float n = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    if (n < 1e-9f) { u[0] = 1; u[1] = 0; u[2] = 0; n = 1; }
    for (auto& v : u) v /= n;
    float v[3] = {d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]};
    float ca = std::cos(a), sa = std::sin(a), cp = std::cos(phi), sp = std::sin(phi);
    float nn = 0;
    for (int i = 0; i < 3; ++i) { out[i] = d[i] * ca + (cp * u[i] + sp * v[i]) * sa; nn += out[i] * out[i]; }
    nn = std::sqrt(nn);
    for (int i = 0; i < 3; ++i) out[i] /= nn;
}

}  // namespace

extern "C" {

void* airy_create_with_origins(const float* dirs, const float* origins, const uint8_t* valid, const double* block_times, const AiryParams* prm,
                  const float* refl_lut, int32_t lut_n, char* err, int32_t err_n) {
    auto* c = new Core();
    c->p = *prm;
    if (c->p.beam_div <= 0.f) c->p.n_sub = 1;
    const int B = c->p.n_blocks, R = c->p.n_rings, S = c->p.n_sub;
    c->dirs.assign(dirs, dirs + (size_t)B * R * 3);
    c->origins.assign(origins, origins + (size_t)B * R * 3);
    c->valid.assign(valid, valid + (size_t)B * R);
    c->block_t.assign(block_times, block_times + B);
    c->refl.assign(refl_lut, refl_lut + lut_n);
    c->rng.seed(c->p.seed);
    // 유효 블록 → 연속 구간 → chunk
    std::vector<int> vb;
    for (int b = 0; b < B; ++b) {
        bool any = false;
        for (int r = 0; r < R && !any; ++r) any = c->valid[(size_t)b * R + r] != 0;
        if (any) vb.push_back(b);
    }
    for (size_t i = 0; i < vb.size();) {
        size_t j = i;
        while (j + 1 < vb.size() && vb[j + 1] == vb[j] + 1) ++j;   // run [i..j]
        for (int s = vb[i]; s <= vb[j]; s += c->p.chunk_blocks) {
            Chunk ch; ch.b0 = s; ch.b1 = std::min(s + c->p.chunk_blocks, vb[j] + 1);
            c->chunks.push_back(ch);
        }
        i = j + 1;
    }
    rgl_vec2f rng_v{{c->p.min_range, c->p.max_range}};
    const rgl_field_t fields[4] = {RGL_FIELD_IS_HIT_I32, RGL_FIELD_DISTANCE_F32, RGL_FIELD_ENTITY_ID_I32, RGL_FIELD_INCIDENT_ANGLE_F32};
    rgl_mat3x4f eye{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}};
    for (auto& ch : c->chunks) {
        ch.n_rays = (ch.b1 - ch.b0) * R * S;
        ch.t_mid = 0.5 * (c->block_t[ch.b0] + c->block_t[ch.b1 - 1]);
        auto& poses = ch.poses;
        poses.resize(ch.n_rays);
        size_t k = 0;
        for (int b = ch.b0; b < ch.b1; ++b)
            for (int r = 0; r < R; ++r) {
                const float* d = &c->dirs[((size_t)b * R + r) * 3];
                const float* origin = &c->origins[((size_t)b * R + r) * 3];
                pose_from_dir(d, origin, poses[k++]);
                for (int s = 1; s < S; ++s) {
                    float sd[3];
                    subray_dir(d, c->p.beam_div, 2.f * float(M_PI) * (s - 1) / float(S - 1), sd);
                    pose_from_dir(sd, origin, poses[k++]);
                }
            }
        // Only one synchronous graph can be in flight per sensor. Preserve
        // all original chunk boundaries and upload the matching poses before use.
        if (c->rays) continue;
        bool ok = check(*c, rgl_node_rays_from_mat3x4f(&c->rays, poses.data(), ch.n_rays), "rays_from_mat3x4f")
               && check(*c, rgl_node_rays_set_range(&c->range, &rng_v, 1), "rays_set_range")
               && check(*c, rgl_node_rays_transform(&c->tf, &eye), "rays_transform")
               && check(*c, rgl_node_raytrace(&c->trace, nullptr), "raytrace")
               && check(*c, rgl_node_raytrace_configure_id(c->trace, c->p.sensor_id), "configure_id")
               && check(*c, rgl_node_points_yield(&c->yld, fields, 4), "yield")
               && check(*c, rgl_graph_node_add_child(c->rays, c->range), "add_child")
               && check(*c, rgl_graph_node_add_child(c->range, c->tf), "add_child")
               && check(*c, rgl_graph_node_add_child(c->tf, c->trace), "add_child")
               && check(*c, rgl_graph_node_add_child(c->trace, c->yld), "add_child");
        if (!ok) {
            if (err && err_n > 0) { std::strncpy(err, c->err.c_str(), err_n - 1); err[err_n - 1] = 0; }
            delete c;
            return nullptr;
        }
    }
    return c;
}

int32_t airy_n_chunks(void* h) { return h ? (int32_t)static_cast<Core*>(h)->chunks.size() : 0; }

const char* airy_last_error(void* h) { return h ? static_cast<Core*>(h)->err.c_str() : ""; }

// 반환: 0 성공, 음수 오류
int32_t airy_capture(void* h, const float* T_ws, double t_start, airy_scene_cb cb, void* user,
                     float* out_dist, int32_t* out_ent, float* out_inc, float* out_wgt) {
    auto* c = static_cast<Core*>(h);
    const int R = c->p.n_rings, S = c->p.n_sub, B = c->p.n_blocks;
    const float nanf = std::numeric_limits<float>::quiet_NaN();
    for (size_t i = 0; i < (size_t)B * R; ++i) { out_dist[i] = nanf; out_ent[i] = 0; out_inc[i] = 0.f; out_wgt[i] = 0.f; }
    rgl_mat3x4f T;
    std::memcpy(T.value, T_ws, sizeof(float) * 12);
    std::normal_distribution<float> noise(0.f, c->p.range_noise_sd > 0 ? c->p.range_noise_sd : 1.f);
    const float cw = c->p.center_weight;
    // 서브레이 묶음 작업 배열
    std::vector<int> ord(S);
    for (auto& ch : c->chunks) {
        double t_abs = t_start + ch.t_mid;
        if (cb) cb(t_abs, user);
        if (!check(*c, rgl_scene_set_time(nullptr, (uint64_t)std::llround(t_abs * 1e9)), "scene_set_time")) return -1;
        if (!check(*c, rgl_node_rays_from_mat3x4f(&c->rays, ch.poses.data(), ch.n_rays), "rays_from_mat3x4f")) return -7;
        if (!check(*c, rgl_node_rays_transform(&c->tf, &T), "rays_transform")) return -2;
        if (!check(*c, rgl_graph_run(c->rays), "graph_run")) return -3;
        int32_t cnt = 0, sz = 0;
        if (!check(*c, rgl_graph_get_result_size(c->yld, RGL_FIELD_IS_HIT_I32, &cnt, &sz), "result_size")) return -4;
        if (cnt != ch.n_rays) { c->err = "unexpected result count"; return -5; }
        c->hit.resize(cnt); c->dist.resize(cnt); c->ent.resize(cnt); c->inc.resize(cnt);
        if (!check(*c, rgl_graph_get_result_data(c->yld, RGL_FIELD_IS_HIT_I32, c->hit.data()), "result_data")) return -6;
        if (!check(*c, rgl_graph_get_result_data(c->yld, RGL_FIELD_DISTANCE_F32, c->dist.data()), "result_data")) return -6;
        if (!check(*c, rgl_graph_get_result_data(c->yld, RGL_FIELD_ENTITY_ID_I32, c->ent.data()), "result_data")) return -6;
        if (!check(*c, rgl_graph_get_result_data(c->yld, RGL_FIELD_INCIDENT_ANGLE_F32, c->inc.data()), "result_data")) return -6;
        size_t k = 0;
        for (int b = ch.b0; b < ch.b1; ++b)
            for (int r = 0; r < R; ++r, k += S) {
                const size_t cell = (size_t)b * R + r;
                if (!c->valid[cell]) continue;
                // 히트 서브레이 모으기
                int n = 0;
                for (int s = 0; s < S; ++s) if (c->hit[k + s]) ord[n++] = s;
                if (n == 0) continue;
                // 거리순 삽입 정렬
                for (int i = 1; i < n; ++i) {
                    int v = ord[i]; int j = i - 1;
                    while (j >= 0 && c->dist[k + ord[j]] > c->dist[k + v]) { ord[j + 1] = ord[j]; --j; }
                    ord[j + 1] = v;
                }
                // 묶음 나누기 + 세기
                int gstart[16]; int ng = 0; gstart[ng++] = 0;
                for (int i = 1; i < n; ++i)
                    if (c->dist[k + ord[i]] - c->dist[k + ord[i - 1]] > c->p.group_gap) gstart[ng++] = i;
                gstart[ng] = n;
                int chosen = 0;
                if (c->p.return_mode == 1) chosen = 0;
                else if (c->p.return_mode == 2) chosen = ng - 1;
                else {
                    float best = -1.f;
                    for (int g = 0; g < ng; ++g) {
                        float pw = 0.f;
                        for (int i = gstart[g]; i < gstart[g + 1]; ++i) {
                            size_t idx = k + ord[i];
                            float w = ord[i] == 0 ? cw : 1.f;
                            int e = c->ent[idx];
                            float rf = (e >= 0 && e < (int)c->refl.size()) ? c->refl[e] : c->refl.back();
                            float cs = std::max(0.05f, std::cos(c->inc[idx]));
                            float d = std::max(0.3f, c->dist[idx]);
                            pw += w * rf * cs / (d * d);
                        }
                        if (pw > best) { best = pw; chosen = g; }
                    }
                }
                float wsum = 0, dsum = 0, isum = 0, wmax = -1; int ebest = 0;
                for (int i = gstart[chosen]; i < gstart[chosen + 1]; ++i) {
                    size_t idx = k + ord[i];
                    float w = ord[i] == 0 ? cw : 1.f;
                    wsum += w; dsum += w * c->dist[idx]; isum += w * c->inc[idx];
                    if (w > wmax) { wmax = w; ebest = c->ent[idx]; }
                }
                float dmean = dsum / wsum, imean = isum / wsum;
                if (std::cos(imean) <= c->p.dropout_cos) continue;
                if (c->p.range_noise_sd > 0) dmean += noise(c->rng);
                out_dist[cell] = dmean; out_ent[cell] = ebest; out_inc[cell] = imean;
                out_wgt[cell] = wsum / (float(S) + cw - 1.f);
            }
    }
    return 0;
}

void airy_destroy(void* h) {
    auto* c = static_cast<Core*>(h);
    if (!c) return;
    if (c->rays) rgl_graph_destroy(c->rays);
    delete c;
}

}  // extern "C"
