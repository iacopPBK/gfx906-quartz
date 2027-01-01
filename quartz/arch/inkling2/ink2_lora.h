// Runtime LoRA adapters for inkling2 (one adapter per sequence slot; docs/server.md):
// the adapter GGUF loader, the per-row pointer shift of an entry's LoRA jobs, and set_lora
// (the decode table / verify rows of a slot).
#pragma once

// Keys of different adapters (or scales) never match: token ids use the low 32 bits, the
// tag the high 32 (the id + 1, and a hash of the scale's bits). 0 for the base model.
inline uint64_t ink2_ltag(int lid, float ls) {
    if (lid < 0) return 0;
    uint32_t b; memcpy(&b, &ls, 4);
    const uint32_t h = (b * 2654435761u) >> 8;
    return ((uint64_t) ((lid + 1) & 255) << 56) | ((uint64_t) (h & 0xffffff) << 32);
}

inline void ink2_engine::sh_lora(loraj & l, size_t o) {
    sh_gjobs(l.la, o); sh_gjobs(l.lo, o);
    for (int t = 0; t < l.nb; t++) { l.b[t].u = shp(l.b[t].u, o); l.b[t].y = shp(l.b[t].y, o); }
    l.bo.u = shp(l.bo.u, o); l.bo.y = shp(l.bo.y, o);
    sh_gjobs(l.x.lx, o); l.x.u13 = shp(l.x.u13, o); l.x.dgu = shp(l.x.dgu, o); l.x.u2 = shp(l.x.u2, o);
}

inline void ink2_engine::set_lora(int sl, int lid, float ls) {
    if (lid < 0) ls = 1.f;
    if (sl < 0 || sl > INK_SLOTS || (sl_lid[sl] == lid && sl_ls[sl] == ls)) return;
    sl_lid[sl] = lid; sl_ls[sl] = ls;
    if (!planned) return;                          // plan_all / vplan pick it up
    for (int c = 0; c < QZ_NC; c++) { ICHECK(hipSetDevice(qz_dev_of(c))); ICHECK(hipStreamSynchronize(C[c].st)); }
    for (int c = 0; c < QZ_NC; c++) {
        ICHECK(hipSetDevice(qz_dev_of(c)));
        if (sl == 0) {
            for (appk & e : tab[c]) lora_fill(c, e, lid, ls);
            ICHECK(hipMemcpy(tab_d[c], tab[c].data(), tab[c].size() * sizeof(appk), hipMemcpyHostToDevice));
        }
        if (vplanned && sl <= nslot) {
            const int napp = C[c].ca.napp;
            const size_t o = C[c].rs, b0 = (size_t) sl * VR * napp;
            for (int r = 0; r < VR; r++)
                for (int a = 0; a < napp; a++) {
                    appk & e = vtab[c][b0 + (size_t) r * napp + a];
                    e = tab[c][a];
                    if (sl) lora_fill(c, e, lid, ls);
                    shift_appk(e, r, (size_t) r * o);
                    if (sl) retarget(c, e, sl);
                }
            ICHECK(hipMemcpy(vtab_d[c] + b0, vtab[c].data() + b0, (size_t) VR * napp * sizeof(appk), hipMemcpyHostToDevice));
        }
    }
    ICHECK(hipSetDevice(qz_dev_of(0)));
}

// The adapter registry over an engine: load (returns the id), unload, the list.
struct ink2_loras {
    ink2_engine & E;
    explicit ink2_loras(ink2_engine & e) : E(e) {}
    static float h2f(uint16_t h) {
        const uint32_t sg = (uint32_t) (h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
        uint32_t v;
        if (e == 0) {
            if (!m) v = sg;
            else { int k = -1; uint32_t mm = m; do { mm <<= 1; k++; } while (!(mm & 1024)); v = sg | ((uint32_t) (127 - 15 - k) << 23) | ((mm & 1023) << 13); }
        } else if (e == 31) v = sg | 0x7f800000 | (m << 13);
        else v = sg | ((e + 112) << 23) | (m << 13);
        float f; memcpy(&f, &v, 4); return f;
    }
    static uint16_t f2h(float f) {          // round to nearest even, finite inputs
        uint32_t x; memcpy(&x, &f, 4);
        const uint32_t sg = (x >> 16) & 0x8000;
        int e = (int) ((x >> 23) & 255) - 127 + 15;
        uint32_t m = x & 0x7fffff;
        if (e >= 31) return (uint16_t) (sg | 0x7c00);
        if (e <= 0) {
            if (e < -10) return (uint16_t) sg;
            m |= 0x800000;
            const int sh = 14 - e;
            uint32_t h = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
            if (rem > half || (rem == half && (h & 1))) h++;
            return (uint16_t) (sg | h);
        }
        uint32_t h = ((uint32_t) e << 10) | (m >> 13);
        const uint32_t rem = m & 0x1fff;
        if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;
        return (uint16_t) (sg | h);
    }
    int lora_load(const char * path, float scale) {
        gguf_init_params ip{true, nullptr};
        gguf_context * g = gguf_init_from_file(path, ip);
        if (!g) { fprintf(stderr, "lora: cannot read %s\n", path); return -1; }
        struct guard { gguf_context * g; ~guard() { gguf_free(g); } } gd{g};
        float alpha = 0.f;
        bool is_lora = false;
        for (const gguf_kv & kv : g->kvs) {
            if (kv.key == "adapter.type" && !kv.strs.empty()) is_lora = kv.strs[0] == "lora";
            if (kv.key == "adapter.lora.alpha" && kv.data.size() == 4) memcpy(&alpha, kv.data.data(), 4);
        }
        if (!is_lora) { fprintf(stderr, "lora: %s: adapter.type is not \"lora\"\n", path); return -1; }
        // attention targets (ids as LORA_NT), then the experts: 0 gate, 1 up, 2 down
        static const char * TN[LORA_NT] = {"attn_q", "attn_gate", "attn_k", "attn_v", "attn_output", "attn_rel"};
        static const char * XN[3] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
        const int KN[LORA_NT] = {D, D, D, D, 2 * QL, D}, NN[LORA_NT] = {2 * QL, 2 * QL, 2 * KVL, 2 * KVL, D, 2 * HQL * DREL};
        const gguf_tensor_info * ta[NL][LORA_NT] = {}, * tb[NL][LORA_NT] = {};
        const gguf_tensor_info * xa[NL][3] = {}, * xb[NL][3] = {};
        int skipped = 0;
        for (const gguf_tensor_info & t : g->tinfo) {
            int il = -1, n = 0;
            char tg[64];
            const bool a = strstr(t.name.c_str(), ".weight.lora_a") != nullptr, b = strstr(t.name.c_str(), ".weight.lora_b") != nullptr;
            if ((!a && !b) || sscanf(t.name.c_str(), "blk.%d.%63[^.].weight.%n", &il, tg, &n) != 2 || il < 0 || il >= NL) { skipped++; continue; }
            int k = -1, x = -1;
            for (int q = 0; q < LORA_NT; q++) if (!strcmp(tg, TN[q])) k = q;
            for (int q = 0; q < 3; q++) if (!strcmp(tg, XN[q])) x = q;
            if (k >= 0) (a ? ta : tb)[il][k] = &t;
            else if (x >= 0) (a ? xa : xb)[il][x] = &t;
            else skipped++;
        }
        auto fl = [&](const gguf_tensor_info * t, std::vector<float> & out) {
            size_t n = 1;
            for (uint32_t d = 0; d < std::max(1u, t->n_dims); d++) n *= (size_t) t->ne[d];
            out.resize(n);
            FILE * f = fopen(path, "rb");
            if (!f) return false;
            fseeko(f, (off_t) (gguf_get_data_offset(g) + t->offset), SEEK_SET);
            bool ok = true;
            if (t->type == GGML_TYPE_F32) ok = fread(out.data(), 4, n, f) == n;
            else if (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16) {
                std::vector<uint16_t> h(n);
                ok = fread(h.data(), 2, n, f) == n;
                for (size_t i = 0; i < n; i++) {
                    if (t->type == GGML_TYPE_F16) out[i] = h2f(h[i]);
                    else { const uint32_t v = (uint32_t) h[i] << 16; memcpy(&out[i], &v, 4); }
                }
            } else ok = false;
            fclose(f);
            return ok;
        };
        if (QZ_NC != 2) { fprintf(stderr, "lora: two cards only\n"); return -1; }
        auto * ad = new ink2_engine::lora_ad();
        auto fail = [&](const char * why, const std::string & nm) {
            fprintf(stderr, "lora: %s: %s %s\n", path, why, nm.c_str());
            for (int c = 0; c < 2; c++) { ICHECK(hipSetDevice(qz_dev_of(c))); for (void * p : ad->bufs[c]) ICHECK(qz_dfree(p)); }
            delete ad;
            ICHECK(hipSetDevice(qz_dev_of(0)));
            return -1;
        };
        auto up = [&](int c, const void * src, size_t bytes, void ** dst) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            if (qz_dmalloc(dst, bytes, "lora") != hipSuccess) return false;
            ad->bufs[c].push_back(*dst);
            ICHECK(hipMemcpy(*dst, src, bytes, hipMemcpyHostToDevice));
            return true;
        };
        // A [rows][K] f32 (columns k0 .. k0 + Kc) -> Q8 planes on card c
        std::vector<int8_t> qv;
        std::vector<uint16_t> qs;
        auto q8 = [&](int c, const float * A, int rows, int K, int k0, int Kc, qw & out) {
            qv.assign((size_t) rows * Kc, 0); qs.assign((size_t) rows * Kc / 32, 0);
            for (int i = 0; i < rows; i++)
                for (int u = 0; u < Kc / 32; u++) {
                    const float * x = &A[(size_t) i * K + k0 + u * 32];
                    float am = 0.f;
                    for (int q = 0; q < 32; q++) am = std::max(am, fabsf(x[q]));
                    const float d = am / 127.f, id = d > 0.f ? 1.f / d : 0.f;
                    qs[(size_t) i * (Kc / 32) + u] = f2h(d);
                    for (int q = 0; q < 32; q++) qv[(size_t) i * Kc + u * 32 + q] = (int8_t) std::max(-127.f, std::min(127.f, roundf(x[q] * id)));
                }
            void * dv = nullptr, * ds = nullptr;
            if (!up(c, qv.data(), qv.size(), &dv) || !up(c, qs.data(), qs.size() * 2, &ds)) return false;
            out.v = (const char *) dv; out.s = (const __half *) ds; out.K = Kc; out.N = rows;
            return true;
        };
        // ---- attention: per target one rank across the layers
        int nt = 0;
        for (int k = 0; k < LORA_NT; k++)
            for (int il = 0; il < NL; il++) {
                if (!ta[il][k] && !tb[il][k]) continue;
                if (!ta[il][k] || !tb[il][k]) return fail("lora_a without lora_b (or the reverse):", "blk." + std::to_string(il) + "." + TN[k]);
                const int r = (int) ta[il][k]->ne[1];
                if (!ad->rk[k]) ad->rk[k] = r;
                if (r != ad->rk[k] || r < 1 || r > LORA_RMAX) return fail("a target's rank must be 1..128 and the same in every layer:", ta[il][k]->name);
                if (ta[il][k]->ne[0] != KN[k] || tb[il][k]->ne[0] != r || tb[il][k]->ne[1] != NN[k])
                    return fail("shape does not match the model:", ta[il][k]->name);
                ad->has[k] = true;
            }
        for (int k = 0; k < LORA_NT; k++) ad->st[k] = scale * (alpha > 0.f && ad->rk[k] ? alpha / (float) ad->rk[k] : 1.f);
        std::vector<float> A, Bm, bc;
        for (int il = 0; il < NL; il++)
            for (int k = 0; k < LORA_NT; k++) {
                if (!ad->has[k]) continue;
                const int rank = ad->rk[k];
                const bool present = ta[il][k] != nullptr;
                if (present && (!fl(ta[il][k], A) || !fl(tb[il][k], Bm))) return fail("cannot read", ta[il][k]->name);
                if (!present) { A.assign((size_t) rank * KN[k], 0.f); Bm.assign((size_t) NN[k] * rank, 0.f); }   // a layer without it: zeros
                for (int c = 0; c < 2; c++) {
                    const int Kc = k == 4 ? QL : D, k0 = k == 4 ? QL * c : 0;
                    const int Nc = NN[k] / (k == 4 ? 1 : 2), n0 = k == 4 ? 0 : Nc * c;
                    ink2_engine::lora_w & w = ad->w[c][il][k];
                    if (!q8(c, A.data(), rank, KN[k], k0, Kc, w.A)) return fail("out of VRAM for", TN[k]);
                    bc.assign((size_t) Nc * rank, 0.f);
                    for (int n = 0; n < Nc; n++) memcpy(&bc[(size_t) n * rank], &Bm[(size_t) (n0 + n) * rank], rank * sizeof(float));
                    void * db = nullptr;
                    if (!up(c, bc.data(), bc.size() * 4, &db)) return fail("out of VRAM for", TN[k]);
                    w.B = (float *) db;
                }
                nt++;
            }
        // ---- experts: gate / up A [r][D] shared, B [NE][FFE][r]; down A [NE][r][FFE], B [D][r] shared
        int nx = 0;
        for (int il = 0; il < NL; il++) {
            const bool any = xa[il][0] || xa[il][1] || xa[il][2] || xb[il][0] || xb[il][1] || xb[il][2];
            if (!any) continue;
            for (int q = 0; q < 3; q++) if (!xa[il][q] || !xb[il][q]) return fail("expert LoRA needs gate, up and down, each lora_a and lora_b:", "blk." + std::to_string(il));
            const int r = (int) xa[il][0]->ne[1];
            if (!ad->rx) ad->rx = r;
            if (r != ad->rx || r < 1 || r > LORA_XRMAX || r % 4) return fail("expert rank must be 4..64 (a multiple of 4) and the same in every layer:", xa[il][0]->name);
            for (int q = 0; q < 2; q++)
                if (xa[il][q]->ne[0] != D || xa[il][q]->ne[1] != r || xa[il][q]->ne[2] > 1 ||
                    xb[il][q]->ne[0] != r || xb[il][q]->ne[1] != FFE || xb[il][q]->ne[2] != NE)
                    return fail("gate / up expert LoRA shape does not match (A [D, r] shared, B [r, 1152, 128]):", xa[il][q]->name);
            if (xa[il][2]->ne[0] != FFE || xa[il][2]->ne[1] != r || xa[il][2]->ne[2] != NE ||
                xb[il][2]->ne[0] != r || xb[il][2]->ne[1] != D || xb[il][2]->ne[2] > 1)
                return fail("down expert LoRA shape does not match (A [1152, r, 128], B [r, D] shared):", xa[il][2]->name);
            ad->hasx = true;
        }
        ad->sx = scale * (alpha > 0.f && ad->rx ? alpha / (float) ad->rx : 1.f);
        if (ad->hasx) {
            const int r = ad->rx;
            std::vector<float> A1, A3, B1, B3, A2, B2, a13((size_t) 2 * r * D);
            std::vector<uint16_t> h13, h2;
            std::vector<float> b2t;
            // the power of 2 that puts the largest |x| near 2^14 (f16 keeps its precision; 1 / p undoes it)
            auto pre = [](const std::vector<float> & x, const std::vector<float> * y) {
                float m = 0.f;
                for (float v : x) m = std::max(m, fabsf(v));
                if (y) for (float v : *y) m = std::max(m, fabsf(v));
                if (m <= 0.f) return 1.f;
                return ldexpf(1.f, 14 - (int) ceilf(log2f(m)));
            };
            for (int il = 0; il < NL; il++) {
                if (!xa[il][0]) continue;
                if (!fl(xa[il][0], A1) || !fl(xa[il][1], A3) || !fl(xb[il][0], B1) || !fl(xb[il][1], B3) ||
                    !fl(xa[il][2], A2) || !fl(xb[il][2], B2)) return fail("cannot read", xa[il][0]->name);
                memcpy(a13.data(), A1.data(), (size_t) r * D * 4);
                memcpy(a13.data() + (size_t) r * D, A3.data(), (size_t) r * D * 4);
                const float p13 = pre(B1, &B3), p2 = pre(A2, nullptr);
                b2t.assign((size_t) r * D, 0.f);
                for (int o = 0; o < D; o++) for (int i = 0; i < r; i++) b2t[(size_t) i * D + o] = B2[(size_t) o * r + i];
                for (int c = 0; c < 2; c++) {
                    ink2_engine::lora_xw & w = ad->xw[c][il];
                    if (!q8(c, a13.data(), 2 * r, D, 0, D, w.A13)) return fail("out of VRAM for", "expert A");
                    // b13[e][h][i][j] = B_h[e][FFL c + j][i] * p13, the card's gate (or up) rows
                    h13.assign((size_t) NE * 2 * r * FFL, 0);
                    for (int e = 0; e < NE; e++)
                        for (int h = 0; h < 2; h++) {
                            const float * Bh = (h ? B3 : B1).data() + (size_t) e * FFE * r;
                            uint16_t * o = h13.data() + ((size_t) (e * 2 + h) * r) * FFL;
                            for (int j = 0; j < FFL; j++)
                                for (int i = 0; i < r; i++) o[(size_t) i * FFL + j] = f2h(Bh[(size_t) (FFL * c + j) * r + i] * p13);
                        }
                    // a2[e][i][j] = A2[e][i][FFL c + j] * p2
                    h2.assign((size_t) NE * r * FFL, 0);
                    for (int e = 0; e < NE; e++)
                        for (int i = 0; i < r; i++) {
                            const float * src = A2.data() + ((size_t) e * r + i) * FFE + FFL * c;
                            uint16_t * o = h2.data() + ((size_t) e * r + i) * FFL;
                            for (int j = 0; j < FFL; j++) o[j] = f2h(src[j] * p2);
                        }
                    void * d13 = nullptr, * d2 = nullptr, * db2 = nullptr;
                    if (!up(c, h13.data(), h13.size() * 2, &d13) || !up(c, h2.data(), h2.size() * 2, &d2) ||
                        !up(c, b2t.data(), b2t.size() * 4, &db2)) return fail("out of VRAM for", "expert LoRA");
                    w.b13 = (__half *) d13; w.a2 = (__half *) d2; w.b2 = (float *) db2;
                    w.ig = 1.f / p13; w.id = 1.f / p2; w.on = true;
                }
                nx++;
            }
        }
        if (!nt && !nx) return fail("no attention or expert LoRA tensors", "");
        ICHECK(hipSetDevice(qz_dev_of(0)));
        E.loras.push_back(ad);
        const int id = (int) E.loras.size() - 1;
        std::string tl;
        for (int k = 0; k < LORA_NT; k++) if (ad->has[k]) tl += std::string(" ") + TN[k] + "/r" + std::to_string(ad->rk[k]);
        if (ad->hasx) tl += " experts/r" + std::to_string(ad->rx) + " (" + std::to_string(nx) + " layers)";
        fprintf(stderr, "lora %d: %s, alpha %g, scale %g, %d attention tensors:%s%s\n", id, path, alpha, scale, nt, tl.c_str(),
                skipped ? " (other tensors ignored)" : "");
        if (skipped) fprintf(stderr, "lora %d: %d tensor(s) target weights quartz does not adapt\n", id, skipped);
        return id;
    }
    // frees the adapter; slots running it go back to the base model
    int lora_unload(int id) {
        if (id < 0 || id >= (int) E.loras.size() || !E.loras[id]) return -1;
        for (int sl = 0; sl <= INK_SLOTS; sl++) if (E.sl_lid[sl] == id) E.set_lora(sl, -1, 1.f);
        auto * ad = E.loras[id];
        for (int c = 0; c < 2; c++) { ICHECK(hipSetDevice(qz_dev_of(c))); ICHECK(hipDeviceSynchronize()); for (void * p : ad->bufs[c]) ICHECK(qz_dfree(p)); }
        ICHECK(hipSetDevice(qz_dev_of(0)));
        delete ad;
        E.loras[id] = nullptr;
        return 0;
    }
};
