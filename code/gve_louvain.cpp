#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
 
// Cấu hình kiểu dữ liệu chính xác theo Mục 5.1.2:
// - 32-bit integer cho ID đỉnh
// - 32-bit float cho trọng số cạnh
// - 64-bit float cho các phép tính toán và giá trị bảng băm
using Vertex    = uint32_t;
using Weight    = float;
using AccWeight = double;
 
// Bộ tham số tối ưu xác định qua thực nghiệm (Mục 4.1 & Hình 3)
struct GVEConfig {
    int       num_threads         = 64;    // Mặc định 64 luồng (Mục 5.1.2)
    int       max_passes          = 500;   // MAX_PASSES (Algorithm 1)
    int       max_iterations      = 20;    // Giới hạn vòng lặp/pass (Mục 4.1.2)
    AccWeight initial_tolerance   = 0.01;  // Ngưỡng dung sai ban đầu τ = 10^-2 (Mục 4.1.4)
    AccWeight tolerance_drop      = 10.0;  // Hệ số giảm ngưỡng (Threshold Scaling, Mục 4.1.3)
    double    aggregation_tol     = 0.8;   // Ngưỡng dừng nén cộng đồng τ_agg (Mục 4.1.5)
};
 
// 1. Plain CSR lưu danh sách đỉnh thuộc mỗi cộng đồng G'_C (Hình 4 & Mục 4.1.7)
struct PlainCSR {
    Vertex num_vertices = 0; // Số cộng đồng |Γ|
    std::vector<size_t> offsets;
    std::vector<Vertex> degrees;
    std::vector<Vertex> edges;
 
    void preallocate(Vertex max_v, size_t max_e) {
        offsets.assign(max_v + 1, 0);
        degrees.assign(max_v, 0);
        edges.assign(max_e, 0);
    }
};
 
// 2. Weighted Holey CSR with degree lưu đồ thị đầu vào & đồ thị siêu đỉnh G', G''
//    (Hình 4 & Mục 4.1.8)
struct WeightedHoleyCSR {
    Vertex num_vertices = 0;
    std::vector<size_t> offsets;  // Chỉ số bắt đầu phân đoạn (có khoảng trống cuối đoạn)
    std::vector<Vertex> degrees;  // Bậc thực tế của từng đỉnh/siêu đỉnh
    std::vector<Vertex> edges;    // Đỉnh kề
    std::vector<Weight> weights;  // Trọng số cạnh 32-bit float
 
    void preallocate(Vertex max_v, size_t max_e) {
        offsets.assign(max_v + 1, 0);
        degrees.assign(max_v, 0);
        edges.assign(max_e, 0);
        weights.assign(max_e, 0.0f);
    }
};
 
// 3. Bảng băm không xung đột Far-KV tách biệt địa chỉ trên Heap cho từng luồng
//    (Hình 2 & Mục 4.1.9)
struct alignas(64) FarKVHashtable {
    std::unique_ptr<size_t> key_count; // Biến đếm N_t cấp phát riêng trên Heap
    std::vector<Vertex>     keys;      // Danh sách khóa (ID cộng đồng) đã chạm tới
    std::vector<AccWeight>  values;    // Mảng giá trị 64-bit float kích thước |V|, O(1)
 
    explicit FarKVHashtable(Vertex max_v)
        : key_count(std::make_unique<size_t>(0)), values(max_v, 0.0) {
        keys.reserve(1024);
    }
 
    inline void accumulate(Vertex comm_id, AccWeight w) {
        if (values[comm_id] == 0.0) {
            keys.push_back(comm_id);
            ++(*key_count);
        }
        values[comm_id] += w;
    }
 
    inline void clear() {
        for (size_t idx = 0; idx < *key_count; ++idx) {
            values[keys[idx]] = 0.0;
        }
        keys.clear();
        *key_count = 0;
    }
};
 
// Cấp phát tách biệt các bảng băm Far-KV trên Heap cho T luồng
std::vector<std::unique_ptr<FarKVHashtable>> allocateFarKVHashtables(
    int num_threads, Vertex max_v) {
    std::vector<std::unique_ptr<FarKVHashtable>> tables(num_threads);
    for (int t = 0; t < num_threads; ++t) {
        tables[t] = std::make_unique<FarKVHashtable>(max_v);
    }
    return tables;
}
 
// 4. Parallel Exclusive Prefix Sum (Mục 4.1.7, 4.1.8 & Algorithm 3 dòng 4, 9)
size_t parallelExclusiveScan(std::vector<size_t>& arr, size_t n) {
    if (n == 0) {
        arr[0] = 0;
        return 0;
    }
    int max_t = omp_get_max_threads();
    std::vector<size_t> block_sums(max_t, 0);
 
    // Bước 1: Mỗi luồng tính tổng cục bộ trên phân đoạn của mình
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nt  = omp_get_num_threads();
        size_t start = (n * tid) / nt;
        size_t end   = (n * (tid + 1)) / nt;
        size_t local_sum = 0;
        for (size_t i = start; i < end; ++i) local_sum += arr[i];
        block_sums[tid] = local_sum;
    }
 
    // Bước 2: Prefix sum trên mảng tổng khối (kích thước <= T, không đáng kể)
    size_t total = 0;
    for (int t = 0; t < max_t; ++t) {
        size_t val = block_sums[t];
        block_sums[t] = total;
        total += val;
    }
 
    // Bước 3: Mỗi luồng cộng dồn exclusive scan tại chỗ từ offset khối của mình
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nt  = omp_get_num_threads();
        size_t start = (n * tid) / nt;
        size_t end   = (n * (tid + 1)) / nt;
        size_t acc = block_sums[tid];
        for (size_t i = start; i < end; ++i) {
            size_t val = arr[i];
            arr[i] = acc;
            acc += val;
        }
    }
    arr[n] = total;
    return total;
}
// Nạp đồ thị định dạng Matrix Market (.mtx) từ SuiteSparse Matrix Collection
// Đảm bảo đồ thị vô hướng (thêm cạnh ngược) và trọng số mặc định w = 1.0f (Mục 3 & 5.1.3)
// Bản sửa: đọc cả tệp vào bộ nhớ và tự phân tích số (bản gốc dùng istringstream cho
// từng dòng, rất chậm với tệp hàng trăm triệu dòng).
static inline const char* skipLine(const char* p, const char* end) {
    while (p < end && *p != '\n') ++p;
    return p < end ? p + 1 : end;
}
static inline const char* parseUInt(const char* p, const char* end, uint64_t& out) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
    uint64_t v = 0; const char* s = p;
    while (p < end && *p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); ++p; }
    out = v;
    return p == s ? nullptr : p;
}

WeightedHoleyCSR loadMatrixMarketUndirected(const std::string& filepath,
                                            size_t& out_num_edges) {
    FILE* f = std::fopen(filepath.c_str(), "rb");
    if (!f) throw std::runtime_error("Khong the mo tep do thi: " + filepath);
    std::vector<char> buf;
    {
        const size_t CH = size_t(1) << 26;
        size_t got = 0;
        for (;;) {
            buf.resize(got + CH);
            size_t r = std::fread(buf.data() + got, 1, CH, f);
            got += r;
            if (r < CH) break;
        }
        buf.resize(got);
    }
    std::fclose(f);
    const char* p = buf.data();
    const char* end = p + buf.size();

    // Bỏ qua phần chú thích '%'
    while (p < end && *p == '%') p = skipLine(p, end);

    uint64_t rows = 0, cols = 0, nnz = 0;
    p = parseUInt(p, end, rows); p = parseUInt(p, end, cols); p = parseUInt(p, end, nnz);
    p = skipLine(p, end);
    Vertex N = static_cast<Vertex>(std::max(rows, cols));

    // Đọc danh sách cạnh và thêm cạnh ngược để tạo đồ thị vô hướng
    std::vector<std::pair<Vertex, Vertex>> raw_edges;
    raw_edges.reserve(nnz * 2);
    while (p < end) {
        if (*p == '%' || *p == '\n' || *p == '\r') { p = skipLine(p, end); continue; }
        uint64_t u_in = 0, v_in = 0;
        const char* q = parseUInt(p, end, u_in);
        if (q) q = parseUInt(q, end, v_in);
        p = skipLine(q ? q : p, end);          // bỏ trường giá trị (nếu có)
        if (!q || u_in == 0 || v_in == 0) continue;
        Vertex u = static_cast<Vertex>(u_in - 1); // Chỉ số Matrix Market bắt đầu từ 1
        Vertex v = static_cast<Vertex>(v_in - 1);
        if (u == v) continue; // Bỏ khuyên tự thân ở đồ thị đầu vào thô
        raw_edges.emplace_back(u, v);
        raw_edges.emplace_back(v, u);
    }
    std::vector<char>().swap(buf);

    // Sắp xếp và khử cạnh trùng lặp (phòng trường hợp đồ thị có hướng có sẵn cả 2 chiều)
    std::sort(raw_edges.begin(), raw_edges.end());
    raw_edges.erase(std::unique(raw_edges.begin(), raw_edges.end()), raw_edges.end());

    // Xây dựng Weighted CSR with degree cho đồ thị đầu vào (Hình 4)
    WeightedHoleyCSR G;
    G.num_vertices = N;
    G.preallocate(N, raw_edges.size());

    for (const auto& e : raw_edges) {
        G.offsets[e.first] += 1;
    }
    out_num_edges = parallelExclusiveScan(G.offsets, N);

    // raw_edges đã sắp theo đỉnh nguồn nên ghi tuần tự đúng vị trí
    for (size_t pos = 0; pos < raw_edges.size(); ++pos) {
        G.edges[pos]   = raw_edges[pos].second;
        G.weights[pos] = 1.0f; // Trọng số mặc định w_ij = 1 (Mục 3 & 5.1.3)
        G.degrees[raw_edges[pos].first] += 1;
    }
    return G;
}
// Algorithm 2 (dòng 16-20): Quét láng giềng của đỉnh i và tích lũy trọng số vào Ht
inline void scanCommunities(FarKVHashtable& Ht,
                            const WeightedHoleyCSR& G,
                            const std::vector<Vertex>& C,
                            Vertex i,
                            bool include_self) {
    size_t start = G.offsets[i];
    size_t end   = start + G.degrees[i];
    for (size_t idx = start; idx < end; ++idx) {
        Vertex j = G.edges[idx];
        if (!include_self && i == j) continue; // Loại bỏ khuyên tự thân trong Local-moving
        AccWeight w = static_cast<AccWeight>(G.weights[idx]);
        Ht.accumulate(C[j], w);
    }
}
 
// Algorithm 2 (dòng 1-15): Pha Local-moving song song bất đồng bộ với Vertex Pruning
int louvainMove(const WeightedHoleyCSR& G,
                std::vector<Vertex>& C,
                const std::vector<AccWeight>& K,
                std::vector<AccWeight>& Sigma,
                std::vector<uint8_t>& unprocessed,
                std::vector<std::unique_ptr<FarKVHashtable>>& hashtables,
                AccWeight m_total,
                AccWeight tau,
                int max_iterations) {
    const AccWeight inv_m   = 1.0 / m_total;
    const AccWeight inv_2m2 = 1.0 / (2.0 * m_total * m_total);
 
    int li = 0;
    for (; li < max_iterations; ++li) {
        AccWeight total_dQ = 0.0; // Tổng delta-modularity trong vòng lặp (dòng 3)
 
        // OpenMP dynamic schedule với chunk size 2048 (Mục 4.1.1)
        #pragma omp parallel for schedule(dynamic, 2048) reduction(+:total_dQ)
        for (Vertex i = 0; i < G.num_vertices; ++i) {
            // Vertex pruning: bỏ qua đỉnh đã xử lý mà không có láng giềng thay đổi
            if (!unprocessed[i]) continue;
            unprocessed[i] = 0; // Dòng 5: Đánh dấu i đã xử lý (prune)
 
            int tid = omp_get_thread_num();
            FarKVHashtable& Ht = *hashtables[tid];
            Ht.clear();
 
            // Dòng 6: Quét cộng đồng kề với i (không tính self-loop)
            scanCommunities(Ht, G, C, i, false);
 
            // Dòng 7-9: Dùng Ht, K', Sigma' tìm cộng đồng c* tối ưu theo Phương trình (2)
            Vertex    d       = C[i];
            AccWeight k_i     = K[i];
            AccWeight k_i_d   = Ht.values[d]; // K_{i -> d}
            AccWeight sigma_d = Sigma[d];     // Σ_d
 
            Vertex    best_c  = d;
            AccWeight best_dQ = 0.0;
 
            size_t num_keys = *(Ht.key_count);
            for (size_t k = 0; k < num_keys; ++k) {
                Vertex c = Ht.keys[k];
                if (c == d) continue;
                AccWeight k_i_c = Ht.values[c]; // K_{i -> c}
                // Phương trình (2):
                // ΔQ_{i:d->c} = (1/m)(K_{i->c} - K_{i->d}) - (K_i / 2m^2)(K_i + Σ_c - Σ_d)
                AccWeight dQ = inv_m * (k_i_c - k_i_d)
                             - k_i * inv_2m2 * (k_i + Sigma[c] - sigma_d);
                if (dQ > best_dQ) {
                    best_dQ = dQ;
                    best_c  = c;
                }
            }
 
            // Dòng 10: Không tìm thấy cộng đồng tốt hơn
            if (best_c == d) continue;
 
            // Dòng 11: Cập nhật nguyên tử (atomic) tổng trọng số cộng đồng cũ và mới
            #pragma omp atomic
            Sigma[d] -= k_i;
            #pragma omp atomic
            Sigma[best_c] += k_i;
 
            // Dòng 12: Cập nhật bất đồng bộ cộng đồng của i và cộng dồn ΔQ
            C[i] = best_c;
            total_dQ += best_dQ;
 
            // Dòng 13 & Hình 1: Đánh dấu toàn bộ láng giềng của i thành chưa xử lý
            size_t start = G.offsets[i];
            size_t end   = start + G.degrees[i];
            for (size_t idx = start; idx < end; ++idx) {
                unprocessed[G.edges[idx]] = 1;
            }
        }
 
        // Dòng 14: Kiểm tra hội tụ cục bộ
        if (total_dQ <= tau) {
            ++li;
            break;
        }
    }
    return li; // Dòng 15: Trả về số vòng lặp đã thực hiện
}
// Đếm số lượng cộng đồng hiện hữu |Γ| sau pha Local-moving và chuẩn bị bảng ánh xạ
// (Algorithm 1 dòng 8-10 & Hình 4: Counting & Renumbering)
Vertex countActiveCommunities(const std::vector<Vertex>& C_cur,
                              Vertex n_cur,
                              std::vector<size_t>& remap_offsets) {
    #pragma omp parallel for schedule(static)
    for (Vertex i = 0; i < n_cur; ++i) {
        remap_offsets[i] = 0;
    }
 
    // Đánh dấu những ID cộng đồng còn chứa ít nhất một đỉnh
    #pragma omp parallel for schedule(static)
    for (Vertex i = 0; i < n_cur; ++i) {
        remap_offsets[C_cur[i]] = 1;
    }
 
    // Dùng Parallel Exclusive Scan để vừa đếm tổng |Γ|, vừa sinh ID liên tiếp [0, |Γ|)
    size_t num_comms = parallelExclusiveScan(remap_offsets, n_cur);
    return static_cast<Vertex>(num_comms);
}
 
// Đánh số lại C' về dải chỉ số liên tiếp [0, |Γ|) (Algorithm 1 dòng 10)
void renumberCommunities(std::vector<Vertex>& C_cur,
                         Vertex n_cur,
                         const std::vector<size_t>& remap_offsets) {
    #pragma omp parallel for schedule(static)
    for (Vertex i = 0; i < n_cur; ++i) {
        C_cur[i] = static_cast<Vertex>(remap_offsets[C_cur[i]]);
    }
}
 
// Tra cứu cây phân cấp cộng đồng song song: ánh xạ lại nhãn đỉnh gốc C qua C'
// (Algorithm 1 dòng 11 & 14; khắc phục hạn chế tuần tự của NetworKit tại Mục 2)
void lookupDendrogram(std::vector<Vertex>& C_top,
                      const std::vector<Vertex>& C_cur,
                      Vertex num_orig_vertices) {
    #pragma omp parallel for schedule(static)
    for (Vertex i = 0; i < num_orig_vertices; ++i) {
        C_top[i] = C_cur[C_top[i]];
    }
}
// Algorithm 3 (dòng 1-18): Nén các cộng đồng thành đồ thị siêu đỉnh G'' dạng Holey CSR
void louvainAggregate(const WeightedHoleyCSR& G_cur,
                      const std::vector<Vertex>& C_cur,
                      Vertex num_comms,
                      PlainCSR& G_comm,          // CSR cấp phát trước lưu đỉnh cộng đồng G'_C
                      WeightedHoleyCSR& G_next,  // Weighted Holey CSR cho siêu đỉnh G''
                      std::vector<size_t>& write_cursor,
                      std::vector<std::unique_ptr<FarKVHashtable>>& hashtables) {
    Vertex n_cur = G_cur.num_vertices;
 
    // =========================================================================
    // GIAI ĐOẠN A (Algorithm 3 dòng 2-6): Tìm danh sách đỉnh thuộc mỗi cộng đồng (G'_C)
    // =========================================================================
    G_comm.num_vertices = num_comms;
    #pragma omp parallel for schedule(static)
    for (Vertex c = 0; c <= num_comms; ++c) {
        G_comm.offsets[c] = 0;
    }
 
    // Dòng 3: countCommunityVertices(G', C')
    #pragma omp parallel for schedule(static)
    for (Vertex i = 0; i < n_cur; ++i) {
        #pragma omp atomic
        G_comm.offsets[C_cur[i]] += 1;
    }
 
    // Dòng 4: exclusiveScan(G'_C.offsets)
    parallelExclusiveScan(G_comm.offsets, num_comms);
 
    #pragma omp parallel for schedule(static)
    for (Vertex c = 0; c < num_comms; ++c) {
        write_cursor[c]   = G_comm.offsets[c];
        G_comm.degrees[c] = static_cast<Vertex>(G_comm.offsets[c + 1] - G_comm.offsets[c]);
    }
 
    // Dòng 5-6: Chèn song song và nguyên tử cặp (C'[i], i) vào Plain CSR G'_C
    #pragma omp parallel for schedule(dynamic, 2048)
    for (Vertex i = 0; i < n_cur; ++i) {
        Vertex c = C_cur[i];
        size_t pos;
        #pragma omp atomic capture
        pos = write_cursor[c]++;
        G_comm.edges[pos] = i;
    }
 
    // =========================================================================
    // GIAI ĐOẠN B (Algorithm 3 dòng 7-9): Ước lượng dư offsets cho Holey CSR G''
    // =========================================================================
    G_next.num_vertices = num_comms;
    #pragma omp parallel for schedule(static)
    for (Vertex c = 0; c <= num_comms; ++c) {
        G_next.offsets[c] = 0;
    }
 
    // Dòng 8: communityTotalDegree(G', C') – cận trên bậc siêu đỉnh = tổng bậc đỉnh con
    #pragma omp parallel for schedule(static)
    for (Vertex i = 0; i < n_cur; ++i) {
        #pragma omp atomic
        G_next.offsets[C_cur[i]] += G_cur.degrees[i];
    }
 
    // Dòng 9: exclusiveScan(G''.offsets) -> hình thành các phân đoạn có khoảng trống (holey)
    parallelExclusiveScan(G_next.offsets, num_comms);
 
    // =========================================================================
    // GIAI ĐOẠN C (Algorithm 3 dòng 10-17): Gộp cạnh liên cộng đồng song song
    // =========================================================================
    #pragma omp parallel for schedule(dynamic, 2048)
    for (Vertex c = 0; c < num_comms; ++c) {
        // Dòng 12: Bỏ qua cộng đồng rỗng
        if (G_comm.degrees[c] == 0) {
            G_next.degrees[c] = 0;
            continue;
        }
 
        int tid = omp_get_thread_num();
        FarKVHashtable& Ht = *hashtables[tid];
        Ht.clear(); // Dòng 13: Ht <- {}
 
        // Dòng 14-15: Duyệt mọi đỉnh i thuộc cộng đồng c và cộng dồn trọng số (gồm self-loop)
        size_t c_start = G_comm.offsets[c];
        size_t c_end   = c_start + G_comm.degrees[c];
        for (size_t idx = c_start; idx < c_end; ++idx) {
            Vertex i = G_comm.edges[idx];
            scanCommunities(Ht, G_cur, C_cur, i, true); // include_self = true
        }
 
        // Dòng 16-17: Ghi các cạnh siêu đỉnh (c, d, w) vào phân đoạn CSR của siêu đỉnh c
        size_t out_pos  = G_next.offsets[c];
        size_t num_keys = *(Ht.key_count);
        for (size_t k = 0; k < num_keys; ++k) {
            Vertex d = Ht.keys[k];
            G_next.edges[out_pos]   = d;
            G_next.weights[out_pos] = static_cast<Weight>(Ht.values[d]);
            ++out_pos;
        }
        G_next.degrees[c] = static_cast<Vertex>(num_keys);
    }
}
// Cấu trúc lưu thời gian tách pha và tách pass phục vụ phân tích (Mục 5.3 & Hình 6)
struct GVEProfile {
    double total_s      = 0.0;
    double local_move_s = 0.0;
    double aggregate_s  = 0.0;
    double others_s     = 0.0; // Khởi tạo, renumbering, dendrogram lookup, reset
    double first_pass_s = 0.0;
    int    passes_run   = 0;
};
 
using SteadyClock = std::chrono::steady_clock;
inline double secSince(SteadyClock::time_point t0) {
    return std::chrono::duration<double>(SteadyClock::now() - t0).count();
}
 
// Algorithm 1 (dòng 1-15): Hàm điều phối chính GVE-Louvain
std::vector<Vertex> gveLouvain(const WeightedHoleyCSR& G_input,
                               const GVEConfig& cfg,
                               GVEProfile& prof) {
    omp_set_num_threads(cfg.num_threads);
    auto t_total = SteadyClock::now();
    auto t_other = SteadyClock::now();
 
    Vertex N     = G_input.num_vertices;
    size_t M_cap = G_input.offsets[N];
 
    // Dòng 2: Khởi tạo ánh xạ cộng đồng đỉnh gốc C <- [0..|V|)
    std::vector<Vertex> C_top(N);
    #pragma omp parallel for schedule(static)
    for (Vertex i = 0; i < N; ++i) C_top[i] = i;
 
    // Cấp phát trước toàn bộ cấu trúc dữ liệu (Preallocation, Mục 4.1.7–4.1.9)
    // Hai bộ đệm WeightedHoleyCSR (G_buf1, G_buf2) hoán đổi luân phiên giữa các pass
    PlainCSR         G_comm;
    WeightedHoleyCSR G_buf1, G_buf2;
    G_comm.preallocate(N, N);
    G_buf1.preallocate(N, M_cap);
    G_buf2.preallocate(N, M_cap);
 
    std::vector<Vertex>    C_cur(N);
    std::vector<AccWeight> K_cur(N), Sigma_cur(N);
    std::vector<uint8_t>   unprocessed(N);
    std::vector<size_t>    remap_offsets(N + 1, 0);
    std::vector<size_t>    write_cursor(N, 0);
    auto hashtables = allocateFarKVHashtables(cfg.num_threads, N);
 
    // Tính tổng trọng số m = (1/2) * sum_{i,j} w_{ij} (Mục 3)
    AccWeight two_m = 0.0;
    #pragma omp parallel for reduction(+:two_m)
    for (Vertex i = 0; i < N; ++i) {
        size_t s = G_input.offsets[i];
        size_t e = s + G_input.degrees[i];
        for (size_t idx = s; idx < e; ++idx) {
            two_m += static_cast<AccWeight>(G_input.weights[idx]);
        }
    }
    AccWeight m_total = two_m / 2.0;
 
    const WeightedHoleyCSR* G_cur_ptr  = &G_input;
    WeightedHoleyCSR*       G_next_ptr = &G_buf1;
    AccWeight tau = cfg.initial_tolerance;
 
    prof.others_s += secSince(t_other);
    bool pending_final_lookup = false;
 
    // Dòng 3-13: Vòng lặp các pass của GVE-Louvain
    for (int lp = 0; lp < cfg.max_passes; ++lp) {
        auto t_pass = SteadyClock::now();
        t_other = SteadyClock::now();
 
        Vertex n_cur = G_cur_ptr->num_vertices;
 
        // Dòng 4-5: Khởi tạo K', Σ' <- vertexWeights(G'), C' <- [0..|V'|), unprocessed = 1
        #pragma omp parallel for schedule(static)
        for (Vertex i = 0; i < n_cur; ++i) {
            AccWeight deg_w = 0.0;
            size_t s = G_cur_ptr->offsets[i];
            size_t e = s + G_cur_ptr->degrees[i];
            for (size_t idx = s; idx < e; ++idx) {
                deg_w += static_cast<AccWeight>(G_cur_ptr->weights[idx]);
            }
            K_cur[i]       = deg_w;
            Sigma_cur[i]   = deg_w;
            C_cur[i]       = i;
            unprocessed[i] = 1;
        }
        prof.others_s += secSince(t_other);
 
        // Dòng 6: Pha 1 - Local-moving (Algorithm 2)
        auto t_move = SteadyClock::now();
        int li = louvainMove(*G_cur_ptr, C_cur, K_cur, Sigma_cur,
                             unprocessed, hashtables, m_total, tau, cfg.max_iterations);
        prof.local_move_s += secSince(t_move);
 
        // Dòng 7: Hội tụ toàn cục nếu pha Local-moving dừng ngay sau <= 1 vòng lặp
        if (li <= 1) {
            pending_final_lookup = true;
            if (lp == 0) prof.first_pass_s = secSince(t_pass);
            prof.passes_run = lp + 1;
            break;
        }
 
        // Dòng 8-9: Đếm |Γ|, kiểm tra Aggregation Tolerance (|Γ| / |Γ_old| > τ_agg)
        t_other = SteadyClock::now();
        Vertex num_comms = countActiveCommunities(C_cur, n_cur, remap_offsets);
        prof.others_s += secSince(t_other);
 
        double shrink_ratio = static_cast<double>(num_comms) / static_cast<double>(n_cur);
        if (shrink_ratio > cfg.aggregation_tol) {
            pending_final_lookup = true;
            if (lp == 0) prof.first_pass_s = secSince(t_pass);
            prof.passes_run = lp + 1;
            break;
        }
 
        // Dòng 10-11: Đánh số lại cộng đồng & Cập nhật Dendrogram lookup cho đỉnh gốc
        t_other = SteadyClock::now();
        renumberCommunities(C_cur, n_cur, remap_offsets);
        lookupDendrogram(C_top, C_cur, N);
        prof.others_s += secSince(t_other);
 
        // Dòng 12: Pha 2 - Aggregation tạo đồ thị siêu đỉnh G'' (Algorithm 3)
        auto t_agg = SteadyClock::now();
        louvainAggregate(*G_cur_ptr, C_cur, num_comms,
                         G_comm, *G_next_ptr, write_cursor, hashtables);
        prof.aggregate_s += secSince(t_agg);
 
        if (lp == 0) prof.first_pass_s = secSince(t_pass);
        prof.passes_run = lp + 1;
 
        // Hoán đổi 2 bộ đệm Holey CSR nguồn/đích (Mục 4.1.8)
        G_cur_ptr  = G_next_ptr;
        G_next_ptr = (G_next_ptr == &G_buf1) ? &G_buf2 : &G_buf1;
 
        // Dòng 13: Threshold Scaling – giảm dần ngưỡng dung sai cho pass sau (Mục 4.1.3)
        tau /= cfg.tolerance_drop;
    }
 
    // Dòng 14: Cập nhật cuối cùng dendrogram nếu thoát vòng lặp tại dòng 7 hoặc dòng 9
    if (pending_final_lookup) {
        t_other = SteadyClock::now();
        lookupDendrogram(C_top, C_cur, N);
        prof.others_s += secSince(t_other);
    }
 
    prof.total_s = secSince(t_total);
    return C_top; // Dòng 15
}
// Tính độ đo chất lượng Modularity Q theo Phương trình (1) (Mục 3.2):
// Q = sum_{c in Γ} [ sigma_c / (2m) - (Sigma_c / (2m))^2 ]
double computeModularity(const WeightedHoleyCSR& G, const std::vector<Vertex>& C) {
    Vertex N = G.num_vertices;
    std::vector<AccWeight> sigma_c(N, 0.0); // Tổng trọng số cạnh nội bộ cộng đồng c
    std::vector<AccWeight> Sigma_c(N, 0.0); // Tổng bậc có trọng số cộng đồng c
    AccWeight two_m = 0.0;
 
    for (Vertex i = 0; i < N; ++i) {
        Vertex ci = C[i];
        size_t s = G.offsets[i];
        size_t e = s + G.degrees[i];
        for (size_t idx = s; idx < e; ++idx) {
            Vertex    j = G.edges[idx];
            AccWeight w = static_cast<AccWeight>(G.weights[idx]);
            two_m += w;
            Sigma_c[ci] += w;
            if (ci == C[j]) {
                sigma_c[ci] += w;
            }
        }
    }
 
    double Q = 0.0;
    for (Vertex c = 0; c < N; ++c) {
        if (Sigma_c[c] > 0.0) {
            double frac_tot = Sigma_c[c] / two_m;
            Q += (sigma_c[c] / two_m) - (frac_tot * frac_tot);
        }
    }
    return Q;
}
 
// Đếm số lượng cộng đồng cuối cùng |Γ| (tương ứng cột |Γ| trong Bảng 2)
Vertex countFinalCommunities(const std::vector<Vertex>& C) {
    std::vector<uint8_t> seen(C.size(), 0);
    Vertex count = 0;
    for (Vertex c : C) {
        if (!seen[c]) {
            seen[c] = 1;
            ++count;
        }
    }
    return count;
}
 
// Kịch bản đánh giá thực nghiệm theo đúng phương pháp của bài báo (Mục 4.1 & 5.2–5.4):
// - Chạy 5 lần mỗi cấu hình
// - Trung bình nhân cho thời gian chạy, trung bình cộng cho Modularity
// - Strong Scaling theo lũy thừa của 2: T in {1, 2, 4, 8, 16, 32, 64}
void runStrongScalingExperiment(const WeightedHoleyCSR& G,
                                size_t num_edges,
                                const std::string& graph_name,
                                int runs,
                                const std::vector<int>& thread_grid) {
    // SỬA LỖI: lưu giới hạn luồng một lần trước vòng lặp. Bản gốc gọi omp_get_max_threads()
    // trong vòng lặp, nhưng gveLouvain() đã gọi omp_set_num_threads(T) nên sau T = 1
    // giá trị trả về là 1 và vòng đo dừng ngay trước T = 2.
    const int hw_threads = omp_get_max_threads();
    double t1_overall = 0.0, t1_move = 0.0, t1_agg = 0.0, t1_other = 0.0;
 
    std::cout << "Graph,Threads,GeoTime(s),Speedup_All,Speedup_Move,Speedup_Agg,"
              << "Speedup_Others,Modularity,Communities,Throughput(M_edges/s),"
              << "Runtime_per_E,Move(%),Agg(%),Others(%),FirstPass(%)\n";
 
    for (int T : thread_grid) {
        if (T > hw_threads) break;
 
        GVEConfig cfg;
        cfg.num_threads = T;
 
        double log_tot = 0.0, log_mv = 0.0, log_ag = 0.0, log_ot = 0.0;
        double sum_Q = 0.0, sum_mv_pct = 0.0, sum_ag_pct = 0.0;
        double sum_ot_pct = 0.0, sum_p1_pct = 0.0;
        Vertex last_comms = 0;
 
        for (int r = 0; r < runs; ++r) {
            GVEProfile prof;
            std::vector<Vertex> C = gveLouvain(G, cfg, prof);
            double Q = computeModularity(G, C);
            last_comms = countFinalCommunities(C);
 
            log_tot += std::log(std::max(prof.total_s, 1e-9));
            log_mv  += std::log(std::max(prof.local_move_s, 1e-9));
            log_ag  += std::log(std::max(prof.aggregate_s, 1e-9));
            log_ot  += std::log(std::max(prof.others_s, 1e-9));
 
            sum_Q      += Q;
            sum_mv_pct += (prof.local_move_s / prof.total_s) * 100.0;
            sum_ag_pct += (prof.aggregate_s  / prof.total_s) * 100.0;
            sum_ot_pct += (prof.others_s     / prof.total_s) * 100.0;
            sum_p1_pct += (prof.first_pass_s / prof.total_s) * 100.0;
        }
 
        double geo_tot = std::exp(log_tot / runs);
        double geo_mv  = std::exp(log_mv  / runs);
        double geo_ag  = std::exp(log_ag  / runs);
        double geo_ot  = std::exp(log_ot  / runs);
        double avg_Q   = sum_Q / runs;
 
        if (T == 1) {
            t1_overall = geo_tot;
            t1_move    = geo_mv;
            t1_agg     = geo_ag;
            t1_other   = geo_ot;
        }
 
        double sp_all = t1_overall / geo_tot;
        double sp_mv  = t1_move    / geo_mv;
        double sp_ag  = t1_agg     / geo_ag;
        double sp_ot  = t1_other   / geo_ot;
 
        double throughput_M  = (static_cast<double>(num_edges) / geo_tot) / 1e6;
        double runtime_per_E = geo_tot / static_cast<double>(num_edges);
 
        std::cout << graph_name << "," << T << ","
                  << std::fixed << std::setprecision(4) << geo_tot << ","
                  << std::setprecision(2) << sp_all << "," << sp_mv << ","
                  << sp_ag << "," << sp_ot << ","
                  << std::setprecision(4) << avg_Q << "," << last_comms << ","
                  << std::setprecision(2) << throughput_M << ","
                  << std::scientific << std::setprecision(2) << runtime_per_E << ","
                  << std::fixed << std::setprecision(1)
                  << (sum_mv_pct / runs) << "," << (sum_ag_pct / runs) << ","
                  << (sum_ot_pct / runs) << "," << (sum_p1_pct / runs) << "\n";
    }
}
 
// Kiểm tra tính đúng trên đồ thị nhỏ: hai tam giác nối bằng một cạnh cầu (Hình 1)
WeightedHoleyCSR buildTwoTriangles() {
    // 0-1-2 là tam giác ABC, 3-4-5 là tam giác DEF, cạnh cầu 2-3 (C-D)
    std::vector<std::pair<Vertex, Vertex>> e = {{0,1},{1,2},{0,2},{3,4},{4,5},{3,5},{2,3}};
    std::vector<std::pair<Vertex, Vertex>> all;
    for (auto& x : e) { all.push_back(x); all.push_back({x.second, x.first}); }
    std::sort(all.begin(), all.end());
    WeightedHoleyCSR G; G.num_vertices = 6; G.preallocate(6, all.size());
    for (auto& x : all) G.offsets[x.first]++;
    parallelExclusiveScan(G.offsets, 6);
    for (size_t k = 0; k < all.size(); ++k) {
        G.edges[k] = all[k].second; G.weights[k] = 1.0f; G.degrees[all[k].first]++;
    }
    return G;
}

int runSelfTest() {
    int fails = 0;
    auto check = [&](const std::string& name, bool ok) {
        std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n"; if (!ok) ++fails;
    };
    WeightedHoleyCSR G = buildTwoTriangles();
    double q_split = computeModularity(G, {0,0,0,1,1,1});
    double q_one   = computeModularity(G, {0,0,0,0,0,0});
    check("Q(hai tam giac) = 5/14", std::fabs(q_split - 5.0/14.0) < 1e-12);
    check("Q(mot cong dong) = 0", std::fabs(q_one) < 1e-12);
    std::vector<size_t> a = {3,2,0,5,1,0,0,0};   // n = 7, thêm 1 ô cuối
    size_t tot = parallelExclusiveScan(a, 7);
    check("exclusive scan", tot == 11 && a[0]==0 && a[1]==3 && a[3]==5 && a[6]==11 && a[7]==11);
    const int hw = omp_get_max_threads();
    for (int T : {1, 2, 4, hw}) {
        GVEConfig cfg; cfg.num_threads = T; GVEProfile prof;
        auto C = gveLouvain(G, cfg, prof);
        double Q = computeModularity(G, C);
        check("GVE-Louvain tim dung 2 tam giac, T=" + std::to_string(T),
              std::fabs(Q - 5.0/14.0) < 1e-9 && countFinalCommunities(C) == 2);
    }
    return fails;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--test") return runSelfTest();
    if (argc < 2) {
        std::cerr << "Cach dung: " << argv[0] << " <duong_dan_tep.mtx> [so_lan_chay=5] [luong=1,2,4,8]\n"
                  << "           " << argv[0] << " --test\n";
        return 1;
    }
    std::string filepath = argv[1];
    int runs = (argc >= 3) ? std::stoi(argv[2]) : 5;
    std::vector<int> grid = {1, 2, 4, 8, 16, 32, 64};
    if (argc >= 4) {
        grid.clear();
        std::stringstream ss(argv[3]); std::string tok;
        while (std::getline(ss, tok, ',')) grid.push_back(std::stoi(tok));
    }

    size_t num_edges = 0;
    auto t0 = SteadyClock::now();
    WeightedHoleyCSR G = loadMatrixMarketUndirected(filepath, num_edges);
    std::cerr << "# Nap xong: N=" << G.num_vertices << ", M=" << num_edges
              << " muc ke, " << secSince(t0) << " s, max threads=" << omp_get_max_threads() << "\n";
    runStrongScalingExperiment(G, num_edges, filepath, runs, grid);
    return 0;
}
