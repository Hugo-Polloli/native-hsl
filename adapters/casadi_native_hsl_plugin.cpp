/*
 * casadi_native_hsl_plugin.cpp
 *
 * CasADi `casadi::LinsolInternal` sparse symmetric indefinite linear solver plugin
 * wrapping `native-hsl` (`include/native_hsl.h`).
 *
 * Integration into a CasADi source build (CMake):
 *   1. Place this file under `casadi/interfaces/native_hsl/native_hsl_interface.cpp`
 *      (or add a CMake module calling `casadi_plugin(Linsol native_hsl ...)`).
 *   2. Add `include/` from `native-hsl` to `target_include_directories` and link
 *      against `native_hsl` (`native_hsl.dll.lib` / `libnative_hsl.so` / `libnative_hsl.a`).
 *   3. Use from Python / C++ / MATLAB:
 *        L = casadi.Linsol("L", "native_hsl", A.sparsity(), {"ordering": "auto", "scaling": True})
 *        x = L.solve(A, b)
 *        n_neg = L.neig(A)
 *        rk    = L.rank(A)
 *
 * Note on binary CasADi wheels:
 *   PyPI CasADi wheels ship public headers (`casadi/core/linsol.hpp`) but omit the
 *   internal plugin base header (`casadi/core/linsol_internal.hpp`). When using a
 *   prebuilt CasADi wheel without recompiling CasADi, plug `native_hsl` into CasADi's
 *   bundled IPOPT via `native_hsl_coinhsl.dll` (`ipopt.hsllib`).
 */

#include "casadi/core/linsol_internal.hpp"
#include "casadi/core/casadi_misc.hpp"
#include "casadi/core/global_options.hpp"
#include "casadi/core/serializing_stream.hpp"

#include "native_hsl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#ifndef CASADI_LINSOL_NATIVE_HSL_EXPORT
#ifdef _WIN32
#define CASADI_LINSOL_NATIVE_HSL_EXPORT __declspec(dllexport)
#else
#define CASADI_LINSOL_NATIVE_HSL_EXPORT __attribute__((visibility("default")))
#endif
#endif

namespace casadi {

/** Per-thread / checkout memory object for `NativeHslInterface`. */
struct CASADI_LINSOL_NATIVE_HSL_EXPORT NativeHslMemory : public LinsolMemory {
    NativeHslHandle* handle = nullptr;
    NativeHslStats last_stats{};
    bool analyzed = false;
    bool factored = false;

    // Matrix dimension and canonical 0-based lower-triangle CSC pattern
    int64_t n = 0;
    std::vector<int64_t> col_ptr;
    std::vector<int64_t> row_idx;
    // Scatter map: for each lower-triangle CSC entry `p`, `src_nz_idx[p]` is the index
    // into CasADi's input CSC nonzero array `A` (supports both full-symmetric and
    // lower-triangular CasADi sparsity patterns in O(nnz) with zero per-call allocs).
    std::vector<size_t> src_nz_idx;
    std::vector<double> csc_vals;
    std::vector<double> sol_buf;

    NativeHslMemory() {
        std::memset(&last_stats, 0, sizeof(last_stats));
    }

    ~NativeHslMemory() override {
        if (handle != nullptr) {
            native_hsl_destroy(handle);
            handle = nullptr;
        }
    }
};

/** CasADi `LinsolInternal` plugin backed by `native-hsl` multifrontal LDL^T. */
class CASADI_LINSOL_NATIVE_HSL_EXPORT NativeHslInterface : public LinsolInternal {
public:
    NativeHslInterface(const std::string& name, const Sparsity& sp)
        : LinsolInternal(name, sp),
          ordering_str_("auto"),
          pivot_strategy_str_("aptp"),
          scaling_(true),
          nemin_(32),
          num_threads_(0),
          max_ir_steps_(2),
          pivot_threshold_(0.01),
          small_pivot_tol_(1e-15),
          static_reg_(0.0),
          ir_tol_(1e-12) {
        native_hsl_default_options(&opts_);
        small_pivot_tol_ = opts_.small_pivot_tol;
    }

    explicit NativeHslInterface(DeserializingStream& s) : LinsolInternal(s) {
        s.version("NativeHslInterface", 1);
        s.unpack("NativeHslInterface::ordering", ordering_str_);
        s.unpack("NativeHslInterface::pivot_strategy", pivot_strategy_str_);
        s.unpack("NativeHslInterface::scaling", scaling_);
        s.unpack("NativeHslInterface::nemin", nemin_);
        s.unpack("NativeHslInterface::num_threads", num_threads_);
        s.unpack("NativeHslInterface::max_ir_steps", max_ir_steps_);
        s.unpack("NativeHslInterface::pivot_threshold", pivot_threshold_);
        s.unpack("NativeHslInterface::small_pivot_tol", small_pivot_tol_);
        s.unpack("NativeHslInterface::static_reg", static_reg_);
        s.unpack("NativeHslInterface::ir_tol", ir_tol_);
        sync_c_options();
    }

    ~NativeHslInterface() override {
        clear_mem();
    }

    static LinsolInternal* creator(const std::string& name, const Sparsity& sp) {
        return new NativeHslInterface(name, sp);
    }

    static ProtoFunction* deserialize(DeserializingStream& s) {
        return new NativeHslInterface(s);
    }

    std::string class_name() const override { return "NativeHslInterface"; }
    const char* plugin_name() const override { return "native_hsl"; }

    static const Options options_;
    const Options& get_options() const override { return options_; }

    static const std::string meta_doc;

    void init(const Dict& opts) override {
        LinsolInternal::init(opts);

        casadi_assert(sp_.is_square(),
            "NativeHslInterface requires a square symmetric sparsity pattern, got " +
            sp_.dim(true));

        for (auto&& op : opts) {
            if (op.first == "ordering") {
                ordering_str_ = op.second.to_string();
            } else if (op.first == "pivot_strategy") {
                pivot_strategy_str_ = op.second.to_string();
            } else if (op.first == "scaling") {
                scaling_ = op.second;
            } else if (op.first == "nemin") {
                nemin_ = static_cast<int32_t>(static_cast<casadi_int>(op.second));
            } else if (op.first == "num_threads") {
                num_threads_ = static_cast<int32_t>(static_cast<casadi_int>(op.second));
            } else if (op.first == "max_ir_steps") {
                max_ir_steps_ = static_cast<int32_t>(static_cast<casadi_int>(op.second));
            } else if (op.first == "pivot_threshold") {
                pivot_threshold_ = op.second;
            } else if (op.first == "small_pivot_tol") {
                small_pivot_tol_ = op.second;
            } else if (op.first == "static_reg") {
                static_reg_ = op.second;
            } else if (op.first == "ir_tol") {
                ir_tol_ = op.second;
            }
        }

        sync_c_options();
    }

    void* alloc_mem() const override {
        return new NativeHslMemory();
    }

    int init_mem(void* mem) const override {
        if (LinsolInternal::init_mem(mem)) return 1;
        auto m = static_cast<NativeHslMemory*>(mem);

        if (m->handle != nullptr) {
            native_hsl_destroy(m->handle);
            m->handle = nullptr;
        }
        m->analyzed = false;
        m->factored = false;
        std::memset(&m->last_stats, 0, sizeof(m->last_stats));

        const int64_t n = static_cast<int64_t>(sp_.size1());
        m->n = n;

        // Extract canonical 0-based lower-triangle CSC pattern (row >= col, strictly sorted)
        // from CasADi's CSC sparsity (`sp_.colind()`, `sp_.row()`).
        // If only upper-triangle entries exist in a column, mirror them cleanly.
        const casadi_int* colind = sp_.colind();
        const casadi_int* row = sp_.row();

        bool has_lower_offdiag = false;
        bool has_upper_offdiag = false;
        for (int64_t j = 0; j < n; ++j) {
            for (casadi_int k = colind[j]; k < colind[j + 1]; ++k) {
                const int64_t r = static_cast<int64_t>(row[k]);
                if (r > j) has_lower_offdiag = true;
                else if (r < j) has_upper_offdiag = true;
            }
        }

        m->col_ptr.assign(static_cast<size_t>(n) + 1, 0);
        m->row_idx.clear();
        m->src_nz_idx.clear();

        if (!has_lower_offdiag && has_upper_offdiag) {
            // Sparsity was supplied in upper-triangular CSC form: transpose into lower CSC.
            struct Entry {
                int64_t col;
                int64_t row;
                size_t src_idx;
            };
            std::vector<Entry> entries;
            entries.reserve(static_cast<size_t>(sp_.nnz()));
            for (int64_t j = 0; j < n; ++j) {
                for (casadi_int k = colind[j]; k < colind[j + 1]; ++k) {
                    const int64_t r = static_cast<int64_t>(row[k]);
                    const int64_t lo_r = std::max(r, j);
                    const int64_t lo_c = std::min(r, j);
                    entries.push_back(Entry{lo_c, lo_r, static_cast<size_t>(k)});
                }
            }
            std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
                if (a.col != b.col) return a.col < b.col;
                return a.row < b.row;
            });
            m->row_idx.reserve(entries.size());
            m->src_nz_idx.reserve(entries.size());
            for (const auto& e : entries) {
                m->col_ptr[static_cast<size_t>(e.col) + 1] += 1;
                m->row_idx.push_back(e.row);
                m->src_nz_idx.push_back(e.src_idx);
            }
            for (int64_t j = 0; j < n; ++j) {
                m->col_ptr[static_cast<size_t>(j) + 1] += m->col_ptr[static_cast<size_t>(j)];
            }
        } else {
            // Standard CasADi full-symmetric or lower-triangular CSC (rows already sorted per col).
            m->row_idx.reserve(static_cast<size_t>(sp_.nnz()));
            m->src_nz_idx.reserve(static_cast<size_t>(sp_.nnz()));
            for (int64_t j = 0; j < n; ++j) {
                for (casadi_int k = colind[j]; k < colind[j + 1]; ++k) {
                    const int64_t r = static_cast<int64_t>(row[k]);
                    if (r >= j) {
                        m->row_idx.push_back(r);
                        m->src_nz_idx.push_back(static_cast<size_t>(k));
                    }
                }
                m->col_ptr[static_cast<size_t>(j) + 1] =
                    static_cast<int64_t>(m->row_idx.size());
            }
        }

        m->csc_vals.assign(m->row_idx.size(), 0.0);
        m->sol_buf.assign(static_cast<size_t>(n), 0.0);

        const int32_t rc = native_hsl_create(&opts_, &m->handle);
        if (rc != NATIVE_HSL_OK || m->handle == nullptr) {
            return 1;
        }
        return 0;
    }

    void free_mem(void* mem) const override {
        delete static_cast<NativeHslMemory*>(mem);
    }

    int sfact(void* mem, const double* /*A*/) const override {
        auto m = static_cast<NativeHslMemory*>(mem);
        if (!m || !m->handle) return 1;

        const int32_t rc = native_hsl_analyze_csc(
            m->handle,
            m->n,
            m->col_ptr.data(),
            m->row_idx.empty() ? nullptr : m->row_idx.data()
        );
        if (rc != NATIVE_HSL_OK) {
            m->analyzed = false;
            m->factored = false;
            return 1;
        }
        native_hsl_get_stats(m->handle, &m->last_stats);
        m->analyzed = true;
        m->factored = false;
        return 0;
    }

    int nfact(void* mem, const double* A) const override {
        auto m = static_cast<NativeHslMemory*>(mem);
        if (!m || !m->handle || (A == nullptr && !m->src_nz_idx.empty())) return 1;

        if (!m->analyzed) {
            if (sfact(mem, A) != 0) return 1;
        }

        const size_t nnz = m->src_nz_idx.size();
        for (size_t p = 0; p < nnz; ++p) {
            const double v = A[m->src_nz_idx[p]];
            if (!std::isfinite(v)) {
                m->factored = false;
                return 1;
            }
            m->csc_vals[p] = v;
        }

        const int32_t rc = native_hsl_factor_csc(
            m->handle,
            m->n,
            m->col_ptr.data(),
            m->row_idx.empty() ? nullptr : m->row_idx.data(),
            m->csc_vals.empty() ? nullptr : m->csc_vals.data()
        );
        native_hsl_get_stats(m->handle, &m->last_stats);

        if (rc != NATIVE_HSL_OK || m->last_stats.inertia_zero > 0) {
            m->factored = false;
            return 1;
        }
        m->factored = true;
        return 0;
    }

    int solve(void* mem, const double* /*A*/, double* x, casadi_int nrhs, bool /*tr*/) const override {
        auto m = static_cast<NativeHslMemory*>(mem);
        if (!m || !m->handle || !m->factored) return 1;
        if (nrhs < 0 || (nrhs > 0 && x == nullptr)) return 1;

        // Symmetric LDL^T: A^T = A so `tr` does not change the solve.
        const size_t n = static_cast<size_t>(m->n);
        for (casadi_int r = 0; r < nrhs; ++r) {
            double* col_rhs = x + static_cast<size_t>(r) * n;
            const int32_t rc = native_hsl_solve(
                m->handle,
                m->n,
                col_rhs,
                m->sol_buf.data()
            );
            if (rc != NATIVE_HSL_OK) {
                return 1;
            }
            std::memcpy(col_rhs, m->sol_buf.data(), n * sizeof(double));
        }
        native_hsl_get_stats(m->handle, &m->last_stats);
        return 0;
    }

    casadi_int neig(void* mem, const double* /*A*/) const override {
        auto m = static_cast<NativeHslMemory*>(mem);
        casadi_assert(m && m->factored,
            "NativeHslInterface::neig called before a successful nfact()");
        return static_cast<casadi_int>(m->last_stats.inertia_neg);
    }

    casadi_int rank(void* mem, const double* /*A*/) const override {
        auto m = static_cast<NativeHslMemory*>(mem);
        casadi_assert(m && m->factored,
            "NativeHslInterface::rank called before a successful nfact()");
        return static_cast<casadi_int>(m->last_stats.inertia_pos + m->last_stats.inertia_neg);
    }

    void serialize_body(SerializingStream& s) const override {
        LinsolInternal::serialize_body(s);
        s.version("NativeHslInterface", 1);
        s.pack("NativeHslInterface::ordering", ordering_str_);
        s.pack("NativeHslInterface::pivot_strategy", pivot_strategy_str_);
        s.pack("NativeHslInterface::scaling", scaling_);
        s.pack("NativeHslInterface::nemin", nemin_);
        s.pack("NativeHslInterface::num_threads", num_threads_);
        s.pack("NativeHslInterface::max_ir_steps", max_ir_steps_);
        s.pack("NativeHslInterface::pivot_threshold", pivot_threshold_);
        s.pack("NativeHslInterface::small_pivot_tol", small_pivot_tol_);
        s.pack("NativeHslInterface::static_reg", static_reg_);
        s.pack("NativeHslInterface::ir_tol", ir_tol_);
    }

private:
    void sync_c_options() {
        native_hsl_default_options(&opts_);
        if (ordering_str_ == "amd") {
            opts_.ordering = NATIVE_HSL_ORDERING_AMD;
        } else if (ordering_str_ == "nd" || ordering_str_ == "nested_dissection") {
            opts_.ordering = NATIVE_HSL_ORDERING_ND;
        } else if (ordering_str_ == "natural") {
            opts_.ordering = NATIVE_HSL_ORDERING_NATURAL;
        } else {
            opts_.ordering = NATIVE_HSL_ORDERING_AUTO;
        }

        if (pivot_strategy_str_ == "bk" || pivot_strategy_str_ == "bunch_kaufman") {
            opts_.pivot_strategy = NATIVE_HSL_PIVOT_BK;
        } else if (pivot_strategy_str_ == "rook") {
            opts_.pivot_strategy = NATIVE_HSL_PIVOT_ROOK;
        } else {
            opts_.pivot_strategy = NATIVE_HSL_PIVOT_APTP;
        }

        opts_.scaling = scaling_ ? 1 : 0;
        opts_.nemin = nemin_;
        opts_.num_threads = num_threads_;
        opts_.max_ir_steps = max_ir_steps_;
        opts_.pivot_threshold = pivot_threshold_;
        opts_.small_pivot_tol = small_pivot_tol_;
        opts_.static_reg = static_reg_;
        opts_.ir_tol = ir_tol_;
    }

    NativeHslOptions opts_{};
    std::string ordering_str_;
    std::string pivot_strategy_str_;
    bool scaling_;
    int32_t nemin_;
    int32_t num_threads_;
    int32_t max_ir_steps_;
    double pivot_threshold_;
    double small_pivot_tol_;
    double static_reg_;
    double ir_tol_;
};

const Options NativeHslInterface::options_ = {
    &LinsolInternal::options_,
    {
        {"ordering",
         {OT_STRING, "Fill-reducing ordering: 'auto' (default), 'amd', 'nd', or 'natural'."}},
        {"pivot_strategy",
         {OT_STRING, "Dense frontal pivoting: 'aptp' (default), 'bk', or 'rook'."}},
        {"scaling",
         {OT_BOOL, "Enable Ruiz symmetric equilibration scaling (default: true)."}},
        {"nemin",
         {OT_INT, "Supernode amalgamation threshold >= 1 (default: 32)."}},
        {"num_threads",
         {OT_INT, "Worker threads (0 = automatic physical cores, default: 0)."}},
        {"max_ir_steps",
         {OT_INT, "Maximum iterative refinement steps >= 0 (default: 2)."}},
        {"pivot_threshold",
         {OT_DOUBLE, "Threshold pivoting parameter u in (0, 0.5] (default: 0.01)."}},
        {"small_pivot_tol",
         {OT_DOUBLE, "Zero-pivot tolerance >= 0 (default: 1e-15)."}},
        {"static_reg",
         {OT_DOUBLE, "Static diagonal regularization magnitude >= 0 (default: 0.0)."}},
        {"ir_tol",
         {OT_DOUBLE, "Target scaled backward error for iterative refinement (default: 1e-12)."}}
    }
};

const std::string NativeHslInterface::meta_doc =
    "Sparse symmetric indefinite multifrontal LDL^T linear solver backed by native-hsl.\n"
    "Supports exact inertia (neig), numerical rank (rank), Ruiz equilibration, and\n"
    "iterative refinement via the native_hsl C ABI (include/native_hsl.h).\n";

extern "C" CASADI_LINSOL_NATIVE_HSL_EXPORT
int casadi_register_linsol_native_hsl(LinsolInternal::Plugin* plugin) {
    plugin->creator = NativeHslInterface::creator;
    plugin->name = "native_hsl";
    plugin->doc = NativeHslInterface::meta_doc.c_str();
    plugin->version = CASADI_VERSION;
    plugin->options = &NativeHslInterface::options_;
    plugin->deserialize = &NativeHslInterface::deserialize;
    return 0;
}

extern "C" CASADI_LINSOL_NATIVE_HSL_EXPORT
void casadi_load_linsol_native_hsl() {
    LinsolInternal::registerPlugin(casadi_register_linsol_native_hsl);
}

} // namespace casadi
