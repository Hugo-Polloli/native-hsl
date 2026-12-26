// eigen_native_hsl.hpp -- Drop-in Eigen3 SparseSolverBase adapter for native-hsl.
//
// Provides `Eigen::NativeHslLDLT<MatrixType, UpLo>` conforming to Eigen3's
// `SparseSolverBase` interface (`compute`, `analyzePattern`, `factorize`,
// `solve`, `info`, `inertia`, `stats`).
//
// Supports:
//   - ColMajor and RowMajor sparse matrices (`double` scalar, arbitrary signed/unsigned StorageIndex)
//   - `Eigen::Lower` (default), `Eigen::Upper`, and `Eigen::Lower | Eigen::Upper`
//   - Dense single-RHS, dense multi-RHS, expression RHS, aliasing (`x = solver.solve(x)`),
//     and sparse RHS (inherited via `SparseSolverBase::_solve_impl`)
//   - Exact inertia reporting for symmetric indefinite / KKT systems

#ifndef EIGEN_NATIVE_HSL_HPP
#define EIGEN_NATIVE_HSL_HPP

#include "native_hsl.hpp"

#include <Eigen/SparseCore>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace Eigen {

template <typename MatrixType_, int UpLo_ = Eigen::Lower>
class NativeHslLDLT;

namespace internal {

template <typename MatrixType_, int UpLo_>
struct traits<NativeHslLDLT<MatrixType_, UpLo_>> {
    using MatrixType   = MatrixType_;
    using Scalar       = typename MatrixType::Scalar;
    using RealScalar   = typename MatrixType::RealScalar;
    using StorageIndex = typename MatrixType::StorageIndex;
};

} // namespace internal

/// Sparse direct symmetric indefinite LDL^T solver backed by `native-hsl`.
///
/// Drop-in compatible with `Eigen::SimplicialLDLT` and `Eigen::PardisoLDLT`:
///   - `compute(A)` performs symbolic analysis followed by numeric factorization.
///   - `analyzePattern(A)` followed by repeated `factorize(A_k)` reuses ordering and
///     supernodal structure across changing numerical values.
///   - `solve(b)` solves `A x = b` for dense vectors, dense matrices, expressions, or
///     sparse right-hand sides.
///
/// Thread safety: `solve()` mutates internal scratch buffers and updates `native-hsl`
/// solve statistics; do not call `solve()` concurrently on the same solver instance.
template <typename MatrixType_, int UpLo_>
class NativeHslLDLT : public SparseSolverBase<NativeHslLDLT<MatrixType_, UpLo_>> {
protected:
    using Base = SparseSolverBase<NativeHslLDLT<MatrixType_, UpLo_>>;
    using Base::derived;
    using Base::m_isInitialized;

public:
    using Base::_solve_impl;
    using Base::solve;

    using MatrixType   = MatrixType_;
    using Scalar       = typename MatrixType::Scalar;
    using RealScalar   = typename MatrixType::RealScalar;
    using StorageIndex = typename MatrixType::StorageIndex;

    static_assert(std::is_same_v<Scalar, double>,
                  "Eigen::NativeHslLDLT currently supports double-precision real matrices only.");
    static_assert(UpLo_ == Eigen::Lower || UpLo_ == Eigen::Upper ||
                      UpLo_ == (Eigen::Lower | Eigen::Upper),
                  "UpLo must be Eigen::Lower, Eigen::Upper, or Eigen::Lower | Eigen::Upper.");

    enum {
        UpLo                 = UpLo_,
        ColsAtCompileTime    = MatrixType::ColsAtCompileTime,
        MaxColsAtCompileTime = MatrixType::MaxColsAtCompileTime
    };

    /// Construct with default `native-hsl` options.
    NativeHslLDLT()
        : options_(native_hsl::Options::defaults()),
          solver_(init_solver(options_, last_status_, m_info_)) {
        m_isInitialized = false;
    }

    /// Construct with explicit `native-hsl` options.
    explicit NativeHslLDLT(const native_hsl::Options& opts)
        : options_(opts),
          solver_(init_solver(options_, last_status_, m_info_)) {
        m_isInitialized = false;
    }

    /// Construct and immediately compute the LDL^T factorization of `matrix`.
    explicit NativeHslLDLT(const MatrixType& matrix) : NativeHslLDLT() {
        compute(matrix);
    }

    /// Construct with explicit options and immediately factorize `matrix`.
    NativeHslLDLT(const MatrixType& matrix, const native_hsl::Options& opts)
        : NativeHslLDLT(opts) {
        if (m_info_ == Success) {
            compute(matrix);
        } else {
            m_isInitialized = true;
        }
    }

    ~NativeHslLDLT() = default;

    [[nodiscard]] Index rows() const noexcept { return static_cast<Index>(n_); }
    [[nodiscard]] Index cols() const noexcept { return static_cast<Index>(n_); }

    /// Reports whether the previous operation (`compute`, `analyzePattern`, `factorize`, `solve`) succeeded.
    [[nodiscard]] ComputationInfo info() const noexcept {
        eigen_assert(m_isInitialized && "NativeHslLDLT is not initialized.");
        return m_info_;
    }

    /// Returns the underlying `native_hsl::Status` from the most recent operation.
    [[nodiscard]] native_hsl::Status lastStatus() const noexcept {
        return last_status_;
    }

    /// Read current solver options.
    [[nodiscard]] const native_hsl::Options& options() const noexcept {
        return options_;
    }

    /// Replace solver options and reset the underlying handle (invalidating prior analysis/factorization).
    void setOptions(const native_hsl::Options& opts) {
        options_ = opts;
        n_ = 0;
        m_analysisIsOk_ = false;
        m_factorizationIsOk_ = false;
        m_isInitialized = false;
        solver_ = init_solver(options_, last_status_, m_info_);
    }

    /// Perform symbolic analysis followed by numeric LDL^T factorization.
    NativeHslLDLT& compute(const MatrixType& matrix) {
        analyzePattern(matrix);
        if (m_info_ == Success) {
            factorize(matrix);
        }
        return *this;
    }

    /// Perform symbolic analysis (ordering, elimination tree, supernodes) on `matrix`'s sparsity pattern.
    NativeHslLDLT& analyzePattern(const MatrixType& matrix) {
        m_isInitialized = true;
        m_analysisIsOk_ = false;
        m_factorizationIsOk_ = false;

        if (!solver_.valid()) {
            solver_ = init_solver(options_, last_status_, m_info_);
            if (!solver_.valid()) {
                return *this;
            }
        }

        if (!extract_lower_csc(matrix, /*with_values=*/false)) {
            last_status_ = native_hsl::Status::InvalidArgs;
            m_info_ = InvalidInput;
            return *this;
        }

        auto res = solver_.try_analyze_csc(n_, col_ptr_, row_idx_);
        if (!res) {
            last_status_ = res.error().status;
            m_info_ = map_status(last_status_);
            return *this;
        }

        last_status_ = native_hsl::Status::Ok;
        m_analysisIsOk_ = true;
        m_info_ = Success;
        return *this;
    }

    /// Perform numeric LDL^T factorization on `matrix`, reusing the symbolic pattern when compatible.
    NativeHslLDLT& factorize(const MatrixType& matrix) {
        m_isInitialized = true;
        m_factorizationIsOk_ = false;

        if (!solver_.valid()) {
            solver_ = init_solver(options_, last_status_, m_info_);
            if (!solver_.valid()) {
                return *this;
            }
        }

        if (!extract_lower_csc(matrix, /*with_values=*/true)) {
            last_status_ = native_hsl::Status::InvalidArgs;
            m_info_ = InvalidInput;
            return *this;
        }

        if (!m_analysisIsOk_ || solver_.dimension() != n_) {
            auto sym = solver_.try_analyze_csc(n_, col_ptr_, row_idx_);
            if (!sym) {
                last_status_ = sym.error().status;
                m_info_ = map_status(last_status_);
                return *this;
            }
            m_analysisIsOk_ = true;
        }

        auto res = solver_.try_factor_csc(n_, col_ptr_, row_idx_, values_);
        if (!res) {
            last_status_ = res.error().status;
            m_info_ = map_status(last_status_);
            return *this;
        }

        last_status_ = native_hsl::Status::Ok;
        m_factorizationIsOk_ = true;
        m_info_ = Success;
        return *this;
    }

    /// Matrix inertia `(n_pos, n_neg, n_zero)` from the most recent factorization.
    [[nodiscard]] native_hsl::Inertia inertia() const noexcept {
        if (!solver_.valid()) {
            return native_hsl::Inertia{};
        }
        auto res = solver_.try_inertia();
        return res ? *res : native_hsl::Inertia{};
    }

    /// Detailed symbolic, numeric, and solve statistics from `native-hsl`.
    [[nodiscard]] native_hsl::Stats stats() const noexcept {
        if (!solver_.valid()) {
            return native_hsl::Stats{};
        }
        auto res = solver_.try_stats();
        return res ? *res : native_hsl::Stats{};
    }

    /// Direct access to the underlying `native_hsl::Solver`.
    [[nodiscard]] const native_hsl::Solver& solver() const noexcept { return solver_; }
    [[nodiscard]] native_hsl::Solver& solver() noexcept { return solver_; }

    /// Internal Eigen `SparseSolverBase` hook for dense right-hand sides (vectors, matrices, expressions).
    template <typename Rhs, typename Dest>
    void _solve_impl(const MatrixBase<Rhs>& b, MatrixBase<Dest>& dest) const {
        eigen_assert(m_isInitialized && "NativeHslLDLT is not initialized.");
        eigen_assert(rows() == b.rows() && "NativeHslLDLT::solve(): RHS row count mismatch.");

        if (!m_factorizationIsOk_ || !solver_.valid() || b.rows() != rows()) {
            last_status_ = native_hsl::Status::InvalidArgs;
            m_info_ = InvalidInput;
            return;
        }

        const Index n = rows();
        const Index nrhs = b.cols();
        const auto n_sz = static_cast<std::size_t>(n);

        rhs_buf_.resize(n_sz);
        sol_buf_.resize(n_sz);

        Map<Matrix<double, Dynamic, 1>> rhs_map(rhs_buf_.data(), n);
        Map<const Matrix<double, Dynamic, 1>> sol_map(sol_buf_.data(), n);

        for (Index k = 0; k < nrhs; ++k) {
            // Materialize column k first so arbitrary expressions and aliasing (x = solver.solve(x)) are safe.
            rhs_map = b.col(k);
            auto res = solver_.try_solve(
                std::span<const double>(rhs_buf_),
                std::span<double>(sol_buf_)
            );
            if (!res) {
                last_status_ = res.error().status;
                m_info_ = map_status(last_status_);
                return;
            }
            dest.col(k) = sol_map;
        }

        last_status_ = native_hsl::Status::Ok;
        m_info_ = Success;
    }

private:
    static constexpr bool kIsRowMajor = (MatrixType::Flags & Eigen::RowMajorBit) != 0;

    static ComputationInfo map_status(native_hsl::Status status) noexcept {
        switch (status) {
            case native_hsl::Status::Ok:          return Success;
            case native_hsl::Status::InvalidArgs: return InvalidInput;
            case native_hsl::Status::Singular:
            case native_hsl::Status::Numeric:
            case native_hsl::Status::Panic:       return NumericalIssue;
        }
        return NumericalIssue;
    }

    static native_hsl::Solver init_solver(
        const native_hsl::Options& opts,
        native_hsl::Status& status_out,
        ComputationInfo& info_out
    ) noexcept {
        auto created = native_hsl::Solver::create(opts);
        if (!created) {
            status_out = created.error().status;
            info_out = map_status(status_out);
            return native_hsl::Solver::empty();
        }
        status_out = native_hsl::Status::Ok;
        info_out = Success;
        return std::move(*created);
    }

    /// Sort and sum any duplicate row indices within a single column slice `[start, end)`.
    /// Returns the new (compacted) end index for this column.
    std::size_t canonicalize_column(std::size_t start, std::size_t end, bool with_values) {
        if (end <= start + 1) {
            return end;
        }

        bool strictly_sorted = true;
        for (std::size_t p = start + 1; p < end; ++p) {
            if (row_idx_[p] <= row_idx_[p - 1]) {
                strictly_sorted = false;
                break;
            }
        }
        if (strictly_sorted) {
            return end;
        }

        const std::size_t count = end - start;
        col_scratch_.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            col_scratch_[i] = {row_idx_[start + i], with_values ? values_[start + i] : 0.0};
        }
        std::sort(col_scratch_.begin(), col_scratch_.end(),
                  [](const RowVal& a, const RowVal& b) { return a.row < b.row; });

        std::size_t out = start;
        std::size_t i = 0;
        while (i < count) {
            const std::int64_t r = col_scratch_[i].row;
            double sum = col_scratch_[i].val;
            ++i;
            while (i < count && col_scratch_[i].row == r) {
                sum += col_scratch_[i].val;
                ++i;
            }
            row_idx_[out] = r;
            if (with_values) {
                values_[out] = sum;
            }
            ++out;
        }
        return out;
    }

    /// Convert `matrix` into 0-based canonical lower-triangle CSC (`row >= col`, strictly sorted per column).
    bool extract_lower_csc(const MatrixType& matrix, bool with_values) {
        if (matrix.rows() <= 0 || matrix.rows() != matrix.cols()) {
            return false;
        }
        n_ = static_cast<std::int64_t>(matrix.rows());
        const auto n_sz = static_cast<std::size_t>(n_);

        // Direct single-pass layouts (no transpose needed):
        //   1. ColMajor + Lower (or Lower|Upper): column j keeps entries with row >= j.
        //   2. RowMajor + Upper: row j of upper triangle (col >= j) equals column j of lower A^T = A.
        constexpr bool direct_col_lower = (!kIsRowMajor && ((UpLo_ & Eigen::Lower) != 0));
        constexpr bool direct_row_upper = (kIsRowMajor && (UpLo_ == Eigen::Upper));

        if constexpr (direct_col_lower || direct_row_upper) {
            col_ptr_.resize(n_sz + 1);
            row_idx_.clear();
            if (with_values) {
                values_.clear();
            }

            const std::size_t reserve_est = static_cast<std::size_t>(matrix.nonZeros());
            if (row_idx_.capacity() < reserve_est) {
                row_idx_.reserve(reserve_est);
            }
            if (with_values && values_.capacity() < reserve_est) {
                values_.reserve(reserve_est);
            }

            col_ptr_[0] = 0;
            for (Index outer = 0; outer < matrix.outerSize(); ++outer) {
                const std::size_t col_start = row_idx_.size();
                for (typename MatrixType::InnerIterator it(matrix, outer); it; ++it) {
                    const std::int64_t r = static_cast<std::int64_t>(it.row());
                    const std::int64_t c = static_cast<std::int64_t>(it.col());
                    if constexpr (direct_col_lower) {
                        if (r >= c) {
                            row_idx_.push_back(r);
                            if (with_values) {
                                values_.push_back(static_cast<double>(it.value()));
                            }
                        }
                    } else {
                        // RowMajor + Upper: (r, c) with c >= r -> lower CSC column r, row c.
                        if (c >= r) {
                            row_idx_.push_back(c);
                            if (with_values) {
                                values_.push_back(static_cast<double>(it.value()));
                            }
                        }
                    }
                }
                const std::size_t new_end = canonicalize_column(col_start, row_idx_.size(), with_values);
                row_idx_.resize(new_end);
                if (with_values) {
                    values_.resize(new_end);
                }
                col_ptr_[static_cast<std::size_t>(outer) + 1] = static_cast<std::int64_t>(new_end);
            }
            return true;
        } else {
            // Transpose layouts (2-pass O(nnz + n) counting sort into lower CSC):
            //   1. ColMajor + Upper: keep r <= c, emit at (col' = r, row' = c).
            //   2. RowMajor + Lower (or Lower|Upper): keep r >= c, emit at (col' = c, row' = r).
            col_ptr_.assign(n_sz + 1, 0);

            for (Index outer = 0; outer < matrix.outerSize(); ++outer) {
                for (typename MatrixType::InnerIterator it(matrix, outer); it; ++it) {
                    const std::int64_t r = static_cast<std::int64_t>(it.row());
                    const std::int64_t c = static_cast<std::int64_t>(it.col());
                    if constexpr (!kIsRowMajor) {
                        // ColMajor + Upper
                        if (r <= c) {
                            col_ptr_[static_cast<std::size_t>(r) + 1] += 1;
                        }
                    } else {
                        // RowMajor + Lower / Lower|Upper
                        if (r >= c) {
                            col_ptr_[static_cast<std::size_t>(c) + 1] += 1;
                        }
                    }
                }
            }

            for (std::size_t j = 0; j < n_sz; ++j) {
                col_ptr_[j + 1] += col_ptr_[j];
            }

            const auto total_nnz = static_cast<std::size_t>(col_ptr_[n_sz]);
            row_idx_.resize(total_nnz);
            if (with_values) {
                values_.resize(total_nnz);
            }
            work_ptr_ = col_ptr_;

            for (Index outer = 0; outer < matrix.outerSize(); ++outer) {
                for (typename MatrixType::InnerIterator it(matrix, outer); it; ++it) {
                    const std::int64_t r = static_cast<std::int64_t>(it.row());
                    const std::int64_t c = static_cast<std::int64_t>(it.col());
                    if constexpr (!kIsRowMajor) {
                        if (r <= c) {
                            const auto dst = static_cast<std::size_t>(work_ptr_[static_cast<std::size_t>(r)]++);
                            row_idx_[dst] = c;
                            if (with_values) {
                                values_[dst] = static_cast<double>(it.value());
                            }
                        }
                    } else {
                        if (r >= c) {
                            const auto dst = static_cast<std::size_t>(work_ptr_[static_cast<std::size_t>(c)]++);
                            row_idx_[dst] = r;
                            if (with_values) {
                                values_[dst] = static_cast<double>(it.value());
                            }
                        }
                    }
                }
            }

            // Compact any duplicate entries if the input matrix was non-canonical.
            std::size_t write_pos = 0;
            bool compacted = false;
            for (std::size_t j = 0; j < n_sz; ++j) {
                const auto orig_start = static_cast<std::size_t>(col_ptr_[j]);
                const auto orig_end = static_cast<std::size_t>(col_ptr_[j + 1]);
                if (compacted) {
                    const std::size_t len = orig_end - orig_start;
                    for (std::size_t k = 0; k < len; ++k) {
                        row_idx_[write_pos + k] = row_idx_[orig_start + k];
                        if (with_values) {
                            values_[write_pos + k] = values_[orig_start + k];
                        }
                    }
                }
                const std::size_t col_start = compacted ? write_pos : orig_start;
                const std::size_t col_end = col_start + (orig_end - orig_start);
                const std::size_t new_end = canonicalize_column(col_start, col_end, with_values);
                if (new_end != col_end) {
                    compacted = true;
                }
                col_ptr_[j] = static_cast<std::int64_t>(col_start);
                write_pos = new_end;
            }
            col_ptr_[n_sz] = static_cast<std::int64_t>(write_pos);
            if (compacted) {
                row_idx_.resize(write_pos);
                if (with_values) {
                    values_.resize(write_pos);
                }
            }
            return true;
        }
    }

    struct RowVal {
        std::int64_t row;
        double val;
    };

    native_hsl::Options options_;
    mutable native_hsl::Solver solver_;
    mutable native_hsl::Status last_status_{native_hsl::Status::Ok};
    mutable ComputationInfo m_info_{Success};

    std::int64_t n_{0};
    bool m_analysisIsOk_{false};
    bool m_factorizationIsOk_{false};

    // Reusable buffers across repeated analyzePattern / factorize / solve calls.
    std::vector<std::int64_t> col_ptr_;
    std::vector<std::int64_t> row_idx_;
    std::vector<std::int64_t> work_ptr_;
    std::vector<double> values_;
    std::vector<RowVal> col_scratch_;
    mutable std::vector<double> rhs_buf_;
    mutable std::vector<double> sol_buf_;
};

} // namespace Eigen

#endif // EIGEN_NATIVE_HSL_HPP
