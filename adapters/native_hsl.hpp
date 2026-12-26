// native_hsl.hpp -- Header-only C++20 RAII wrapper for native-hsl (symmetric indefinite LDL^T).
//
// Wraps the C99 ABI in `include/native_hsl.h` with:
//   - Move-only RAII solver ownership (`native_hsl::Solver`)
//   - `std::span` / `std::vector` zero-copy CSC and triplet entry points
//   - Dual error handling: exceptions (`native_hsl::Exception`) and `native_hsl::Expected<T, Error>`
//     (aliases `std::expected` on C++23 toolchains; standards-shaped fallback on C++20)
//   - `std::error_code` integration for `native_hsl::Status`

#ifndef NATIVE_HSL_HPP
#define NATIVE_HSL_HPP

#include "native_hsl.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#if defined(__has_include)
#  if __has_include(<version>)
#    include <version>
#  endif
#  if defined(__cpp_lib_expected) && (__cpp_lib_expected >= 202202L) && __has_include(<expected>)
#    include <expected>
#    define NATIVE_HSL_USE_STD_EXPECTED 1
#  endif
#endif

#ifndef NATIVE_HSL_USE_STD_EXPECTED
#  define NATIVE_HSL_USE_STD_EXPECTED 0
#endif

namespace native_hsl {

static_assert(std::is_standard_layout_v<NativeHslOptions>,
              "NativeHslOptions must remain standard-layout for C ABI compatibility.");
static_assert(std::is_trivially_copyable_v<NativeHslStats>,
              "NativeHslStats must remain trivially copyable for C ABI compatibility.");

/// Status codes returned by the native-hsl C ABI.
enum class Status : std::int32_t {
    Ok              = NATIVE_HSL_OK,
    InvalidArgs     = NATIVE_HSL_ERR_INVALID_ARGS,
    Singular        = NATIVE_HSL_ERR_SINGULAR,
    Numeric         = NATIVE_HSL_ERR_NUMERIC,
    PatternMismatch = NATIVE_HSL_ERR_PATTERN_MISMATCH,
    OutOfMemory     = NATIVE_HSL_ERR_OOM,
    Panic           = NATIVE_HSL_ERR_PANIC,
};

/// Human-readable description of a `Status` code.
[[nodiscard]] constexpr std::string_view status_message(Status status) noexcept {
    switch (status) {
        case Status::Ok:              return "ok";
        case Status::InvalidArgs:     return "invalid arguments, null pointer, or non-finite input";
        case Status::Singular:        return "singular matrix (zero pivot encountered)";
        case Status::Numeric:         return "numerical or internal solver failure";
        case Status::PatternMismatch: return "sparsity pattern differs from cached symbolic analysis";
        case Status::OutOfMemory:     return "memory allocation failed";
        case Status::Panic:           return "internal Rust panic caught across FFI boundary";
    }
    return "unknown native-hsl status code";
}

/// Convert a raw C status code to `Status`.
[[nodiscard]] constexpr Status status_from_c(std::int32_t code) noexcept {
    switch (code) {
        case NATIVE_HSL_OK:                   return Status::Ok;
        case NATIVE_HSL_ERR_INVALID_ARGS:     return Status::InvalidArgs;
        case NATIVE_HSL_ERR_SINGULAR:         return Status::Singular;
        case NATIVE_HSL_ERR_NUMERIC:          return Status::Numeric;
        case NATIVE_HSL_ERR_PATTERN_MISMATCH: return Status::PatternMismatch;
        case NATIVE_HSL_ERR_OOM:              return Status::OutOfMemory;
        case NATIVE_HSL_ERR_PANIC:            return Status::Panic;
        default:                              return Status::Numeric;
    }
}

/// `std::error_category` integration for `native_hsl::Status`.
class ErrorCategory final : public std::error_category {
public:
    [[nodiscard]] const char* name() const noexcept override {
        return "native_hsl";
    }

    [[nodiscard]] std::string message(int ev) const override {
        return std::string(status_message(status_from_c(static_cast<std::int32_t>(ev))));
    }
};

[[nodiscard]] inline const std::error_category& error_category() noexcept {
    static const ErrorCategory category{};
    return category;
}

[[nodiscard]] inline std::error_code make_error_code(Status status) noexcept {
    return std::error_code(static_cast<int>(status), error_category());
}

/// Fill-reducing ordering strategy.
enum class Ordering : std::int32_t {
    Auto             = NATIVE_HSL_ORDERING_AUTO,
    Amd              = NATIVE_HSL_ORDERING_AMD,
    NestedDissection = NATIVE_HSL_ORDERING_ND,
    Natural          = NATIVE_HSL_ORDERING_NATURAL,
};

/// Dense frontal pivoting strategy.
enum class PivotStrategy : std::int32_t {
    Aptp         = NATIVE_HSL_PIVOT_APTP,
    BunchKaufman = NATIVE_HSL_PIVOT_BK,
    Rook         = NATIVE_HSL_PIVOT_ROOK,
};

/// Structured error payload carried by `Expected<T, Error>`.
struct Error {
    Status status{Status::Numeric};
    std::string context{};

    [[nodiscard]] std::error_code code() const noexcept {
        return make_error_code(status);
    }

    [[nodiscard]] std::string message() const {
        const std::string_view desc = status_message(status);
        if (context.empty()) {
            return std::string(desc);
        }
        std::string out;
        out.reserve(context.size() + 2 + desc.size());
        out.append(context);
        out.append(": ");
        out.append(desc);
        return out;
    }

    [[nodiscard]] bool operator==(const Error&) const noexcept = default;
};

/// Exception thrown by the throwing `Solver` API.
class Exception : public std::runtime_error {
public:
    explicit Exception(const Error& err)
        : std::runtime_error(err.message()), error_(err) {}

    Exception(Status status, std::string context)
        : Exception(Error{status, std::move(context)}) {}

    [[nodiscard]] Status status() const noexcept { return error_.status; }
    [[nodiscard]] const Error& error() const noexcept { return error_; }
    [[nodiscard]] std::error_code code() const noexcept { return error_.code(); }

private:
    Error error_;
};

#if NATIVE_HSL_USE_STD_EXPECTED

template <typename E>
using Unexpected = std::unexpected<E>;

template <typename T, typename E = Error>
using Expected = std::expected<T, E>;

template <typename E>
[[nodiscard]] constexpr Unexpected<std::decay_t<E>> make_unexpected(E&& err) {
    return Unexpected<std::decay_t<E>>(std::forward<E>(err));
}

#else

/// C++20 `std::unexpected`-compatible error wrapper.
template <typename E>
class Unexpected {
public:
    constexpr explicit Unexpected(const E& err) : error_(err) {}
    constexpr explicit Unexpected(E&& err) noexcept(std::is_nothrow_move_constructible_v<E>)
        : error_(std::move(err)) {}

    [[nodiscard]] constexpr const E& error() const& noexcept { return error_; }
    [[nodiscard]] constexpr E& error() & noexcept { return error_; }
    [[nodiscard]] constexpr E&& error() && noexcept { return std::move(error_); }

private:
    E error_;
};

template <typename E>
[[nodiscard]] constexpr Unexpected<std::decay_t<E>> make_unexpected(E&& err) {
    return Unexpected<std::decay_t<E>>(std::forward<E>(err));
}

/// C++20 `std::expected`-shaped result type used when compiling without C++23 `<expected>`.
template <typename T, typename E = Error>
class Expected {
public:
    using value_type = T;
    using error_type = E;

    constexpr Expected(const T& val) : storage_(std::in_place_index<0>, val) {}
    constexpr Expected(T&& val) noexcept(std::is_nothrow_move_constructible_v<T>)
        : storage_(std::in_place_index<0>, std::move(val)) {}

    constexpr Expected(const Unexpected<E>& unexp) : storage_(std::in_place_index<1>, unexp.error()) {}
    constexpr Expected(Unexpected<E>&& unexp) noexcept(std::is_nothrow_move_constructible_v<E>)
        : storage_(std::in_place_index<1>, std::move(unexp.error())) {}

    [[nodiscard]] constexpr bool has_value() const noexcept { return storage_.index() == 0; }
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return has_value(); }

    [[nodiscard]] constexpr T& value() & {
        if (!has_value()) {
            throw_bad_access();
        }
        return std::get<0>(storage_);
    }

    [[nodiscard]] constexpr const T& value() const& {
        if (!has_value()) {
            throw_bad_access();
        }
        return std::get<0>(storage_);
    }

    [[nodiscard]] constexpr T&& value() && {
        if (!has_value()) {
            throw_bad_access();
        }
        return std::get<0>(std::move(storage_));
    }

    [[nodiscard]] constexpr T& operator*() & noexcept { return std::get<0>(storage_); }
    [[nodiscard]] constexpr const T& operator*() const& noexcept { return std::get<0>(storage_); }
    [[nodiscard]] constexpr T&& operator*() && noexcept { return std::get<0>(std::move(storage_)); }

    [[nodiscard]] constexpr T* operator->() noexcept { return &std::get<0>(storage_); }
    [[nodiscard]] constexpr const T* operator->() const noexcept { return &std::get<0>(storage_); }

    template <typename U>
    [[nodiscard]] constexpr T value_or(U&& fallback) const& {
        return has_value() ? std::get<0>(storage_) : static_cast<T>(std::forward<U>(fallback));
    }

    template <typename U>
    [[nodiscard]] constexpr T value_or(U&& fallback) && {
        return has_value() ? std::get<0>(std::move(storage_))
                           : static_cast<T>(std::forward<U>(fallback));
    }

    [[nodiscard]] constexpr E& error() & noexcept { return std::get<1>(storage_); }
    [[nodiscard]] constexpr const E& error() const& noexcept { return std::get<1>(storage_); }
    [[nodiscard]] constexpr E&& error() && noexcept { return std::get<1>(std::move(storage_)); }

private:
    [[noreturn]] void throw_bad_access() const {
        if constexpr (std::is_same_v<E, Error>) {
            throw Exception(std::get<1>(storage_));
        } else {
            throw std::runtime_error("native_hsl::Expected does not hold a value");
        }
    }

    std::variant<T, E> storage_;
};

/// `void` specialization of `Expected<void, E>`.
template <typename E>
class Expected<void, E> {
public:
    using value_type = void;
    using error_type = E;

    constexpr Expected() noexcept : storage_(std::in_place_index<0>) {}
    constexpr Expected(const Unexpected<E>& unexp) : storage_(std::in_place_index<1>, unexp.error()) {}
    constexpr Expected(Unexpected<E>&& unexp) noexcept(std::is_nothrow_move_constructible_v<E>)
        : storage_(std::in_place_index<1>, std::move(unexp.error())) {}

    [[nodiscard]] constexpr bool has_value() const noexcept { return storage_.index() == 0; }
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return has_value(); }

    constexpr void value() const {
        if (!has_value()) {
            if constexpr (std::is_same_v<E, Error>) {
                throw Exception(std::get<1>(storage_));
            } else {
                throw std::runtime_error("native_hsl::Expected<void> holds an error");
            }
        }
    }

    [[nodiscard]] constexpr E& error() & noexcept { return std::get<1>(storage_); }
    [[nodiscard]] constexpr const E& error() const& noexcept { return std::get<1>(storage_); }
    [[nodiscard]] constexpr E&& error() && noexcept { return std::get<1>(std::move(storage_)); }

private:
    std::variant<std::monostate, E> storage_;
};

#endif // NATIVE_HSL_USE_STD_EXPECTED

/// Symmetric matrix inertia (eigenvalue sign counts of D in P A P^T = L D L^T).
struct Inertia {
    std::int64_t positive{0};
    std::int64_t negative{0};
    std::int64_t zero{0};

    [[nodiscard]] constexpr std::int64_t total() const noexcept {
        return positive + negative + zero;
    }
    [[nodiscard]] constexpr bool is_singular() const noexcept {
        return zero > 0;
    }
    [[nodiscard]] constexpr bool is_spd() const noexcept {
        return positive > 0 && negative == 0 && zero == 0;
    }
    [[nodiscard]] constexpr bool is_indefinite() const noexcept {
        return positive > 0 && negative > 0;
    }
    [[nodiscard]] constexpr bool operator==(const Inertia&) const noexcept = default;
};

/// Solver configuration aggregate (supports C++20 designated initializers).
struct Options {
    Ordering ordering{Ordering::Auto};
    PivotStrategy pivot_strategy{PivotStrategy::Aptp};
    bool scaling{true};
    std::int32_t nemin{32};
    std::int32_t num_threads{0};
    std::int32_t max_ir_steps{2};
    double pivot_threshold{0.01};
    double small_pivot_tol{1e-15};
    double static_reg{0.0};
    double ir_tol{1e-12};

    /// Query the linked `native_hsl` shared library for its exact runtime defaults.
    [[nodiscard]] static Options defaults() noexcept {
        NativeHslOptions raw{};
        if (native_hsl_default_options(&raw) == NATIVE_HSL_OK) {
            return from_c(raw);
        }
        return Options{};
    }

    /// Convert to the C ABI `NativeHslOptions` struct.
    [[nodiscard]] constexpr NativeHslOptions to_c() const noexcept {
        NativeHslOptions raw{};
        raw.ordering        = static_cast<std::int32_t>(ordering);
        raw.pivot_strategy  = static_cast<std::int32_t>(pivot_strategy);
        raw.scaling         = scaling ? 1 : 0;
        raw.nemin           = nemin;
        raw.num_threads     = num_threads;
        raw.max_ir_steps    = max_ir_steps;
        raw.pivot_threshold = pivot_threshold;
        raw.small_pivot_tol = small_pivot_tol;
        raw.static_reg      = static_reg;
        raw.ir_tol          = ir_tol;
        return raw;
    }

    /// Construct from the C ABI `NativeHslOptions` struct.
    [[nodiscard]] static constexpr Options from_c(const NativeHslOptions& raw) noexcept {
        Options opts{};
        opts.ordering        = static_cast<Ordering>(raw.ordering);
        opts.pivot_strategy  = static_cast<PivotStrategy>(raw.pivot_strategy);
        opts.scaling         = (raw.scaling != 0);
        opts.nemin           = raw.nemin;
        opts.num_threads     = raw.num_threads;
        opts.max_ir_steps    = raw.max_ir_steps;
        opts.pivot_threshold = raw.pivot_threshold;
        opts.small_pivot_tol = raw.small_pivot_tol;
        opts.static_reg      = raw.static_reg;
        opts.ir_tol          = raw.ir_tol;
        return opts;
    }
};

/// Factorization and solve diagnostics mirroring `NativeHslStats`.
struct Stats {
    std::int64_t n{0};
    std::int64_t nnz_a{0};
    std::int64_t nnz_l{0};
    std::int64_t num_supernodes{0};
    std::int64_t max_front_size{0};
    std::int64_t num_2x2_pivots{0};
    std::int64_t num_delayed_pivots{0};
    std::int64_t num_zero_pivots{0};
    std::int64_t inertia_pos{0};
    std::int64_t inertia_neg{0};
    std::int64_t inertia_zero{0};
    double symbolic_ms{0.0};
    double factor_ms{0.0};
    double solve_ms{0.0};
    std::int64_t ir_steps{0};
    double backward_error{0.0};

    [[nodiscard]] constexpr Inertia inertia() const noexcept {
        return Inertia{inertia_pos, inertia_neg, inertia_zero};
    }

    [[nodiscard]] static constexpr Stats from_c(const NativeHslStats& raw) noexcept {
        Stats s{};
        s.n                  = raw.n;
        s.nnz_a              = raw.nnz_a;
        s.nnz_l              = raw.nnz_l;
        s.num_supernodes     = raw.num_supernodes;
        s.max_front_size     = raw.max_front_size;
        s.num_2x2_pivots     = raw.num_2x2_pivots;
        s.num_delayed_pivots = raw.num_delayed_pivots;
        s.num_zero_pivots    = raw.num_zero_pivots;
        s.inertia_pos        = raw.inertia_pos;
        s.inertia_neg        = raw.inertia_neg;
        s.inertia_zero       = raw.inertia_zero;
        s.symbolic_ms        = raw.symbolic_ms;
        s.factor_ms          = raw.factor_ms;
        s.solve_ms           = raw.solve_ms;
        s.ir_steps           = raw.ir_steps;
        s.backward_error     = raw.backward_error;
        return s;
    }
};

/// Move-only RAII wrapper around `NativeHslHandle*`.
///
/// Thread safety: Distinct `Solver` instances may be used concurrently.
/// A single `Solver` instance is not safe for concurrent calls (including `solve`,
/// which updates internal solve timing and iterative-refinement diagnostics).
class Solver {
public:
    /// Construct a solver using the linked library's default options.
    /// Throws `native_hsl::Exception` if handle creation fails.
    Solver() {
        auto created = create();
        if (!created) {
            throw Exception(created.error());
        }
        *this = std::move(*created);
    }

    /// Construct a solver with explicit options.
    /// Throws `native_hsl::Exception` if options are invalid or handle creation fails.
    explicit Solver(const Options& opts) {
        auto created = create(opts);
        if (!created) {
            throw Exception(created.error());
        }
        *this = std::move(*created);
    }

    ~Solver() = default;

    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;

    Solver(Solver&& other) noexcept
        : handle_(std::move(other.handle_)),
          dim_(std::exchange(other.dim_, 0)),
          analyzed_(std::exchange(other.analyzed_, false)),
          factored_(std::exchange(other.factored_, false)) {}

    Solver& operator=(Solver&& other) noexcept {
        if (this != &other) {
            handle_   = std::move(other.handle_);
            dim_      = std::exchange(other.dim_, 0);
            analyzed_ = std::exchange(other.analyzed_, false);
            factored_ = std::exchange(other.factored_, false);
        }
        return *this;
    }

    /// Non-throwing factory using default library options.
    [[nodiscard]] static Expected<Solver> create() {
        NativeHslHandle* raw = nullptr;
        const std::int32_t rc = native_hsl_create(nullptr, &raw);
        if (rc != NATIVE_HSL_OK || raw == nullptr) {
            return make_unexpected(Error{status_from_c(rc), "native_hsl_create"});
        }
        return Solver(HandlePtr(raw));
    }

    /// Non-throwing factory using explicit options.
    [[nodiscard]] static Expected<Solver> create(const Options& opts) {
        const NativeHslOptions c_opts = opts.to_c();
        NativeHslHandle* raw = nullptr;
        const std::int32_t rc = native_hsl_create(&c_opts, &raw);
        if (rc != NATIVE_HSL_OK || raw == nullptr) {
            return make_unexpected(Error{status_from_c(rc), "native_hsl_create"});
        }
        return Solver(HandlePtr(raw));
    }

    /// Create an empty (null-handle) solver without invoking the C ABI.
    [[nodiscard]] static Solver empty() noexcept {
        return Solver(HandlePtr{nullptr});
    }

    /// True if this instance owns a live `NativeHslHandle`.
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    /// Matrix dimension from the most recent successful analysis/factorization (0 if none).
    [[nodiscard]] std::int64_t dimension() const noexcept { return dim_; }
    [[nodiscard]] bool is_analyzed() const noexcept { return analyzed_; }
    [[nodiscard]] bool is_factored() const noexcept { return factored_; }

    /// Raw handle access for low-level interop. Ownership remains with `Solver`.
    [[nodiscard]] NativeHslHandle* native_handle() noexcept { return handle_.get(); }
    [[nodiscard]] const NativeHslHandle* native_handle() const noexcept { return handle_.get(); }

    /// Destroy the owned handle immediately, leaving the solver in the moved-from state.
    void reset() noexcept {
        handle_.reset();
        dim_ = 0;
        analyzed_ = false;
        factored_ = false;
    }

    // -------------------------------------------------------------------------
    // Non-throwing (`Expected`) API
    // -------------------------------------------------------------------------

    /// Symbolic analysis on a 0-based lower-triangle CSC sparsity pattern.
    /// `col_ptr` must have length `n + 1`; `row_idx` must have length `col_ptr[n]`.
    [[nodiscard]] Expected<void> try_analyze_csc(
        std::int64_t n,
        std::span<const std::int64_t> col_ptr,
        std::span<const std::int64_t> row_idx
    ) {
        if (auto err = validate_csc_pattern(n, col_ptr, row_idx, "analyze_csc")) {
            return make_unexpected(std::move(*err));
        }
        const std::int32_t rc = native_hsl_analyze_csc(
            handle_.get(),
            n,
            col_ptr.data(),
            row_idx.empty() ? nullptr : row_idx.data()
        );
        if (rc != NATIVE_HSL_OK) {
            factored_ = false;
            return make_unexpected(Error{status_from_c(rc), "native_hsl_analyze_csc"});
        }
        dim_ = n;
        analyzed_ = true;
        factored_ = false;
        return {};
    }

    /// Symbolic analysis inferring `n = col_ptr.size() - 1`.
    [[nodiscard]] Expected<void> try_analyze_csc(
        std::span<const std::int64_t> col_ptr,
        std::span<const std::int64_t> row_idx
    ) {
        if (col_ptr.size() < 2) {
            return make_unexpected(Error{Status::InvalidArgs, "analyze_csc: col_ptr.size() < 2"});
        }
        return try_analyze_csc(static_cast<std::int64_t>(col_ptr.size() - 1), col_ptr, row_idx);
    }

    /// Numeric LDL^T factorization on a 0-based lower-triangle CSC matrix.
    [[nodiscard]] Expected<void> try_factor_csc(
        std::int64_t n,
        std::span<const std::int64_t> col_ptr,
        std::span<const std::int64_t> row_idx,
        std::span<const double> values
    ) {
        if (auto err = validate_csc_pattern(n, col_ptr, row_idx, "factor_csc")) {
            return make_unexpected(std::move(*err));
        }
        if (values.size() != row_idx.size()) {
            return make_unexpected(Error{
                Status::InvalidArgs,
                "factor_csc: values.size() does not match row_idx.size()"
            });
        }
        const std::int32_t rc = native_hsl_factor_csc(
            handle_.get(),
            n,
            col_ptr.data(),
            row_idx.empty() ? nullptr : row_idx.data(),
            values.empty() ? nullptr : values.data()
        );
        if (rc != NATIVE_HSL_OK) {
            factored_ = false;
            return make_unexpected(Error{status_from_c(rc), "native_hsl_factor_csc"});
        }
        dim_ = n;
        analyzed_ = true;
        factored_ = true;
        return {};
    }

    /// Numeric LDL^T factorization inferring `n = col_ptr.size() - 1`.
    [[nodiscard]] Expected<void> try_factor_csc(
        std::span<const std::int64_t> col_ptr,
        std::span<const std::int64_t> row_idx,
        std::span<const double> values
    ) {
        if (col_ptr.size() < 2) {
            return make_unexpected(Error{Status::InvalidArgs, "factor_csc: col_ptr.size() < 2"});
        }
        return try_factor_csc(
            static_cast<std::int64_t>(col_ptr.size() - 1),
            col_ptr,
            row_idx,
            values
        );
    }

    /// Symbolic analysis from 0-based symmetric triplets (any triangle, duplicates allowed).
    [[nodiscard]] Expected<void> try_analyze_triplets(
        std::int64_t n,
        std::span<const std::int64_t> rows,
        std::span<const std::int64_t> cols
    ) {
        if (!handle_) {
            return make_unexpected(Error{Status::InvalidArgs, "analyze_triplets: moved-from solver"});
        }
        if (n <= 0 || rows.size() != cols.size()) {
            return make_unexpected(Error{Status::InvalidArgs, "analyze_triplets: invalid dimension or span lengths"});
        }
        const auto nnz = static_cast<std::int64_t>(rows.size());
        const std::int32_t rc = native_hsl_analyze_triplets(
            handle_.get(),
            n,
            nnz,
            rows.empty() ? nullptr : rows.data(),
            cols.empty() ? nullptr : cols.data()
        );
        if (rc != NATIVE_HSL_OK) {
            factored_ = false;
            return make_unexpected(Error{status_from_c(rc), "native_hsl_analyze_triplets"});
        }
        dim_ = n;
        analyzed_ = true;
        factored_ = false;
        return {};
    }

    /// Numeric LDL^T factorization from 0-based symmetric triplets (duplicates summed).
    [[nodiscard]] Expected<void> try_factor_triplets(
        std::int64_t n,
        std::span<const std::int64_t> rows,
        std::span<const std::int64_t> cols,
        std::span<const double> values
    ) {
        if (!handle_) {
            return make_unexpected(Error{Status::InvalidArgs, "factor_triplets: moved-from solver"});
        }
        if (n <= 0 || rows.size() != cols.size() || rows.size() != values.size()) {
            return make_unexpected(Error{Status::InvalidArgs, "factor_triplets: invalid dimension or span lengths"});
        }
        const auto nnz = static_cast<std::int64_t>(rows.size());
        const std::int32_t rc = native_hsl_factor_triplets(
            handle_.get(),
            n,
            nnz,
            rows.empty() ? nullptr : rows.data(),
            cols.empty() ? nullptr : cols.data(),
            values.empty() ? nullptr : values.data()
        );
        if (rc != NATIVE_HSL_OK) {
            factored_ = false;
            return make_unexpected(Error{status_from_c(rc), "native_hsl_factor_triplets"});
        }
        dim_ = n;
        analyzed_ = true;
        factored_ = true;
        return {};
    }

    /// Solve `A * sol = rhs` into a caller-provided buffer (`rhs.data() == sol.data()` is safe).
    [[nodiscard]] Expected<void> try_solve(
        std::span<const double> rhs,
        std::span<double> sol
    ) {
        if (!handle_) {
            return make_unexpected(Error{Status::InvalidArgs, "solve: moved-from solver"});
        }
        if (rhs.empty() || rhs.size() != sol.size()) {
            return make_unexpected(Error{Status::InvalidArgs, "solve: rhs and sol spans must be non-empty and equal length"});
        }
        if (dim_ > 0 && rhs.size() != static_cast<std::size_t>(dim_)) {
            return make_unexpected(Error{Status::InvalidArgs, "solve: rhs length does not match matrix dimension"});
        }
        const auto n = static_cast<std::int64_t>(rhs.size());
        const std::int32_t rc = native_hsl_solve(handle_.get(), n, rhs.data(), sol.data());
        if (rc != NATIVE_HSL_OK) {
            return make_unexpected(Error{status_from_c(rc), "native_hsl_solve"});
        }
        return {};
    }

    /// Solve `A * x = rhs` and return an owned `std::vector<double>`.
    [[nodiscard]] Expected<std::vector<double>> try_solve(std::span<const double> rhs) {
        std::vector<double> sol(rhs.size(), 0.0);
        auto res = try_solve(rhs, std::span<double>(sol));
        if (!res) {
            return make_unexpected(std::move(res.error()));
        }
        return sol;
    }

    /// Solve `A * x = b` in place (overwriting `rhs_and_sol`).
    [[nodiscard]] Expected<void> try_solve_in_place(std::span<double> rhs_and_sol) {
        return try_solve(std::span<const double>(rhs_and_sol.data(), rhs_and_sol.size()), rhs_and_sol);
    }

    /// Solve `A * X = B` for `nrhs` column-major right-hand sides (`len == nrhs * dim`).
    [[nodiscard]] Expected<void> try_solve_multi(
        std::int64_t nrhs,
        std::span<const double> rhs_col_major,
        std::span<double> sol_col_major
    ) {
        if (!handle_ || !factored_ || dim_ <= 0 || nrhs < 0) {
            return make_unexpected(Error{Status::InvalidArgs, "solve_multi: invalid state or nrhs"});
        }
        const std::size_t n = static_cast<std::size_t>(dim_);
        const std::size_t total = static_cast<std::size_t>(nrhs) * n;
        if (rhs_col_major.size() != total || sol_col_major.size() != total) {
            return make_unexpected(Error{Status::InvalidArgs, "solve_multi: buffer length != nrhs * n"});
        }
        for (std::int64_t k = 0; k < nrhs; ++k) {
            const std::size_t offset = static_cast<std::size_t>(k) * n;
            auto res = try_solve(rhs_col_major.subspan(offset, n), sol_col_major.subspan(offset, n));
            if (!res) {
                return res;
            }
        }
        return {};
    }

    /// Retrieve latest analysis/factorization/solve statistics without throwing.
    [[nodiscard]] Expected<Stats> try_stats() const {
        if (!handle_) {
            return make_unexpected(Error{Status::InvalidArgs, "stats: moved-from solver"});
        }
        NativeHslStats raw{};
        const std::int32_t rc = native_hsl_get_stats(handle_.get(), &raw);
        if (rc != NATIVE_HSL_OK) {
            return make_unexpected(Error{status_from_c(rc), "native_hsl_get_stats"});
        }
        return Stats::from_c(raw);
    }

    /// Retrieve latest matrix inertia without throwing.
    [[nodiscard]] Expected<Inertia> try_inertia() const {
        auto s = try_stats();
        if (!s) {
            return make_unexpected(std::move(s.error()));
        }
        return s->inertia();
    }

    // -------------------------------------------------------------------------
    // Throwing convenience API
    // -------------------------------------------------------------------------

    void analyze_csc(
        std::int64_t n,
        std::span<const std::int64_t> col_ptr,
        std::span<const std::int64_t> row_idx
    ) {
        unwrap(try_analyze_csc(n, col_ptr, row_idx));
    }

    void analyze_csc(
        std::span<const std::int64_t> col_ptr,
        std::span<const std::int64_t> row_idx
    ) {
        unwrap(try_analyze_csc(col_ptr, row_idx));
    }

    void factor_csc(
        std::int64_t n,
        std::span<const std::int64_t> col_ptr,
        std::span<const std::int64_t> row_idx,
        std::span<const double> values
    ) {
        unwrap(try_factor_csc(n, col_ptr, row_idx, values));
    }

    void factor_csc(
        std::span<const std::int64_t> col_ptr,
        std::span<const std::int64_t> row_idx,
        std::span<const double> values
    ) {
        unwrap(try_factor_csc(col_ptr, row_idx, values));
    }

    void analyze_triplets(
        std::int64_t n,
        std::span<const std::int64_t> rows,
        std::span<const std::int64_t> cols
    ) {
        unwrap(try_analyze_triplets(n, rows, cols));
    }

    void factor_triplets(
        std::int64_t n,
        std::span<const std::int64_t> rows,
        std::span<const std::int64_t> cols,
        std::span<const double> values
    ) {
        unwrap(try_factor_triplets(n, rows, cols, values));
    }

    void solve(std::span<const double> rhs, std::span<double> sol) {
        unwrap(try_solve(rhs, sol));
    }

    [[nodiscard]] std::vector<double> solve(std::span<const double> rhs) {
        auto res = try_solve(rhs);
        if (!res) {
            throw Exception(res.error());
        }
        return std::move(*res);
    }

    void solve_in_place(std::span<double> rhs_and_sol) {
        unwrap(try_solve_in_place(rhs_and_sol));
    }

    void solve_multi(
        std::int64_t nrhs,
        std::span<const double> rhs_col_major,
        std::span<double> sol_col_major
    ) {
        unwrap(try_solve_multi(nrhs, rhs_col_major, sol_col_major));
    }

    [[nodiscard]] Stats stats() const {
        auto res = try_stats();
        if (!res) {
            throw Exception(res.error());
        }
        return *res;
    }

    [[nodiscard]] Inertia inertia() const {
        auto res = try_inertia();
        if (!res) {
            throw Exception(res.error());
        }
        return *res;
    }

private:
    struct HandleDeleter {
        void operator()(NativeHslHandle* h) const noexcept {
            if (h != nullptr) {
                (void)native_hsl_destroy(h);
            }
        }
    };

    using HandlePtr = std::unique_ptr<NativeHslHandle, HandleDeleter>;

    explicit Solver(HandlePtr handle) noexcept : handle_(std::move(handle)) {}

    static void unwrap(Expected<void>&& res) {
        if (!res) {
            throw Exception(res.error());
        }
    }

    struct OptionalError {
        bool has{false};
        Error err{};
        explicit operator bool() const noexcept { return has; }
        Error& operator*() noexcept { return err; }
    };

    [[nodiscard]] OptionalError validate_csc_pattern(
        std::int64_t n,
        std::span<const std::int64_t> col_ptr,
        std::span<const std::int64_t> row_idx,
        const char* fn
    ) const {
        if (!handle_) {
            return {true, Error{Status::InvalidArgs, std::string(fn) + ": moved-from solver"}};
        }
        if (n <= 0) {
            return {true, Error{Status::InvalidArgs, std::string(fn) + ": n must be > 0"}};
        }
        if (static_cast<std::uint64_t>(n) >= std::numeric_limits<std::size_t>::max()) {
            return {true, Error{Status::InvalidArgs, std::string(fn) + ": n overflows size_t"}};
        }
        if (col_ptr.size() != static_cast<std::size_t>(n) + 1) {
            return {true, Error{Status::InvalidArgs, std::string(fn) + ": col_ptr.size() != n + 1"}};
        }
        const std::int64_t nnz = col_ptr.back();
        if (nnz < 0 || row_idx.size() != static_cast<std::size_t>(nnz)) {
            return {true, Error{Status::InvalidArgs, std::string(fn) + ": row_idx.size() != col_ptr[n]"}};
        }
        return {false, {}};
    }

    HandlePtr handle_{nullptr};
    std::int64_t dim_{0};
    bool analyzed_{false};
    bool factored_{false};
};

} // namespace native_hsl

namespace std {
template <>
struct is_error_code_enum<native_hsl::Status> : true_type {};
} // namespace std

#endif // NATIVE_HSL_HPP
