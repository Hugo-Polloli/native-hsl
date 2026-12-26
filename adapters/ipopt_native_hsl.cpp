// Drop-in IPOPT SymLinearSolverInterface adapter backed by `native-hsl`.
//
// Build against IPOPT headers and link with `native_hsl` (cdylib/staticlib):
//   g++ -O3 -std=c++17 -fPIC -Iinclude -I<ipopt_include> -c adapters/ipopt_native_hsl.cpp

#include "IpSymLinearSolverInterface.hpp"
#include "IpOptionsList.hpp"
#include "IpRegOptions.hpp"
#include "IpJournalist.hpp"

#include "native_hsl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace Ipopt
{

class NativeHslSolverInterface : public SymLinearSolverInterface
{
public:
    NativeHslSolverInterface()
        : handle_(nullptr),
          dim_(0),
          nnz_triplets_(0),
          have_symbolic_(false),
          have_factor_(false),
          pivtolmax_(0.5)
    {
        native_hsl_default_options(&opts_);
        std::memset(&last_stats_, 0, sizeof(last_stats_));
    }

    ~NativeHslSolverInterface() override
    {
        DestroyHandle();
    }

    NativeHslSolverInterface(const NativeHslSolverInterface&) = delete;
    NativeHslSolverInterface& operator=(const NativeHslSolverInterface&) = delete;

    static void RegisterOptions(SmartPtr<RegisteredOptions> roptions)
    {
        roptions->AddStringOption4(
            "native_hsl_ordering",
            "Fill-reducing ordering strategy for native-hsl.",
            "auto",
            "auto", "Automatic AMD / Nested Dissection selection",
            "amd", "Approximate Minimum Degree",
            "nd", "Multilevel Nested Dissection",
            "natural", "Natural ordering (no permutation)"
        );
        roptions->AddStringOption3(
            "native_hsl_pivot_strategy",
            "Dense frontal pivoting strategy for native-hsl.",
            "aptp",
            "aptp", "A Posteriori Threshold Pivoting",
            "bk", "Bunch-Kaufman threshold pivoting",
            "rook", "Rook threshold pivoting"
        );
        roptions->AddBoundedNumberOption(
            "native_hsl_pivtol",
            "Pivot tolerance u in (0, 0.5] for native-hsl.",
            0.0, true,
            0.5, false,
            0.01
        );
        roptions->AddBoundedNumberOption(
            "native_hsl_pivtolmax",
            "Maximum pivot tolerance u when IncreaseQuality is requested.",
            0.0, true,
            0.5, false,
            0.5
        );
        roptions->AddLowerBoundedNumberOption(
            "native_hsl_small_pivot_tol",
            "Zero-pivot detection tolerance for native-hsl.",
            0.0, false,
            1e-15
        );
        roptions->AddLowerBoundedNumberOption(
            "native_hsl_static_reg",
            "Static diagonal regularization magnitude (0.0 preserves exact inertia).",
            0.0, false,
            0.0
        );
        roptions->AddStringOption2(
            "native_hsl_scaling",
            "Enable Ruiz symmetric equilibration scaling.",
            "yes",
            "yes", "Enable Ruiz equilibration",
            "no", "Disable scaling"
        );
        roptions->AddLowerBoundedIntegerOption(
            "native_hsl_nemin",
            "Supernode amalgamation threshold.",
            1,
            32
        );
        roptions->AddLowerBoundedIntegerOption(
            "native_hsl_threads",
            "Number of worker threads (0 = automatic).",
            0,
            0
        );
        roptions->AddLowerBoundedIntegerOption(
            "native_hsl_max_ir_steps",
            "Maximum iterative refinement steps.",
            0,
            2
        );
        roptions->AddLowerBoundedNumberOption(
            "native_hsl_ir_tol",
            "Target scaled backward error for iterative refinement.",
            0.0, false,
            1e-12
        );
    }

    bool InitializeImpl(
        const OptionsList& options,
        const std::string& prefix
    ) override
    {
        DestroyHandle();
        have_symbolic_ = false;
        have_factor_ = false;
        dim_ = 0;
        nnz_triplets_ = 0;
        std::memset(&last_stats_, 0, sizeof(last_stats_));

        if (native_hsl_default_options(&opts_) != NATIVE_HSL_OK)
        {
            return false;
        }

        std::string ordering_str = "auto";
        options.GetStringValue("native_hsl_ordering", ordering_str, prefix);
        if (ordering_str == "amd")
        {
            opts_.ordering = NATIVE_HSL_ORDERING_AMD;
        }
        else if (ordering_str == "nd")
        {
            opts_.ordering = NATIVE_HSL_ORDERING_ND;
        }
        else if (ordering_str == "natural")
        {
            opts_.ordering = NATIVE_HSL_ORDERING_NATURAL;
        }
        else
        {
            opts_.ordering = NATIVE_HSL_ORDERING_AUTO;
        }

        std::string pivot_str = "aptp";
        options.GetStringValue("native_hsl_pivot_strategy", pivot_str, prefix);
        if (pivot_str == "bk")
        {
            opts_.pivot_strategy = NATIVE_HSL_PIVOT_BK;
        }
        else if (pivot_str == "rook")
        {
            opts_.pivot_strategy = NATIVE_HSL_PIVOT_ROOK;
        }
        else
        {
            opts_.pivot_strategy = NATIVE_HSL_PIVOT_APTP;
        }

        Number val = 0.0;
        if (options.GetNumericValue("native_hsl_pivtol", val, prefix))
        {
            opts_.pivot_threshold = static_cast<double>(val);
        }
        if (options.GetNumericValue("native_hsl_pivtolmax", val, prefix))
        {
            pivtolmax_ = static_cast<double>(val);
        }
        if (options.GetNumericValue("native_hsl_small_pivot_tol", val, prefix))
        {
            opts_.small_pivot_tol = static_cast<double>(val);
        }
        if (options.GetNumericValue("native_hsl_static_reg", val, prefix))
        {
            opts_.static_reg = static_cast<double>(val);
        }
        if (options.GetNumericValue("native_hsl_ir_tol", val, prefix))
        {
            opts_.ir_tol = static_cast<double>(val);
        }

        std::string scaling_str = "yes";
        if (options.GetStringValue("native_hsl_scaling", scaling_str, prefix))
        {
            opts_.scaling = (scaling_str == "no") ? 0 : 1;
        }

        Index ival = 0;
        if (options.GetIntegerValue("native_hsl_nemin", ival, prefix))
        {
            opts_.nemin = static_cast<int32_t>(ival);
        }
        if (options.GetIntegerValue("native_hsl_threads", ival, prefix))
        {
            opts_.num_threads = static_cast<int32_t>(ival);
        }
        if (options.GetIntegerValue("native_hsl_max_ir_steps", ival, prefix))
        {
            opts_.max_ir_steps = static_cast<int32_t>(ival);
        }

        if (native_hsl_create(&opts_, &handle_) != NATIVE_HSL_OK || handle_ == nullptr)
        {
            Jnlst().Printf(
                J_ERROR, J_LINEAR_ALGEBRA,
                "NativeHslSolverInterface: native_hsl_create failed.\n"
            );
            return false;
        }

        return true;
    }

    ESymSolverStatus InitializeStructure(
        Index dim,
        Index nonzeros,
        const Index* airn,
        const Index* ajcn
    ) override
    {
        if (handle_ == nullptr || dim <= 0 || nonzeros < 0)
        {
            return SYMSOLVER_FATAL_ERROR;
        }
        if (nonzeros > 0 && (airn == nullptr || ajcn == nullptr))
        {
            return SYMSOLVER_FATAL_ERROR;
        }

        dim_ = dim;
        nnz_triplets_ = nonzeros;
        have_symbolic_ = false;
        have_factor_ = false;

        // Convert 1-based Fortran triplets (airn, ajcn) into 0-based canonical lower-triangle CSC
        // and store `val_map_` so each MultiSolve scatters numeric values in O(nnz) with no allocs.
        struct TripletEntry
        {
            int64_t col;
            int64_t row;
            Index orig_idx;
        };

        std::vector<TripletEntry> entries;
        entries.reserve(static_cast<size_t>(nonzeros));
        for (Index k = 0; k < nonzeros; ++k)
        {
            int64_t r = static_cast<int64_t>(airn[k]) - 1; // 1-based Fortran -> 0-based C
            int64_t c = static_cast<int64_t>(ajcn[k]) - 1;
            if (r < 0 || r >= static_cast<int64_t>(dim) || c < 0 || c >= static_cast<int64_t>(dim))
            {
                Jnlst().Printf(
                    J_ERROR, J_LINEAR_ALGEBRA,
                    "NativeHslSolverInterface: triplet index out of range at k=%d (%lld, %lld).\n",
                    static_cast<int>(k), static_cast<long long>(r), static_cast<long long>(c)
                );
                return SYMSOLVER_FATAL_ERROR;
            }
            if (r < c)
            {
                std::swap(r, c); // Mirror upper triangle entry into lower triangle (row >= col)
            }
            entries.push_back(TripletEntry{c, r, k});
        }

        std::sort(entries.begin(), entries.end(), [](const TripletEntry& a, const TripletEntry& b) {
            if (a.col != b.col) return a.col < b.col;
            if (a.row != b.row) return a.row < b.row;
            return a.orig_idx < b.orig_idx;
        });

        col_ptr_.assign(static_cast<size_t>(dim) + 1, 0);
        row_idx_.clear();
        row_idx_.reserve(entries.size());
        val_map_.assign(static_cast<size_t>(nonzeros), 0);

        size_t i = 0;
        while (i < entries.size())
        {
            const int64_t c = entries[i].col;
            const int64_t r = entries[i].row;
            const size_t csc_slot = row_idx_.size();
            row_idx_.push_back(r);
            col_ptr_[static_cast<size_t>(c) + 1] += 1;

            while (i < entries.size() && entries[i].col == c && entries[i].row == r)
            {
                val_map_[static_cast<size_t>(entries[i].orig_idx)] = csc_slot;
                ++i;
            }
        }

        for (size_t j = 0; j < static_cast<size_t>(dim); ++j)
        {
            col_ptr_[j + 1] += col_ptr_[j];
        }

        triplet_vals_.assign(static_cast<size_t>(nonzeros), 0.0);
        csc_vals_.assign(row_idx_.size(), 0.0);
        sol_buf_.assign(static_cast<size_t>(dim), 0.0);

        const int32_t rc = native_hsl_analyze_csc(
            handle_,
            static_cast<int64_t>(dim_),
            col_ptr_.data(),
            row_idx_.data()
        );
        if (rc != NATIVE_HSL_OK)
        {
            Jnlst().Printf(
                J_ERROR, J_LINEAR_ALGEBRA,
                "NativeHslSolverInterface: native_hsl_analyze_csc failed with code %d.\n",
                static_cast<int>(rc)
            );
            return SYMSOLVER_FATAL_ERROR;
        }

        have_symbolic_ = true;
        return SYMSOLVER_SUCCESS;
    }

    double* GetValuesArrayPtr() override
    {
        return triplet_vals_.data();
    }

    ESymSolverStatus MultiSolve(
        bool new_matrix,
        const Index* /*ia*/,
        const Index* /*ja*/,
        Index nrhs,
        double* rhs_vals,
        bool check_NegEVals,
        Index numberOfNegEVals
    ) override
    {
        if (handle_ == nullptr || !have_symbolic_ || nrhs < 0)
        {
            return SYMSOLVER_FATAL_ERROR;
        }
        if (nrhs > 0 && rhs_vals == nullptr)
        {
            return SYMSOLVER_FATAL_ERROR;
        }

        if (new_matrix || !have_factor_)
        {
            std::fill(csc_vals_.begin(), csc_vals_.end(), 0.0);
            for (Index k = 0; k < nnz_triplets_; ++k)
            {
                const double v = triplet_vals_[static_cast<size_t>(k)];
                if (!std::isfinite(v))
                {
                    return SYMSOLVER_FATAL_ERROR;
                }
                csc_vals_[val_map_[static_cast<size_t>(k)]] += v;
            }

            const int32_t rc = native_hsl_factor_csc(
                handle_,
                static_cast<int64_t>(dim_),
                col_ptr_.data(),
                row_idx_.data(),
                csc_vals_.data()
            );

            native_hsl_get_stats(handle_, &last_stats_);

            if (rc == NATIVE_HSL_ERR_SINGULAR || last_stats_.inertia_zero > 0)
            {
                have_factor_ = false;
                return SYMSOLVER_SINGULAR;
            }
            if (rc != NATIVE_HSL_OK)
            {
                have_factor_ = false;
                Jnlst().Printf(
                    J_ERROR, J_LINEAR_ALGEBRA,
                    "NativeHslSolverInterface: native_hsl_factor_csc failed with code %d.\n",
                    static_cast<int>(rc)
                );
                return SYMSOLVER_FATAL_ERROR;
            }

            have_factor_ = true;
        }

        if (check_NegEVals)
        {
            if (last_stats_.inertia_zero > 0)
            {
                return SYMSOLVER_SINGULAR;
            }
            if (last_stats_.inertia_neg != static_cast<int64_t>(numberOfNegEVals))
            {
                return SYMSOLVER_WRONG_INERTIA;
            }
        }

        for (Index r = 0; r < nrhs; ++r)
        {
            double* col_rhs = rhs_vals + static_cast<size_t>(r) * static_cast<size_t>(dim_);
            const int32_t rc = native_hsl_solve(
                handle_,
                static_cast<int64_t>(dim_),
                col_rhs,
                sol_buf_.data()
            );
            if (rc != NATIVE_HSL_OK)
            {
                Jnlst().Printf(
                    J_ERROR, J_LINEAR_ALGEBRA,
                    "NativeHslSolverInterface: native_hsl_solve failed on rhs %d with code %d.\n",
                    static_cast<int>(r), static_cast<int>(rc)
                );
                return SYMSOLVER_FATAL_ERROR;
            }
            std::memcpy(col_rhs, sol_buf_.data(), static_cast<size_t>(dim_) * sizeof(double));
        }

        return SYMSOLVER_SUCCESS;
    }

    Index NumberOfNegEVals() const override
    {
        return static_cast<Index>(last_stats_.inertia_neg);
    }

    bool IncreaseQuality() override
    {
        if (opts_.pivot_threshold >= pivtolmax_)
        {
            return false;
        }

        opts_.pivot_threshold = std::min(pivtolmax_, opts_.pivot_threshold * 10.0);
        Jnlst().Printf(
            J_DETAILED, J_LINEAR_ALGEBRA,
            "NativeHslSolverInterface: increasing pivot_threshold to %g.\n",
            opts_.pivot_threshold
        );

        NativeHslHandle* new_handle = nullptr;
        if (native_hsl_create(&opts_, &new_handle) != NATIVE_HSL_OK || new_handle == nullptr)
        {
            return false;
        }

        if (have_symbolic_)
        {
            const int32_t rc = native_hsl_analyze_csc(
                new_handle,
                static_cast<int64_t>(dim_),
                col_ptr_.data(),
                row_idx_.data()
            );
            if (rc != NATIVE_HSL_OK)
            {
                native_hsl_destroy(new_handle);
                return false;
            }
        }

        DestroyHandle();
        handle_ = new_handle;
        have_factor_ = false;
        return true;
    }

    bool ProvidesInertia() const override
    {
        return true;
    }

    EMatrixFormat MatrixFormat() const override
    {
        return Triplet_Format;
    }

    bool ProvidesDegeneracyDetection() const override
    {
        return false;
    }

private:
    void DestroyHandle()
    {
        if (handle_ != nullptr)
        {
            native_hsl_destroy(handle_);
            handle_ = nullptr;
        }
    }

    NativeHslHandle* handle_;
    NativeHslOptions opts_;
    NativeHslStats last_stats_;

    Index dim_;
    Index nnz_triplets_;
    bool have_symbolic_;
    bool have_factor_;
    double pivtolmax_;

    // Cached 0-based lower-triangle CSC structure & triplet scatter map
    std::vector<int64_t> col_ptr_;
    std::vector<int64_t> row_idx_;
    std::vector<size_t> val_map_;
    std::vector<double> triplet_vals_;
    std::vector<double> csc_vals_;
    std::vector<double> sol_buf_;
};

} // namespace Ipopt
