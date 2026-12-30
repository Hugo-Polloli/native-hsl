cmake_minimum_required(VERSION 3.20)

# CMake's project version must be numeric. Keep the prerelease suffix for pkg-config.
set(NATIVE_HSL_VERSION "2.0.0-alpha.1")
string(REGEX MATCH "^[0-9]+[.][0-9]+[.][0-9]+" NATIVE_HSL_VERSION_CORE "${NATIVE_HSL_VERSION}")
project(NativeHSL
    VERSION ${NATIVE_HSL_VERSION_CORE}
    DESCRIPTION "C++20 RAII wrapper and Eigen3 SparseSolverBase adapter for native-hsl"
    LANGUAGES CXX
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(NATIVE_HSL_BUILD_TESTS "Build the C++20 / Eigen3 smoke test suite" ON)
option(NATIVE_HSL_ENABLE_EIGEN "Enable Eigen3 adapter target (NativeHSL::eigen) if Eigen3 is available" ON)
option(NATIVE_HSL_INSTALL "Generate install rules, NativeHSLConfig.cmake, and native_hsl.pc" ON)

# ------------------------------------------------------------------------------
# Locate the native-hsl C header and prebuilt Rust cdylib
# ------------------------------------------------------------------------------
set(NATIVE_HSL_ROOT "" CACHE PATH "Root directory of the native-hsl repository")
if(NOT NATIVE_HSL_ROOT)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/include/native_hsl.h")
        set(NATIVE_HSL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../include/native_hsl.h")
        get_filename_component(NATIVE_HSL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../../include/native_hsl.h")
        get_filename_component(NATIVE_HSL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
    else()
        set(NATIVE_HSL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
endif()

set(NATIVE_HSL_INCLUDE_DIR "${NATIVE_HSL_ROOT}/include" CACHE PATH "Directory containing native_hsl.h")
if(NOT EXISTS "${NATIVE_HSL_INCLUDE_DIR}/native_hsl.h")
    message(FATAL_ERROR
        "Could not find native_hsl.h in NATIVE_HSL_INCLUDE_DIR='${NATIVE_HSL_INCLUDE_DIR}'. "
        "Set -DNATIVE_HSL_ROOT=<repo> or -DNATIVE_HSL_INCLUDE_DIR=<dir>."
    )
endif()

set(NATIVE_HSL_LIB_DIR "" CACHE PATH "Directory containing the built native_hsl shared library")
if(NOT NATIVE_HSL_LIB_DIR)
    if(EXISTS "${NATIVE_HSL_ROOT}/target/release")
        set(NATIVE_HSL_LIB_DIR "${NATIVE_HSL_ROOT}/target/release")
    elseif(EXISTS "${NATIVE_HSL_ROOT}/target/debug")
        set(NATIVE_HSL_LIB_DIR "${NATIVE_HSL_ROOT}/target/debug")
    else()
        set(NATIVE_HSL_LIB_DIR "${NATIVE_HSL_ROOT}/target/release")
    endif()
endif()

if(WIN32)
    find_file(NATIVE_HSL_RUNTIME_DLL
        NAMES native_hsl.dll
        HINTS "${NATIVE_HSL_LIB_DIR}"
        NO_DEFAULT_PATH
    )
    find_library(NATIVE_HSL_IMPORT_LIB
        NAMES native_hsl.dll.lib native_hsl.lib libnative_hsl.dll.a native_hsl
        HINTS "${NATIVE_HSL_LIB_DIR}"
        NO_DEFAULT_PATH
    )
    if(NOT NATIVE_HSL_RUNTIME_DLL OR NOT NATIVE_HSL_IMPORT_LIB)
        message(FATAL_ERROR
            "Could not locate native_hsl.dll / import library in '${NATIVE_HSL_LIB_DIR}'. "
            "Run 'cargo build --release' first or set -DNATIVE_HSL_LIB_DIR=<dir>."
        )
    endif()
else()
    find_library(NATIVE_HSL_SHARED_LIB
        NAMES native_hsl
        HINTS "${NATIVE_HSL_LIB_DIR}"
        NO_DEFAULT_PATH
    )
    if(NOT NATIVE_HSL_SHARED_LIB)
        message(FATAL_ERROR
            "Could not locate libnative_hsl shared library in '${NATIVE_HSL_LIB_DIR}'. "
            "Run 'cargo build --release' first or set -DNATIVE_HSL_LIB_DIR=<dir>."
        )
    endif()
endif()

# ------------------------------------------------------------------------------
# Imported C ABI target: NativeHSL::native_hsl
# ------------------------------------------------------------------------------
add_library(NativeHSL::native_hsl SHARED IMPORTED GLOBAL)
if(WIN32)
    set_target_properties(NativeHSL::native_hsl PROPERTIES
        IMPORTED_LOCATION "${NATIVE_HSL_RUNTIME_DLL}"
        IMPORTED_IMPLIB "${NATIVE_HSL_IMPORT_LIB}"
        INTERFACE_INCLUDE_DIRECTORIES "${NATIVE_HSL_INCLUDE_DIR}"
    )
else()
    set_target_properties(NativeHSL::native_hsl PROPERTIES
        IMPORTED_LOCATION "${NATIVE_HSL_SHARED_LIB}"
        INTERFACE_INCLUDE_DIRECTORIES "${NATIVE_HSL_INCLUDE_DIR}"
    )
endif()

# ------------------------------------------------------------------------------
# Header-only C++20 wrapper target: NativeHSL::cpp
# ------------------------------------------------------------------------------
add_library(native_hsl_cpp INTERFACE)
add_library(NativeHSL::cpp ALIAS native_hsl_cpp)
set_target_properties(native_hsl_cpp PROPERTIES EXPORT_NAME cpp)

target_compile_features(native_hsl_cpp INTERFACE cxx_std_20)
target_include_directories(native_hsl_cpp INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${NATIVE_HSL_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(native_hsl_cpp INTERFACE
    $<BUILD_INTERFACE:NativeHSL::native_hsl>
)

# ------------------------------------------------------------------------------
# Optional Eigen3 adapter target: NativeHSL::eigen
# ------------------------------------------------------------------------------
set(NATIVE_HSL_HAS_EIGEN3 FALSE)
set(EIGEN3_INCLUDE_DIR "" CACHE PATH "Optional path to Eigen3 root directory (containing Eigen/SparseCore)")

if(NATIVE_HSL_ENABLE_EIGEN)
    find_package(Eigen3 3.3 QUIET NO_MODULE)
    if(TARGET Eigen3::Eigen)
        set(NATIVE_HSL_HAS_EIGEN3 TRUE)
    elseif(EIGEN3_INCLUDE_DIR AND EXISTS "${EIGEN3_INCLUDE_DIR}/Eigen/SparseCore")
        add_library(Eigen3::Eigen INTERFACE IMPORTED)
        set_target_properties(Eigen3::Eigen PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${EIGEN3_INCLUDE_DIR}"
        )
        set(NATIVE_HSL_HAS_EIGEN3 TRUE)
        message(STATUS "NativeHSL: using Eigen3 headers from '${EIGEN3_INCLUDE_DIR}'")
    else()
        message(STATUS "NativeHSL: Eigen3 not found; NativeHSL::eigen target disabled (pass -DEIGEN3_INCLUDE_DIR=... or install Eigen3)")
    endif()
endif()

if(NATIVE_HSL_HAS_EIGEN3)
    add_library(native_hsl_eigen INTERFACE)
    add_library(NativeHSL::eigen ALIAS native_hsl_eigen)
    target_compile_features(native_hsl_eigen INTERFACE cxx_std_20)
    target_include_directories(native_hsl_eigen INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_link_libraries(native_hsl_eigen INTERFACE
        NativeHSL::cpp
        Eigen3::Eigen
    )
endif()

# ------------------------------------------------------------------------------
# Smoke test suite
# ------------------------------------------------------------------------------
if(NATIVE_HSL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_cpp_api.cpp")
    include(CTest)
    add_executable(test_cpp_api "${CMAKE_CURRENT_SOURCE_DIR}/test_cpp_api.cpp")
    target_link_libraries(test_cpp_api PRIVATE NativeHSL::cpp)
    if(NATIVE_HSL_HAS_EIGEN3)
        target_link_libraries(test_cpp_api PRIVATE NativeHSL::eigen)
        target_compile_definitions(test_cpp_api PRIVATE NATIVE_HSL_HAS_EIGEN3=1)
    endif()

    if(MSVC)
        target_compile_options(test_cpp_api PRIVATE /W4 /WX /permissive- /EHsc)
    else()
        target_compile_options(test_cpp_api PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()

    if(WIN32)
        add_custom_command(TARGET test_cpp_api POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${NATIVE_HSL_RUNTIME_DLL}"
                "$<TARGET_FILE_DIR:test_cpp_api>"
            COMMENT "Copying native_hsl.dll next to test_cpp_api.exe"
        )
    endif()

    add_test(NAME native_hsl_cpp_api COMMAND test_cpp_api)
endif()

# ------------------------------------------------------------------------------
# Install rules, CMake package config, and pkg-config
# ------------------------------------------------------------------------------
if(NATIVE_HSL_INSTALL)
    set(NATIVE_HSL_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/NativeHSL")

    install(TARGETS native_hsl_cpp
        EXPORT NativeHSLTargets
    )

    install(FILES
        "${NATIVE_HSL_INCLUDE_DIR}/native_hsl.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/native_hsl.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/eigen_native_hsl.hpp"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )

    if(WIN32)
        install(FILES "${NATIVE_HSL_IMPORT_LIB}"
            DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        )
        install(FILES "${NATIVE_HSL_RUNTIME_DLL}"
            DESTINATION "${CMAKE_INSTALL_BINDIR}"
        )
    else()
        install(FILES "${NATIVE_HSL_SHARED_LIB}"
            DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        )
    endif()

    install(EXPORT NativeHSLTargets
        FILE NativeHSLTargets.cmake
        NAMESPACE NativeHSL::
        DESTINATION "${NATIVE_HSL_INSTALL_CMAKEDIR}"
    )

    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/NativeHSLConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/NativeHSLConfig.cmake"
        INSTALL_DESTINATION "${NATIVE_HSL_INSTALL_CMAKEDIR}"
        PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_BINDIR
    )

    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/NativeHSLConfigVersion.cmake"
        VERSION "${PROJECT_VERSION}"
        COMPATIBILITY SameMajorVersion
    )

    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/NativeHSLConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/NativeHSLConfigVersion.cmake"
        DESTINATION "${NATIVE_HSL_INSTALL_CMAKEDIR}"
    )

    if(WIN32)
        set(NATIVE_HSL_PKG_LIBS_PRIVATE "")
    elseif(APPLE)
        set(NATIVE_HSL_PKG_LIBS_PRIVATE "-lm -lpthread")
    else()
        set(NATIVE_HSL_PKG_LIBS_PRIVATE "-lm -lpthread -ldl")
    endif()

    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/native_hsl.pc.in"
        "${CMAKE_CURRENT_BINARY_DIR}/native_hsl.pc"
        @ONLY
    )

    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/native_hsl.pc"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
    )
endif()
