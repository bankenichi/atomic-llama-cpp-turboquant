# Code ported from Basalt (MIT, https://github.com/jesdga95/basalt): every file carries a provenance header naming its
# upstream path, the commit and the changes made; PORTED.md lists them. Basalt is C++20 and its code stays C++20 here
# (only these targets; libllama stays C++17, so the headers libllama includes keep to C++17).

find_package(Threads REQUIRED)

add_library(llama-basalt-port STATIC
    src/core/model_file.cpp
    src/platform/file.cpp
    src/platform/memory.cpp
    src/platform/cpu.cpp
    src/platform/process.cpp
    src/platform/system.cpp
    src/models/qwen4exp/load/helpers.cpp
    src/models/qwen4exp/serve/loan_moves.cpp
)

target_include_directories(llama-basalt-port PUBLIC include)
target_compile_features(llama-basalt-port PRIVATE cxx_std_20)
target_link_libraries(llama-basalt-port PUBLIC Threads::Threads)
if (WIN32)
    target_link_libraries(llama-basalt-port PUBLIC advapi32) # lock_resident: the process token's privileges
endif()
set_target_properties(llama-basalt-port PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The CPU expert pool and its kernels (Basalt's kernels_cpu and ggml_quants targets), x86-64 only: on other CPUs the
# fork keeps its own path for the host experts. The flags follow Basalt's CMakeLists.txt: only the kernel files get
# vector extensions, and the pool picks them at run time (cpu_avx512_ok and the like).
set(LLAMA_BASALT_CPU_POOL OFF)
if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$" OR CMAKE_GENERATOR_PLATFORM MATCHES "^(x64|X64)$")
    set(LLAMA_BASALT_CPU_POOL ON)
    if (NOT MSVC)
        # an older compiler without these switches (GCC before 13 has no -mavxvnniint8) keeps the fork's own path
        include(CheckCXXCompilerFlag)
        foreach(_flag -mavxvnniint8 -mavxvnni -mavx512vbmi -mavx512vnni)
            string(MAKE_C_IDENTIFIER "LLAMA_BASALT_HAS${_flag}" _var)
            check_cxx_compiler_flag(${_flag} ${_var})
            if (NOT ${_var})
                message(STATUS "basalt port: ${_flag} not supported by the compiler, the CPU expert pool is not built")
                set(LLAMA_BASALT_CPU_POOL OFF)
            endif()
        endforeach()
    endif()
endif()
set(LLAMA_BASALT_CPU_POOL ${LLAMA_BASALT_CPU_POOL} PARENT_SCOPE)

if (LLAMA_BASALT_CPU_POOL)
    if (MSVC)
        # MSVC has no per-feature switches: /arch:AVX512 leaves __F16C__, __AVX512VNNI__ and __AVX512VBMI__ undefined
        # while accepting their intrinsics, so they are defined as the GNU flags would (Basalt's CMakeLists.txt)
        set(_isa_avx512_flags      "/arch:AVX512;-D__F16C__=1;-D__AVX512VNNI__=1;-D__AVX512VBMI__=1")
        set(_isa_avx2_flags        "/arch:AVX2;-D__F16C__=1")
        set(_isa_avxvnni_flags     "/arch:AVX2;-D__F16C__=1")
        set(_isa_avxvnniint8_flags "/arch:AVX2;-D__F16C__=1")
        set(_isa_avx1_flags        "/arch:AVX")
    else()
        set(_isa_avx512_flags      "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
        set(_isa_avx2_flags        "-mavx2;-mfma;-mf16c")
        set(_isa_avxvnni_flags     "-mavx2;-mfma;-mf16c;-mavxvnni;-mbmi2")
        set(_isa_avxvnniint8_flags "-mavx2;-mfma;-mf16c;-mavxvnniint8;-mno-avx512f")
        set(_isa_avx1_flags        "-mavx")
    endif()

    # ggml as Basalt extracted it (the reference quantizers, the format table, the CPU row dot products); its functions
    # carry a basalt_ prefix (include/basalt/ggml/ggml.h), so they link beside the fork's own ggml
    add_library(llama-basalt-ggml-quants STATIC src/kernels/cpu/ggml/ggml_quants.c)
    target_include_directories(llama-basalt-ggml-quants PUBLIC include PRIVATE src/kernels/cpu/ggml)
    set_target_properties(llama-basalt-ggml-quants PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
    foreach(_isa avx2 avx512)
        add_library(llama-basalt-ggml-dots-${_isa} OBJECT src/kernels/cpu/ggml/ggml_cpu_dots.c)
        target_include_directories(llama-basalt-ggml-dots-${_isa} PRIVATE include src/kernels/cpu/ggml)
        target_compile_options(llama-basalt-ggml-dots-${_isa} PRIVATE ${_isa_${_isa}_flags})
        target_compile_definitions(llama-basalt-ggml-dots-${_isa} PRIVATE
            ggml_get_type_traits_cpu=ggml_get_type_traits_cpu_${_isa}
            ggml_vec_dot_mxfp8_q8_0_scalar=ggml_vec_dot_mxfp8_q8_0_scalar_${_isa}
            ggml_mxfp8_q8_0_prep=ggml_mxfp8_q8_0_prep_${_isa}
            ggml_mxfp8_q8_0_rows=ggml_mxfp8_q8_0_rows_${_isa})
        set_target_properties(llama-basalt-ggml-dots-${_isa} PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
    endforeach()

    set(_k src/kernels/cpu)
    add_library(llama-basalt-cpu STATIC
        ${_k}/expert.cpp ${_k}/pool.cpp ${_k}/cpu_quota.cpp ${_k}/expert_layout.cpp ${_k}/q2_avx2.cpp ${_k}/q2_avx2_vnni.cpp
        ${_k}/native_expert.cpp ${_k}/iq_avx512.cpp ${_k}/nvfp4_avx512.cpp
        ${_k}/nvfp4_avx2.cpp ${_k}/nvfp4_avx2_vnni.cpp ${_k}/nvfp4_avx2_dpbusd.cpp
        ${_k}/mxfp4_avx512.cpp ${_k}/mxfp4_avx2.cpp ${_k}/mxfp4_avx2_vnni.cpp
        ${_k}/iq_avx2.cpp ${_k}/iq_avx2_vnni.cpp ${_k}/iq1_avx2.cpp ${_k}/iq1_avx2_vnni.cpp
        ${_k}/kq_avx2.cpp ${_k}/kq_avx1.cpp ${_k}/ggml/ggml_cpu_dispatch.cpp
        ${_k}/exl3_cpu.cpp ${_k}/exl3_avx2.cpp ${_k}/exl3_avx512.cpp
        ${_k}/stq_pair_cpu.cpp ${_k}/stq_pair_avx2.cpp ${_k}/stq_pair_avx2_vnni.cpp ${_k}/stq_pair_avx512.cpp
        $<TARGET_OBJECTS:llama-basalt-ggml-dots-avx2> $<TARGET_OBJECTS:llama-basalt-ggml-dots-avx512>)
    target_include_directories(llama-basalt-cpu PUBLIC include)
    target_compile_features(llama-basalt-cpu PRIVATE cxx_std_20)
    target_link_libraries(llama-basalt-cpu PUBLIC llama-basalt-port llama-basalt-ggml-quants Threads::Threads)
    set_target_properties(llama-basalt-cpu PROPERTIES POSITION_INDEPENDENT_CODE ON)

    set_source_files_properties(${_k}/expert.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
    set_source_files_properties(${_k}/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
    set_source_files_properties(${_k}/q2_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
    if (MSVC)
        set_source_files_properties(${_k}/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
    else()
        set_source_files_properties(${_k}/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags};-mbmi2")
    endif()
    set_source_files_properties(${_k}/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
    set_source_files_properties(${_k}/mxfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
    set_source_files_properties(${_k}/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
    set_source_files_properties(${_k}/iq1_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
    set_source_files_properties(${_k}/iq_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
    set_source_files_properties(${_k}/iq1_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
    set_source_files_properties(${_k}/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
    set_source_files_properties(${_k}/nvfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnniint8_flags}")
    set_source_files_properties(${_k}/nvfp4_avx2_dpbusd.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
    set_source_files_properties(${_k}/mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
    set_source_files_properties(${_k}/mxfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
    set_source_files_properties(${_k}/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
    set_source_files_properties(${_k}/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx1_flags}")
    set_source_files_properties(${_k}/exl3_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
    set_source_files_properties(${_k}/exl3_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
    set_source_files_properties(${_k}/stq_pair_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
    set_source_files_properties(${_k}/stq_pair_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
    set_source_files_properties(${_k}/stq_pair_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
endif()
