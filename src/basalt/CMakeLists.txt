# Code ported from Basalt (MIT, https://github.com/jesdga95/basalt): every file carries a provenance header naming its
# upstream path, the commit and the changes made; PORTED.md lists them. Basalt is C++20 and its code stays C++20 here
# (only this target; libllama stays C++17, so the headers libllama includes keep to C++17).

add_library(llama-basalt-port STATIC
    src/core/model_file.cpp
    src/platform/file.cpp
    src/platform/memory.cpp
)

target_include_directories(llama-basalt-port PUBLIC include)
target_compile_features(llama-basalt-port PRIVATE cxx_std_20)
set_target_properties(llama-basalt-port PROPERTIES POSITION_INDEPENDENT_CODE ON)
