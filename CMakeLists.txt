# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Linus Mixson & Antigravity (Google DeepMind)

cmake_minimum_required(VERSION 3.24)
project(super_fast_ca LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(COMMON_FLAGS
    -O3
    -mcpu=native
    -march=armv8.7-a+sme2+sha3
    -fno-math-errno
    -Wall
    -Wextra
    -Wno-unused-parameter
)

add_library(ca_core STATIC
    src/rule.cpp
    src/synth.cpp
    src/grid.cpp
    src/starts.cpp
    src/cpu_engine.cpp
    src/metal_engine.mm
    src/hybrid_engine.mm
    src/hashlife.cpp
    src/multistate.mm
    src/engine.cpp
)

target_include_directories(ca_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(ca_core PRIVATE ${COMMON_FLAGS})
target_link_libraries(ca_core PUBLIC
    "-framework Foundation"
    "-framework Metal"
    pthread
    dl
)

add_executable(sfca src/main.cpp)
target_compile_options(sfca PRIVATE ${COMMON_FLAGS})
target_link_libraries(sfca PRIVATE ca_core)

add_executable(sfca_tests tests/test_suite.cpp)
target_compile_options(sfca_tests PRIVATE ${COMMON_FLAGS})
target_link_libraries(sfca_tests PRIVATE ca_core)

add_executable(SFCA MACOSX_BUNDLE
    src/gui_main.mm
    assets/AppIcon.icns
    LICENSE
)
target_compile_options(SFCA PRIVATE ${COMMON_FLAGS})
target_link_libraries(SFCA PRIVATE
    ca_core
    "-framework Cocoa"
    "-framework MetalKit"
    "-framework QuartzCore"
)
set_source_files_properties(assets/AppIcon.icns LICENSE PROPERTIES
    MACOSX_PACKAGE_LOCATION "Resources"
)
set_target_properties(SFCA PROPERTIES
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/assets/Info.plist.in"
    MACOSX_BUNDLE_BUNDLE_NAME "SFCA"
    MACOSX_BUNDLE_GUI_IDENTIFIER "com.sfca.wolfram2d"
    MACOSX_BUNDLE_ICON_FILE "AppIcon.icns"
)
set(SFCA_SIGN_IDENTITY "-" CACHE STRING "Code signing identity for SFCA.app ('-' for ad-hoc or Developer ID Application)")
if(SFCA_SIGN_IDENTITY STREQUAL "-")
    add_custom_command(TARGET SFCA POST_BUILD
        COMMAND codesign --force --deep --sign "-" "$<TARGET_BUNDLE_DIR:SFCA>"
        COMMENT "Ad-hoc signing SFCA.app bundle"
    )
else()
    add_custom_command(TARGET SFCA POST_BUILD
        COMMAND codesign --force --deep --options runtime --timestamp --sign "${SFCA_SIGN_IDENTITY}" "$<TARGET_BUNDLE_DIR:SFCA>"
        COMMENT "Developer ID signing SFCA.app bundle with Hardened Runtime"
    )
endif()
