cmake_minimum_required(VERSION 3.18)
project(aisleflux VERSION 0.1.0 LANGUAGES C)
add_library(_native SHARED native/aisleflux.c)
set_target_properties(_native PROPERTIES
    C_STANDARD 17 C_STANDARD_REQUIRED YES C_EXTENSIONS NO
    C_VISIBILITY_PRESET hidden PREFIX "")
if(MSVC)
    target_compile_options(_native PRIVATE /W4)
else()
    target_compile_options(_native PRIVATE -Wall -Wextra -Wpedantic)
endif()
install(TARGETS _native LIBRARY DESTINATION aisleflux RUNTIME DESTINATION aisleflux)
