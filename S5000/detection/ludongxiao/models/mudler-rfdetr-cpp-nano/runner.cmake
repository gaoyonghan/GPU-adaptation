add_executable(rfdetr-coco "${CMAKE_CURRENT_LIST_DIR}/coco_forward.cpp")
target_include_directories(rfdetr-coco PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(rfdetr-coco PRIVATE rfdetr ggml)

if(GGML_MUSA)
    # ggml exposes MUSA through its CUDA-compatible backend entry points.
    target_compile_definitions(rfdetr PRIVATE RFDETR_USE_CUDA)
    target_compile_definitions(rfdetr-coco PRIVATE RFDETR_REQUIRE_GPU)
endif()
