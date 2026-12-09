#include "backend.hpp"
#include "ggml-backend.h"
#include "image_io.hpp"
#include "model_loader.hpp"
#include "postprocess.hpp"
#include "rfdetr_model.hpp"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require_ok(rfdetr_status status, const std::string& operation) {
    if (status != RFDETR_OK) {
        throw std::runtime_error(operation + ": " + rfdetr_status_str(status));
    }
}

void run(const char* weights, int threads, int warmup) {
    rfdetr_status status;
    auto backend = rfdetr::init_backend_ctx(threads, &status);
    auto free_backend = [](rfdetr::BackendCtx* context) { rfdetr::free_backend_ctx(*context); };
    const std::unique_ptr<rfdetr::BackendCtx, decltype(free_backend)> backend_cleanup(&backend, free_backend);
    require_ok(status, "Initialize ggml");
#ifdef RFDETR_REQUIRE_GPU
    if (!backend.gpu) {
        throw std::runtime_error("MUSA backend did not initialize");
    }
#endif
    auto active_backend = backend.gpu ? backend.gpu : backend.cpu;
    const std::unique_ptr<rfdetr::Model, decltype(&rfdetr::model_free)>
        model(rfdetr::model_load(weights, &status), rfdetr::model_free);
    require_ok(status, "Load GGUF");
    require_ok(rfdetr::model_validate_tensors(*model), "Check model tensors");
    require_ok(rfdetr::model_realize_weights(*model, active_backend), "Load weights into ggml");

    const auto& config = model->config;
    std::ofstream info("model.tsv");
    info << "backend\t" << ggml_backend_name(active_backend) << '\n'
         << "device\t" << ggml_backend_dev_description(ggml_backend_get_device(active_backend)) << '\n'
         << "variant\t" << config.variant << '\n'
         << "input_size\t" << config.image_size << '\n'
         << "patch_size\t" << config.patch_size << '\n'
         << "decoder_layers\t" << config.decoder.layers << '\n'
         << "queries\t" << config.num_queries << '\n'
         << "preprocess\t" << (config.preprocess_bilinear_no_antialias ? "bilinear" : "stb") << '\n';
    std::ofstream classes("classes.tsv");
    std::vector<uint32_t> category_ids;
    for (uint32_t id = 0; id < config.num_classes; ++id) {
        const auto& name = config.class_names[id];
        classes << id << '\t' << name << '\n';
        if (!name.empty()) {
            category_ids.push_back(id);
        }
    }

    std::ofstream times("forward_timings.csv");
    times << "image_id,file_name,forward_seconds\n" << std::setprecision(17);
    std::ofstream predictions("native_predictions.csv");
    predictions << "image_id,category_id,score,x1,y1,x2,y2\n"
                << std::setprecision(std::numeric_limits<float>::max_digits10);

    using Clock = std::chrono::steady_clock;
    size_t processed = 0;
    int image_id;
    std::string filename;
    while (std::cin >> image_id >> std::quoted(filename)) {
        const std::unique_ptr<rfdetr_image, decltype(&rfdetr_image_free)>
            image(rfdetr_image_load_file(filename.c_str(), &status), rfdetr_image_free);
        require_ok(status, "Read " + filename);
        int size = static_cast<int>(config.image_size);
        float* pixels;
        int width, height;
        require_ok(rfdetr_preprocess(image.get(), size, size, config.preprocess_mean,
                                     config.preprocess_std, config.preprocess_bilinear_no_antialias,
                                     &pixels, &width, &height), "Preprocess " + filename);
        const std::unique_ptr<float, decltype(&std::free)> input(pixels, std::free);

        if (processed == 0) {
            for (int iteration = 0; iteration < warmup; ++iteration) {
                if (rfdetr::rfdetr_model_forward(*model, input.get(), size, backend).class_logits.empty()) {
                    throw std::runtime_error("Warmup forward failed");
                }
            }
        }
        // The native forward synchronizes both graphs before reading their outputs.
        const auto start = Clock::now();
        auto output = rfdetr::rfdetr_model_forward(*model, input.get(), size, backend);
        const std::chrono::duration<double> elapsed = Clock::now() - start;
        if (output.class_logits.empty() || output.bbox_cxcywh.empty()) {
            throw std::runtime_error("Forward failed on " + filename);
        }
        times << image_id << ',' << filename.substr(filename.find_last_of('/') + 1)
              << ',' << elapsed.count() << '\n';

        rfdetr_detection* boxes;
        size_t count;
        rfdetr_select_detections(output.class_logits.data(), output.bbox_cxcywh.data(),
                                 output.num_queries, output.num_classes, 0.0f, config.num_queries,
                                 category_ids.data(), category_ids.size(), image->width,
                                 image->height, &boxes, &count);
        for (size_t index = 0; index < count; ++index) {
            const auto& box = boxes[index];
            if (box.x2 > box.x1 && box.y2 > box.y1) {
                predictions << image_id << ',' << box.class_id << ',' << box.score << ','
                            << box.x1 << ',' << box.y1 << ',' << box.x2 << ',' << box.y2 << '\n';
            }
        }
        rfdetr_detections_free(boxes, count);
        ++processed;
        if (processed == 1 || processed % 100 == 0) {
            std::cerr << processed << " images\n";
        }
    }
}
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: rfdetr-coco WEIGHTS THREADS WARMUP < image-list\n";
        return 2;
    }
    try {
        run(argv[1], std::stoi(argv[2]), std::stoi(argv[3]));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
