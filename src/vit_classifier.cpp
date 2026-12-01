// Kör Next-ViT-Small på Hailo-8. Modellen tränas och kompileras i GD_vision (main_next.py, compile/onnx_next.py
// och compile/hailo_next.py) och får en färdig 224x224 RGB-bild. Den ger kategoripoäng och bildens embedding.
// Referens: Li et al. (2022), Next-ViT: Next Generation Vision Transformer for Efficient Deployment in
// Realistic Industrial Scenarios. https://arxiv.org/abs/2207.05501

#include "program.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <thread>

using namespace hailort;

//-------------------------------------------------
// 1: Ladda Next-ViT på Hailo och läs klassnamnen
//------------------------------------------------

VitClassifier::VitClassifier(const Settings& settings) {
    // En kategori per rad, i samma ordning som modellens poäng.
    std::ifstream labels(settings.vit_label_file);
    std::string name;
    while (std::getline(labels, name)) {
        if (!name.empty() && name.back() == '\r') name.pop_back();
        if (!name.empty()) class_names.push_back(name);
    }
    if (class_names.empty()) throw std::runtime_error("Next-ViT behöver klassnamn i " + settings.vit_label_file.string());

    // YOLO har precis släppt Hailo-enheten. Vänta en kort stund om den inte är ledig än.
    hailo_vdevice_params_t device_settings;
    if (hailo_init_vdevice_params(&device_settings) != HAILO_SUCCESS) throw std::runtime_error("Kan inte förbereda Hailo-enheten.");
    device_settings.scheduling_algorithm = HAILO_SCHEDULING_ALGORITHM_NONE;
    for (int attempt = 0; !device; ++attempt) {
        auto available_device = VDevice::create(device_settings);
        if (available_device) device = available_device.release();
        else if (attempt == 30) throw std::runtime_error("Hailo-enheten är upptagen eller saknas.");
        else std::this_thread::sleep_for(std::chrono::seconds(1));
    }

    model = device->create_infer_model(settings.vit_file.string()).expect("Kan inte läsa Next-ViT:s HEF-fil.");
    model->set_batch_size(1);
    std::string input_name = model->get_input_names().at(0);
    size = model->hef().get_input_vstream_infos().expect("Kan inte läsa modellens bildingång.").at(0).shape.width;
    model->input(input_name).expect("Bildingången saknas.").set_format_type(HAILO_FORMAT_TYPE_UINT8);
    model->input(input_name).expect("Bildingången saknas.").set_format_order(HAILO_FORMAT_ORDER_NHWC);
    for (const std::string& output : model->get_output_names()) {
        model->output(output).expect("Modellutgången saknas.").set_format_type(HAILO_FORMAT_TYPE_FLOAT32);
    }
    network = model->configure().expect("Kan inte förbereda Next-ViT på Hailo.");
    if (network.activate() != HAILO_SUCCESS) throw std::runtime_error("Kan inte aktivera Next-ViT på Hailo.");

    // Bindningarna kopplar våra buffertar till modellens ingång och utgångar en gång för alla.
    bindings = std::make_unique<ConfiguredInferModel::Bindings>(network.create_bindings().expect("Kan inte koppla buffertarna."));
    input.resize(model->input(input_name).expect("Bildingången saknas.").get_frame_size());
    if (bindings->input(input_name).expect("Bildingången saknas.").set_buffer(MemoryView(input.data(), input.size())) != HAILO_SUCCESS)
        throw std::runtime_error("Kan inte koppla bildingången.");

    // Två utgångar: kategoripoängen (en per klass) och embedding (resten).
    for (const std::string& output : model->get_output_names()) {
        int values = model->output(output).expect("Modellutgången saknas.").get_frame_size() / sizeof(float);
        std::vector<float>& buffer = values == int(class_names.size()) ? logits : embedding;
        buffer.resize(values);
        if (bindings->output(output).expect("Modellutgången saknas.").set_buffer(MemoryView(buffer.data(), values * sizeof(float))) != HAILO_SUCCESS)
            throw std::runtime_error("Kan inte koppla modellutgången.");
    }
    if (logits.empty()) throw std::runtime_error("Next-ViT:s utgång stämmer inte med klassnamnen.");
}

VitClassifier::~VitClassifier() {
    network.shutdown();
}

//-------------------------------------
// 2 Kör en produktbild genom Next-ViT
//---------------------------------------

// returnerar en array med scores (softmax). features får bildens embedding med längden 1.
std::vector<float> VitClassifier::classify(const cv::Mat& image, std::vector<float>& features) {
    auto stage_start = Clock::now();
    cv::Mat prepared = prepare_for_vit(image, size);
    std::memcpy(input.data(), prepared.data, input.size());
    timings.add("vit_prepare", stage_start);

    stage_start = Clock::now();
    if (network.run(*bindings, std::chrono::seconds(10)) != HAILO_SUCCESS) throw std::runtime_error("Next-ViT på Hailo misslyckades.");
    timings.add("vit_forward", stage_start);

    // Softmax gör poängen till sannolikheter som summerar till 1.
    float highest = *std::max_element(logits.begin(), logits.end());
    std::vector<float> scores(logits.size());
    float sum = 0;
    for (int i = 0; i < int(logits.size()); ++i) {
        scores[i] = std::exp(logits[i] - highest);
        sum += scores[i];
    }
    for (float& score : scores) score /= sum;

    // Embedding får längden 1, så att minnet kan jämföra med cosinuslikhet.
    float length = 0;
    for (float value : embedding) length += value * value;
    length = std::sqrt(length);
    features.clear();
    for (float value : embedding) features.push_back(length > 0 ? value / length : 0);

    return scores;
}
