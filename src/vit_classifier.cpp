#include "program.hpp"
#include <ATen/Parallel.h>
#include <torch/csrc/jit/passes/tensorexpr_fuser.h>

//-------------------------------------------------
// 1: Ladda vit och klassnamn
//------------------------------------------------

// Modellfilen innehåller även klassnamn, så vi slipper hålla en separat ViT-lista uppdaterad.
VitClassifier::VitClassifier(const std::filesystem::path& file) {
    at::set_num_threads(4);

    torch::jit::setTensorExprFuserEnabled(false);
    torch::jit::ExtraFilesMap extra_files{{"metadata.json", ""}};
    network = torch::jit::load(file.string(), torch::kCPU, extra_files);
    network.eval();

    Json details = Json::parse(extra_files.at("metadata.json"));

    class_names = details.at("classes").get<std::vector<std::string>>();
}

//-------------------------------------
// 2 Kör en produktbild genom ViT
//---------------------------------------


// returnerar en array med scores. features får bildens embedding om modellen ger en.
std::vector<float> VitClassifier::classify(const cv::Mat& image, std::vector<float>& features) {
    auto stage_start = Clock::now();
    c10::InferenceMode inference;
    torch::Tensor input = torch::from_blob(image.data, {image.rows, image.cols, 3}, torch::kUInt8);
    timings.add("vit_tensor", stage_start);

    stage_start = Clock::now();
    torch::IValue output = network.forward({input});
    torch::Tensor logits;

    // Modellen ger antingen bara poängen, eller poängen och bildens embedding (384 tal) som används av minnet.
    if (output.isTuple()) {
        logits = output.toTuple()->elements()[0].toTensor();
        torch::Tensor embedding = output.toTuple()->elements()[1].toTensor().contiguous();
        features.assign(embedding.data_ptr<float>(), embedding.data_ptr<float>() + embedding.numel());
    } else {
        logits = output.toTensor();
    }
    timings.add("vit_forward", stage_start);

    stage_start = Clock::now();
    torch::Tensor scores = logits.softmax(1).contiguous();
    timings.add("vit_softmax", stage_start);

    stage_start = Clock::now();
    // Lånar poängen från tensorn och kopierar hela listan på en gång.
    const float* values = scores.data_ptr<float>();
    std::vector<float> result(values, values + class_names.size());
    timings.add("vit_result_copy", stage_start);
    return result;
}
