#include "program.hpp"
#include <cmath>
#include <fstream>
#include <iostream>

//-------------------
// Läs och skriv JSON-filer
//-------------------

// Läser in en json
Json read_json(const std::filesystem::path& file) {
    std::ifstream input(file);
    if (!input) throw std::runtime_error("Kan inte läsa " + file.string());
    return Json::parse(input);
}

// Skriver klart en tillfällig fil och ger den sedan resultatfilens namn.

void write_json(const std::filesystem::path& file, const Json& value) {
    std::filesystem::create_directories(file.parent_path());
    std::filesystem::path temporary = file.string() + ".tmp";
    std::ofstream output(temporary);
    output << value.dump() << '\n';
    output.close();

    if (!output) throw std::runtime_error("Kan inte skriva " + file.string());
    std::filesystem::rename(temporary, file);
}

// Gör sökvägarna relativa till config filen
Settings load_settings(const RunOptions& options) {

    Settings settings;
    settings.values = YAML::LoadFile(options.config_file.string());
    YAML::Node config = settings.values;
    std::filesystem::path config_folder = options.config_file.parent_path();
    settings.model_folder = std::filesystem::absolute(config_folder / config["models_directory"].as<std::string>());

    if (!options.model_folder.empty()) settings.model_folder = std::filesystem::absolute(options.model_folder);
    settings.vit_file = settings.model_folder / config["classifier"]["checkpoint"].as<std::string>();
    settings.yolo_file = settings.model_folder / config["detector"]["hef"].as<std::string>();
    settings.label_file = settings.model_folder / config["detector"]["hef_labels"].as<std::string>("yolo/classes.txt");
    settings.vit_weight = config["classifier"]["vit_weight"].as<float>(0.7f);
    if (!std::isfinite(settings.vit_weight) || settings.vit_weight < 0 || settings.vit_weight > 1) throw std::runtime_error("vit_weight ska ligga mellan 0 och 1.");

    return settings;
}

// läser startargument: --request FIL --output FIL och valfritt --config FIL --models-dir MAPP
// Körläget (production, test ...) behövs inte här, programmet gör samma sak i alla lägen.
RunOptions read_options(int count, char** arguments) {
    RunOptions options;

    options.config_file = std::filesystem::canonical("/proc/self/exe").parent_path().parent_path() / "configs/video.yaml";

    // Varje argument följs av ett värde.
    if (count % 2 == 0) throw std::runtime_error("missing value");

    for (int i = 1; i < count; i += 2) {
        std::string arg = arguments[i];
        std::string value = arguments[i + 1];

        if (arg == "--request")
            options.request_file = value;
        else if (arg == "--output")
            options.result_file = value;
        else if (arg == "--config")
            options.config_file = value;
        else if (arg == "--models-dir")
            options.model_folder = value;
        else
            throw std::runtime_error("Unkown argument " + arg);
    }

    if (options.request_file.empty() || options.result_file.empty()) {
        throw std::runtime_error("Du kör: --request FIL --output FIL [--config FIL] [--models-dir MAPP]");
        }

    options.result_file = std::filesystem::absolute(options.result_file);
    options.config_file = std::filesystem::absolute(options.config_file);

    return options;
}

//-------------------
// Programmets startpunkt
//-------------------

// main kör pipeline
int main(int count, char** arguments) {

    auto program_start = Clock::now();

    try {

        //-------------------------------------
        // 1: läs argumenten och inställningarna
        //--------------------------------------

        RunOptions options = read_options(count, arguments);

        auto start = Clock::now();
        Settings settings = load_settings(options);
        timings.add("settings_load", start);

        //-----------------------------------------
        // 2: Kör videon genom pipelinen
        //---------------------------------------

        start = Clock::now();
        Json result = process_video(options, settings);
        timings.add("pipeline_total", start);

        //---------------------------------------------
        //3: Spara resultatet och printa tidsmätningar
        //--------------------------------------------

        start = Clock::now();
        write_json(options.result_file, result);
        timings.add("json_write", start);
        timings.add("program_total", program_start);
        timings.print();

        return 0;
    } catch (const std::exception& error) {


        std::cerr << "Kunde inte köras: " << error.what() << '\n';
        return 1;
    }
}
