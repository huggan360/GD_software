#pragma once

#include <cstdint>
#include <chrono>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <memory>
#include <string>
#include <vector>

// inte standard
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <ByteTrack/BYTETracker.h>
#include <yaml-cpp/yaml.h>
#include <hailo/hailort.hpp>

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;



// Hela höjden: högerområdet ignoreras, gränszonen direkt till vänster räknas som inne.
const int IGNORE_RIGHT_PIXELS = 450;
const int BORDER_ZONE_PIXELS = 250;


// En tidsmätning i millisekunder, samlad över alla anrop till samma steg.
struct TimeReading {
    int calls = 0;
    double total = 0;
};

// Samlar väggtid för den här körningen. Tider för hela steg innehåller även deras delsteg.
class Timings {
    public:
        double add(const std::string& name, Clock::time_point start, Clock::time_point finish = Clock::now());
        void print() const;

    private:
        std::map<std::string, TimeReading> readings;

};


extern Timings timings;


// En ruta som YOLO hittat, tillsammans med modellens klasspoäng.
struct Detection {
    cv::Rect2f box;
    float score;
    int label;
};

// produktbild till Next-ViT
struct ProductPhoto {
    double time;
    cv::Mat image;
};

// håller samma föremål i klippet
struct Observation {
    double time;
    cv::Rect2f box;
};

struct ProductTrack {
    Json details;
    std::vector<ProductPhoto> photos;
    std::vector<Observation> observations;
    Json events = Json::array();
    std::vector<float> features;            // spårets embedding från Next-ViT (medel över bilderna), används av minnet
    int thumbnail = 0;                      // bilden där Next-ViT var säkrast på den valda kategorin
    int frames_seen = 0, photo_step = 1;    // för att sprida ut bilderna över spåret
};

// Ett objekt som ByteTrack har följt i den aktuella bildrutan.
struct TrackedObject {
    int id;
    cv::Rect2f box;
    float score;
};

// Det som orkestratorn skickar när programmet startas.
struct RunOptions {
    std::filesystem::path request_file, result_file, config_file, model_folder;
};

// filer och inställningar som används
struct Settings {
    YAML::Node values;
    std::filesystem::path model_folder, vit_file, vit_label_file, yolo_file, label_file;
};


struct HailoRequest;




// Kör Next-ViT på Hailo-8. Ger kategoripoäng och bildens embedding (används av minnet).
class VitClassifier {
    public:
        VitClassifier(const Settings& settings);
        ~VitClassifier();

        std::vector<float> classify(const cv::Mat& image, std::vector<float>& features);
        std::vector<std::string> class_names;
    private:
        std::unique_ptr<hailort::VDevice> device;
        std::shared_ptr<hailort::InferModel> model;
        hailort::ConfiguredInferModel network;
        std::unique_ptr<hailort::ConfiguredInferModel::Bindings> bindings;
        std::vector<uint8_t> input;
        std::vector<float> logits, embedding;
        int size = 224;
};


// Här finns de Hailo-specifika delarna. Resten av programmet arbetar med vanliga produktrutor.
class YoloClassifier {
    public:
        YoloClassifier(const Settings& settings);
        ~YoloClassifier();

        void send(const cv::Mat& image);
        std::vector<Detection> receive();
        std::vector<std::string> class_names;
        int queue_size = 1;

    private:
        std::unique_ptr<hailort::VDevice> device;
        std::shared_ptr<hailort::InferModel> model;
        hailort::ConfiguredInferModel network;
        std::vector<std::unique_ptr<HailoRequest>> requests;
        int next_send = 0, next_receive = 0, pending = 0;
        std::vector<hailo_vstream_info_t> outputs;
        std::string input_name;
        int width = 640, height = 640;
        float minimum_score = 0.15f;
        int max_detections = 100;
        std::vector<std::string> excluded_labels;
};

// bytetrack tracker
class Tracker {
    public:
        Tracker(double fps, const YAML::Node& settings, cv::Size image_size);
        std::vector<TrackedObject> update(const std::vector<Detection>& boxes, double time);
        std::map<int, ProductTrack> products;
    private:
        byte_track::BYTETracker tracker;
        cv::Size image_size;
};


//-------------------------------------------------
// Hjälpfunktioner
//------------------------------------------------


Json read_json(const std::filesystem::path& file);

void write_json(const std::filesystem::path& file, const Json& value);

Settings load_settings(const RunOptions& options);

cv::Mat resize_for_yolo(const cv::Mat& image, int width, int height, float& scale, int& left, int& top);

cv::Mat prepare_for_vit(const cv::Mat& image, int size);

Json process_video(const RunOptions& options, const Settings& settings);

void decide_product(ProductTrack& track, VitClassifier& vit, float minimum_score);

void keep_product_photo(ProductTrack& track, const cv::Mat& image, const cv::Rect2f& box, double time, int max_photos);

void use_memory(ProductTrack& track, const Json& memory, float minimum_similarity);

Json product_result(const ProductTrack& track);

void find_movements(ProductTrack& track, int image_width, double offset);

double track_movement(const std::vector<Observation>& observations);




