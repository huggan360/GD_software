#include "program.hpp"
#include <algorithm>
#include <deque>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

// Kör ett färdigt videoklipp genom modellerna, spårningen och produktbeslutet.
Json process_video(const RunOptions& options, const Settings& settings) {

//-------------------
// A: läs in inställningar och ta emot json från orkestrator
//-------------------


    auto stage_start = Clock::now();
    Json request = read_json(options.request_file);
    timings.add("request_read", stage_start);

    std::string camera = request.at("camera");
    if (!settings.values["cameras"][camera]) throw std::runtime_error("finns ingen kamera i conf");

    std::filesystem::path source = request.at("video_path").get<std::string>();

    double offset = request.value("offset_seconds", 0.0);
    // Kameran sitter på sidan. Orkestratorn sparar videon som den är och anger hur bilderna ska vridas (medurs).
    int rotation = request.value("rotation", 0);
    if (rotation != 0 && rotation != 90 && rotation != 180 && rotation != 270) throw std::runtime_error("rotation ska vara 0, 90, 180 eller 270");

    YAML::Node config = settings.values, tracking = config["tracking"];

    // Så många bilder utspridda över varje spår klassificeras av Next-ViT (classifier.photos_per_track).
    int photos_per_track = config["classifier"]["photos_per_track"].as<int>(20);

    // Kontinuerlig inlärning (learning i video.yaml). Minnet med rättelser läses en gång per körning.
    bool learning = config["learning"]["enabled"].as<bool>(false);
    std::filesystem::path memory_file = settings.model_folder / config["learning"]["memory"].as<std::string>("memory/memory.json");
    Json memory = Json::array();
    if (learning && std::filesystem::exists(memory_file)) memory = read_json(memory_file);


//-------------------
// B: Öppna videon och bestäm vilka bildrutor som ska analyseras
//-------------------

    stage_start = Clock::now();
    cv::VideoCapture video(source.string());
    double fps = video.get(cv::CAP_PROP_FPS);
    int width = int(video.get(cv::CAP_PROP_FRAME_WIDTH)), height = int(video.get(cv::CAP_PROP_FRAME_HEIGHT));
    if (rotation == 90 || rotation == 270) std::swap(width, height); // bredd och höjd efter vridningen
    if (fps <= 0 || width <= IGNORE_RIGHT_PIXELS || height <= 0) throw std::runtime_error("Kan inte läsa videon.");
    timings.add("video_open", stage_start);


    int visible_width = width - IGNORE_RIGHT_PIXELS; //ta bort insidan av kylskåp

    //-------------------
    // Steg C: Ladda YOLO och starta spårningen
    //-------------------

    stage_start = Clock::now();
    auto yolo = std::make_unique<YoloClassifier>(settings);
    timings.add("yolo_load", stage_start);
    stage_start = Clock::now();
    Tracker tracker(fps, tracking, cv::Size(width, height));
    auto& products = tracker.products;
    timings.add("tracking_setup", stage_start);
    cv::Mat frame;
    int frame_number = 0;
    bool video_finished = false;

    // Originalets RGB-bild behålls tills rätt YOLO-svar har använts av spårningen.
    struct VideoFrame { double time; cv::Mat rgb; Clock::time_point started; };

    std::deque<VideoFrame> frames;
    auto frames_start = Clock::now();


    while (!video_finished || !frames.empty()) {

//-------------------
// Steg D: Läs, förbered och skicka nästa bilder till YOLO
//-------------------

        // Fyll bara de lediga platserna. En full kö väntar; den kastar aldrig bort bildrutor.
        while (!video_finished && int(frames.size()) < yolo->queue_size) {
            auto frame_start = Clock::now();
            bool has_frame = video.read(frame);
            if (!has_frame) { timings.add("video_eof", frame_start); video_finished = true; break; }
            if (rotation == 90) cv::rotate(frame, frame, cv::ROTATE_90_CLOCKWISE);
            else if (rotation == 180) cv::rotate(frame, frame, cv::ROTATE_180);
            else if (rotation == 270) cv::rotate(frame, frame, cv::ROTATE_90_COUNTERCLOCKWISE);
            timings.add("video_read", frame_start);
            stage_start = Clock::now();
            cv::Mat rgb;
            cv::cvtColor(frame(cv::Rect(0, 0, visible_width, height)), rgb, cv::COLOR_BGR2RGB);
            timings.add("frame_prepare", stage_start);
            yolo->send(rgb); //till YOLO; Hailo fortsätter medan vi arbetar vidare
            frames.push_back({frame_number++ / fps, std::move(rgb), frame_start});
        }
        if (frames.empty()) break;

//-------------------
// Steg E: Hämta YOLO-svaret och uppdatera spårningen
//-------------------

        // Hämta alltid äldsta bilden först, även om andra Hailo-jobb redan är klara.
        VideoFrame current = std::move(frames.front());
        frames.pop_front();
        const cv::Mat& rgb = current.rgb;
        std::vector<Detection> boxes = yolo->receive();
        double time = current.time;
        std::vector<TrackedObject> objects = tracker.update(boxes, time);

//-------------------
// Steg F: Spara produktbilder utspridda över spåret, de går senare till Next-ViT
//-------------------

        for (const TrackedObject& object : objects) {
            keep_product_photo(products[object.id], rgb, object.box, time, photos_per_track);
        }

        timings.add("frame_latency", current.started);
    }

    timings.add("frames_wall", frames_start);
    yolo.reset(); // Videon är klar: YOLO släpper Hailo så att Next-ViT kan använda den.
    Json tracks = Json::array(), movements = Json::array();


//-------------------
// Steg H: Bedöm objektens rörelse och passager mellan zonerna
//-------------------

// Next-ViT laddas på Hailo först när ett objekt behöver klassificeras.
    std::unique_ptr<VitClassifier> vit;
    for (auto& item : products) {
        ProductTrack& product = item.second;
        stage_start = Clock::now();
        find_movements(product, width, offset);
        double movement = track_movement(product.observations);
        timings.add("zones_movement", stage_start);
        if (!product.photos.empty() && (!product.events.empty() || movement >= tracking["minimum_movement"].as<double>())) {


                //-------------------
                // Steg I: Klassificera spårets bilder med Next-ViT och bestäm produktnamnet
                //-------------------


                if (!vit) {
                    stage_start = Clock::now();
                    vit = std::make_unique<VitClassifier>(settings);
                    timings.add("vit_load", stage_start);
                }

                stage_start = Clock::now();
                decide_product(product, *vit, config["classifier"]["confidence"].as<float>()); // medel över spårets bilder
                timings.add("vit_total", stage_start);

                // Miniatyrbilden sparas bredvid resultatet: bilden där Next-ViT var säkrast.
                std::string thumbnail = "thumbnail-" + product.details["id"].get<std::string>() + ".jpg";
                cv::Mat bgr;
                cv::cvtColor(product.photos[product.thumbnail].image, bgr, cv::COLOR_RGB2BGR);
                cv::imwrite((options.result_file.parent_path() / thumbnail).string(), bgr);
                product.details["thumbnail"] = thumbnail;

                // Kontinuerlig inlärning: använd minnet och spara spårets embedding i resultatet.
                if (learning) {
                    use_memory(product, memory, config["learning"]["similarity"].as<float>(0.70f));
                    product.details["features"] = product.features;
                }

        }
        for (const auto& event : product.events) movements.push_back({{"track_id", product.details["id"]}, {"direction", event["direction"]}, {"category", product.details["category"]}, {"classification_confidence", product.details["classification_confidence"]}, {"start", event["start"]}, {"end", event["end"]}});
        tracks.push_back(product_result(product));
    }

    //-------------------
    // Steg J: bygg json till orkestratorn
    //-------------------

    stage_start = Clock::now();
    // Sorterar passagerna efter tidpunkten i klippet.
    std::sort(movements.begin(), movements.end(), [](const Json& first, const Json& second) { return first["start"].get<double>() < second["start"].get<double>(); });

    Json result = {{"schema_version", 2}, {"capture_id", request.at("capture_id")}, {"event_id", request.at("event_id")}, {"tracks", tracks}, {"movements", movements}};
    timings.add("result_build", stage_start);

    return result;
}
