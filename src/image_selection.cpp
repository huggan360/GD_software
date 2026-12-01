#include "program.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

//----------------------------------------
// Spara produktbilder till Next-ViT
// Under videon sparar vi bilder jämnt utspridda över hela spåret, högst max_photos st
// (classifier.photos_per_track i video.yaml). Alla sparade bilder klassificeras sedan och medelvärdesbildas.
// bilden får max vara 512px för att Next-ViT inte ska gå för långsamt
//----------------------------------------

void keep_product_photo(ProductTrack& track, const cv::Mat& image, const cv::Rect2f& box, double time, int max_photos) {
    // Vi sparar bara var photo_step:e bildruta i spåret. photo_step fördubblas när listan blir full.
    track.frames_seen++;
    if ((track.frames_seen - 1) % track.photo_step != 0) return;

    auto stage_start = Clock::now();

    int left = std::clamp(int(std::floor(box.x)), 0, image.cols); //floor och ceil avrundar olika
    int top = std::clamp(int(std::floor(box.y)), 0, image.rows);
    int right = std::clamp(int(std::ceil(box.x + box.width)), 0, image.cols);
    int bottom = std::clamp(int(std::ceil(box.y + box.height)), 0, image.rows);

    // om den är mindre än 32x32 pixlar så är det kört
    if (right - left < 32 || bottom - top < 32) return;

    // Skapa produktbilden som senare används av Next-ViT.
    cv::Mat product_area = image(cv::Rect(left, top, right - left, bottom - top));
    double scale = 512.0 / std::max(product_area.cols, product_area.rows);
    cv::Mat photo;
    if (scale < 1) cv::resize(product_area, photo, {}, scale, scale, cv::INTER_AREA);
    else photo = product_area.clone();
    track.photos.push_back({time, photo});

    // För många bilder: behåll varannan och spara hälften så ofta framöver.
    if (int(track.photos.size()) > std::max(2, max_photos)) {
        std::vector<ProductPhoto> half;
        for (int i = 0; i < int(track.photos.size()); i += 2) half.push_back(track.photos[i]);
        track.photos = half;
        track.photo_step *= 2;
    }

    timings.add("photo_save", stage_start);
}

// Väljer produktbilden mitt i tracket för att visa mest för att undvika att ta den bästa för detta kräver ytterligare 2 sökloopar
Json product_result(const ProductTrack& track) {
    int middle = track.observations.size() / 2;
    const auto& observation = track.observations[middle];
    const auto& box = observation.box;

    Json result = track.details;
    result["start"] = track.observations.front().time;
    result["end"] = track.observations.back().time;
    result["time"] = observation.time;
    result["box"] = {box.x,box.y,box.x + box.width,box.y + box.height};

    // Spårets väg: rutan i varje bildruta där spårningen följde produkten (andel av bildens bredd och höjd, tid i sekunder).
    Json observations = Json::array();
    for (const Observation& row : track.observations) {
        observations.push_back({{"time", row.time}, {"box", {row.box.x, row.box.y, row.box.x + row.box.width, row.box.y + row.box.height}}});
    }
    result["observations"] = observations;

    return result;
}
