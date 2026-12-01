#include "program.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

//----------------------------------------
// Välj en produktbild till ViT
// Under videon sparar vi bilder jämnt utspridda över hela spåret (högst MAX_PHOTOS st).
// När videon är slut tar choose_photo den största och skarpaste bilden ur mittersta halvan av spåret.
// bilden får max vara 512px för att vit inte ska gå för långsamt (men kan undersöka detta vidare såklart)
//----------------------------------------

const int MAX_PHOTOS = 20;

bool keep_product_photo(ProductTrack& track, const cv::Mat& image, const cv::Rect2f& box, double time) {
    // Vi sparar bara var photo_step:e bildruta i spåret. photo_step fördubblas när listan blir full.
    track.frames_seen++;
    if ((track.frames_seen - 1) % track.photo_step != 0) return false;

    auto stage_start = Clock::now();

    int left = std::clamp(int(std::floor(box.x)), 0, image.cols); //floor och ceil avrundar olika
    int top = std::clamp(int(std::floor(box.y)), 0, image.rows);
    int right = std::clamp(int(std::ceil(box.x + box.width)), 0, image.cols);
    int bottom = std::clamp(int(std::ceil(box.y + box.height)), 0, image.rows);

    // om den är mindre än 32x32 pixlar så är det kört
    if (right - left < 32 || bottom - top < 32) {
        timings.add("photo_quality", stage_start);
        return false;
    }

    cv::Mat product_area = image(cv::Rect(left, top, right - left, bottom - top));
    double scale = std::min(32.0, 512.0 / std::max(product_area.cols, product_area.rows));

    //följande beräknar bildkvaliten
    cv::Mat grey, edges, photo;
    cv::cvtColor(product_area, grey, cv::COLOR_RGB2GRAY);
    if (scale < 1) cv::resize(grey, grey, {}, scale, scale, cv::INTER_AREA);

    // Skärpan uppskattas först med Variance of Laplacian
    // Referens: Ali & Mahmood (2018), Applied Sciences, 8(5), 807.
    // https://doi.org/10.3390/app8050807
    cv::Laplacian(grey, edges, CV_64F);
    cv::Scalar average, deviation;
    cv::meanStdDev(edges, average, deviation);
    double sharpness = deviation[0] * deviation[0];

    // Större och skarpare är bättre. Ytan räknas i originalbilden, innan vi förminskar.
    double quality = sharpness * (right - left) * (bottom - top);

    timings.add("photo_quality", stage_start);

    stage_start = Clock::now();

    // Skapa produktbilden som senare kan användas av ViT.
    if (scale < 1) cv::resize(product_area, photo, {}, scale, scale, cv::INTER_AREA);
    else photo = product_area.clone();
    track.photos.push_back({quality, time, photo, {}});

    // För många bilder: behåll varannan (den nyaste är kvar) och spara hälften så ofta framöver.
    if (int(track.photos.size()) > MAX_PHOTOS) {
        std::vector<ProductPhoto> half;
        for (int i = 0; i < int(track.photos.size()); i += 2) half.push_back(track.photos[i]);
        track.photos = half;
        track.photo_step *= 2;
    }

    timings.add("photo_save", stage_start);
    return true;
}

// Behåller en enda bild: den största och skarpaste i mittersta halvan av spåret.
void choose_photo(ProductTrack& track) {
    int count = track.photos.size();
    if (count == 0) return;

    int best = count / 2;
    for (int i = count / 4; i < count - count / 4; ++i) {
        if (track.photos[i].quality > track.photos[best].quality) best = i;
    }

    ProductPhoto chosen = track.photos[best];
    track.photos = {chosen};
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

    return result;
}
