#include "program.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>


//---------------------------------------
// Förbered bilder och jämför produktrutor
//---------------------------------------------------

// Anpassar bildstorleken för att bevara proportionen
cv::Mat resize_for_yolo(const cv::Mat& image, int width, int height, float& scale, int& left, int& top) {
    scale = std::min(float(width) / image.cols, float(height) / image.rows);
    cv::Mat resized;
    cv::resize(image, resized, {int(std::nearbyint(image.cols * scale)), int(std::nearbyint(image.rows * scale))});
    left = (width - resized.cols) / 2;
    top = (height - resized.rows) / 2;
    cv::Mat padded(height, width, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(padded(cv::Rect(left, top, resized.cols, resized.rows)));
    return padded; //returnerar en bild
}

// Förbereder en produktbild för Next-ViT på samma sätt som i träningen (GD_vision: PrepareViTImage, SquarePad, Resize).
// 1: gråaktiga pixlar får upp till 8 % starkare färg, 2: kontrasten höjs 5 %, 3: grå kant (127) till en kvadrat, 4: size x size.
cv::Mat prepare_for_vit(const cv::Mat& image, int size) {
    cv::Mat colour(image.size(), CV_8UC3);
    double luminance_sum = 0;
    for (int y = 0; y < image.rows; ++y) {
        for (int x = 0; x < image.cols; ++x) {
            cv::Vec3b pixel = image.at<cv::Vec3b>(y, x);
            float r = pixel[0] / 255.0f, g = pixel[1] / 255.0f, b = pixel[2] / 255.0f;
            float highest = std::max({r, g, b}), lowest = std::min({r, g, b});
            float saturation = (highest - lowest) / std::max(highest, 1e-6f);
            float grey = 0.299f * r + 0.587f * g + 0.114f * b;
            float boost = 1.0f + 0.08f * (1.0f - saturation);
            cv::Vec3b result;
            for (int c = 0; c < 3; ++c) result[c] = uchar(std::nearbyint(std::clamp(grey + (pixel[c] / 255.0f - grey) * boost, 0.0f, 1.0f) * 255));
            colour.at<cv::Vec3b>(y, x) = result;
            // Ljusheten räknas som Pillow gör ("L"-bilden), för kontrasten nedan.
            luminance_sum += (result[0] * 19595 + result[1] * 38470 + result[2] * 7471 + 32768) >> 16;
        }
    }

    // Kontrast som Pillow: avståndet till bildens medelljushet blir 5 % större.
    int average = int(luminance_sum / (image.rows * image.cols) + 0.5);
    cv::Mat contrast;
    colour.convertTo(contrast, CV_32FC3);
    contrast = (contrast - cv::Scalar(average, average, average)) * 1.05 + cv::Scalar(average, average, average);
    for (float& value : cv::Mat_<float>(contrast.reshape(1))) value = std::floor(std::clamp(value, 0.0f, 255.0f));
    contrast.convertTo(colour, CV_8UC3);

    // Grå kant så att hela produkten syns i en kvadrat, sedan rätt storlek.
    int side = std::max(image.cols, image.rows);
    cv::Mat square(side, side, CV_8UC3, cv::Scalar(127, 127, 127));
    colour.copyTo(square(cv::Rect((side - image.cols) / 2, (side - image.rows) / 2, image.cols, image.rows)));
    cv::Mat resized;
    cv::resize(square, resized, {size, size}, 0, 0, side > size ? cv::INTER_AREA : cv::INTER_LINEAR);
    return resized;
}
