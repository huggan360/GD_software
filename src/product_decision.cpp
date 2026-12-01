#include "program.hpp"
#include <algorithm>
#include <cmath>

// Plockar ut de tre största poängen
Json top_three(std::vector<float> scores, const std::vector<std::string>& names) {
    Json result = Json::array();
    for (int position = 0; position < std::min(3, int(scores.size())); ++position) {
        int best = 0;
        for (int i = 1; i < int(scores.size()); ++i) if (scores[i] > scores[best]) best = i;
        result.push_back({{"category", names[best]}, {"confidence", scores[best]}});
        scores[best] = -1;
    }
    return result;
}

// Bestämmer produktnamnet för hela objektspåret. YOLO hittar bara "product", så det är Next-ViT som bestämmer.
// Next-ViT klassificerar alla sparade bilder i spåret (upp till photos_per_track, utspridda över spåret) och vi tar
// medelvärdet av sannolikheterna: ju fler bilder vi tittar på, desto mindre kan en suddig eller skymd bild avgöra.
// Miniatyrbilden är den bild där Next-ViT gav den valda kategorin högst sannolikhet.
void decide_product(ProductTrack& track, VitClassifier& vit, float minimum_score) {
    std::vector<std::vector<float>> photo_scores;
    std::vector<float> average(vit.class_names.size(), 0), embedding_sum;

    for (const ProductPhoto& photo : track.photos) {
        std::vector<float> embedding;
        std::vector<float> scores = vit.classify(photo.image, embedding); //------------------TILL VIT------------------------------
        for (int i = 0; i < int(scores.size()); ++i) average[i] += scores[i] / track.photos.size();
        if (embedding_sum.empty()) embedding_sum.assign(embedding.size(), 0);
        for (int i = 0; i < int(embedding.size()); ++i) embedding_sum[i] += embedding[i];
        photo_scores.push_back(scores);
    }

    Json top = top_three(average, vit.class_names);
    track.details["vit_top_categories"] = top;
    track.details["classification_confidence"] = top[0]["confidence"];
    track.details["photos_classified"] = int(track.photos.size());
    track.details["category"] = "unknown";
    if (top[0]["confidence"].get<float>() >= minimum_score) track.details["category"] = top[0]["category"];

    // Miniatyrbilden: där den valda kategorin fick högst sannolikhet.
    int best = std::max_element(average.begin(), average.end()) - average.begin();
    track.thumbnail = 0;
    for (int i = 1; i < int(photo_scores.size()); ++i) {
        if (photo_scores[i][best] > photo_scores[track.thumbnail][best]) track.thumbnail = i;
    }

    // Spårets embedding: medelvärdet av bildernas, med längden 1 igen.
    float length = 0;
    for (float value : embedding_sum) length += value * value;
    length = std::sqrt(length);
    track.features.clear();
    for (float value : embedding_sum) track.features.push_back(length > 0 ? value / length : 0);
}

// Kontinuerlig inlärning med ett visuellt minne: Next-ViT tränas aldrig om. Varje rättelse sparas som
// bildens embedding (1024 tal från Next-ViT, före klassificeringslagret) tillsammans med rätt namn.
// En ny bild jämförs med alla sparade embeddings (närmaste granne) och liknar den en rättelse
// tillräckligt mycket får produkten rättelsens namn.
// Embeddings har längden 1, så summan av produkterna är cosinuslikheten.
// Referens: Geirhos et al. (2025), Towards flexible perception with visual memory, ICML 2025.
// https://arxiv.org/abs/2408.08172
// Referens: Wang et al. (2019), SimpleShot: Revisiting Nearest-Neighbor Classification for Few-Shot Learning.
// https://arxiv.org/abs/1911.04623
void use_memory(ProductTrack& track, const Json& memory, float minimum_similarity) {
    float best = minimum_similarity;
    for (const Json& row : memory) {
        std::vector<float> saved = row.at("features").get<std::vector<float>>();
        if (saved.size() != track.features.size()) continue;

        float similarity = 0;
        for (int i = 0; i < int(saved.size()); ++i) similarity += saved[i] * track.features[i];

        if (similarity >= best) {
            best = similarity;
            track.details["category"] = row.at("name");
            track.details["memory_similarity"] = similarity;
        }
    }
}
