#include "program.hpp"
#include <algorithm>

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

// Bestämmer produktnamnet för hela objektspåret. YOLO hittar bara "product", så det är Next-ViT som bestämmer:
// spårets enda bild klassificeras och kategorin med högst poäng blir produktens namn.
void decide_product(ProductTrack& track, VitClassifier& vit, float minimum_score) {
    std::vector<float> scores = vit.classify(track.photos.front().image, track.features); //------------------TILL VIT------------------------------

    Json top = top_three(scores, vit.class_names);
    track.details["vit_top_categories"] = top;
    track.details["classification_confidence"] = top[0]["confidence"];
    track.details["category"] = "unknown";
    if (top[0]["confidence"].get<float>() >= minimum_score) track.details["category"] = top[0]["category"];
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
