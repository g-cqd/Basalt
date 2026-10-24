// Shims for the few llama.cpp types the verbatim DRY code names, and a driver. Nothing in dry_verbatim.h is edited.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <unordered_map>
#include <vector>
typedef int32_t llama_token;
struct llama_token_data { llama_token id; float logit; float p; };
struct llama_token_data_array { llama_token_data * data; size_t size; int64_t selected; bool sorted; };
struct llama_sampler { void * ctx; };
#include "dry_verbatim.h"
int main() {
    int cases;
    if (scanf("%d", &cases) != 1) return 1;
    for (int c = 0; c < cases; ++c) {
        float multiplier, base; int allowed, lastN, vocab, n, nb;
        scanf("%f %f %d %d %d %d", &multiplier, &base, &allowed, &lastN, &vocab, &n);
        std::vector<llama_token> history(n);
        for (auto & t : history) scanf("%d", &t);
        scanf("%d", &nb);
        std::unordered_multimap<llama_token, std::vector<llama_token>> breakers;
        for (int b = 0; b < nb; ++b) {
            int len; scanf("%d", &len);
            std::vector<llama_token> seq(len);
            for (auto & t : seq) scanf("%d", &t);
            // `dry_processed_breakers` maps a head token to the tail after it: the head is the sequence's first token.
            breakers.emplace(seq[0], std::vector<llama_token>(seq.begin() + 1, seq.end()));
        }
        // llama_sampler_init_dry clamps a negative last_n to 0 (the sampler is then disabled); "the whole context" is spelled by the caller
        // with an explicit length. The driver does the same: a case with no window passes a length no context reaches.
        int effective = lastN < 0 ? (1 << 20) : lastN;
        size_t capacity = lastN > 0 ? (size_t) lastN : std::max<size_t>(n, 1);
        llama_sampler_dry ctx{multiplier, base, allowed, effective, breakers, {}, {}, ring_buffer<llama_token>(capacity)};
        for (auto t : history) ctx.last_tokens.push_back(t);
        std::vector<llama_token_data> row(vocab);
        for (int i = 0; i < vocab; ++i) row[i] = {i, 0.0f, 0.0f};
        llama_token_data_array array{row.data(), row.size(), -1, false};
        llama_sampler smpl{&ctx};
        llama_sampler_dry_apply(&smpl, &array);
        for (int i = 0; i < vocab; ++i) printf("%s%.9g", i ? " " : "", row[i].logit);
        printf("\n");
    }
    return 0;
}
