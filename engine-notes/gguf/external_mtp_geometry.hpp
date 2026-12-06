#pragma once

#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <string>

// Select the appended block's geometry from its own GGUF. Reject a drafter
// whose architecture arrays do not agree with the first n base-model layers.
template <typename Value, typename ArrayType>
std::uint64_t external_mtp_layer_value(const Value* base, const Value* draft,
                                       int n, ArrayType array_type, const char* field) {
    auto invalid = [&](const char* reason) {
        return std::runtime_error(std::string("external MTP ") + field + ": " + reason);
    };
    if (n < 1 || !base || !draft) throw invalid("missing geometry metadata");
    if (base->type != array_type || draft->type != array_type)
        throw invalid("expected metadata arrays");
    if (base->items.size() < static_cast<std::size_t>(n) ||
        draft->items.size() <= static_cast<std::size_t>(n))
        throw invalid("metadata array is too short");
    for (int i = 0; i < n; ++i)
        if (base->items[static_cast<std::size_t>(i)].u != draft->items[static_cast<std::size_t>(i)].u)
            throw invalid("base and draft disagree on an existing layer");
    return draft->items[static_cast<std::size_t>(n)].u;
}
