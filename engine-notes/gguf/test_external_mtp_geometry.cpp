#include "external_mtp_geometry.hpp"

#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <vector>

enum class Type { Scalar, Array };
struct Item { std::uint64_t u; };
struct Value { Type type; std::vector<Item> items; };

static bool throws(Value* base, Value* draft, int n) {
    try { external_mtp_layer_value(base, draft, n, Type::Array, "test"); }
    catch (const std::runtime_error&) { return true; }
    return false;
}

int main() {
    Value base{Type::Array, {}}, draft{Type::Array, {}};
    for (int i = 0; i < 40; ++i) {
        const std::uint64_t ratio = (i % 4 == 3) ? 4 : 0;
        base.items.push_back({ratio});
        draft.items.push_back({ratio});
    }
    draft.items.push_back({4});
    assert(external_mtp_layer_value(&base, &draft, 40, Type::Array, "ratio") == 4);
    Value recurrent_base{Type::Array, {}}, recurrent_draft{Type::Array, {}};
    for (int i = 0; i < 40; ++i) {
        const std::uint64_t recurrent = (i % 4 == 3) ? 0 : 1;
        recurrent_base.items.push_back({recurrent});
        recurrent_draft.items.push_back({recurrent});
    }
    recurrent_draft.items.push_back({0});
    assert(external_mtp_layer_value(&recurrent_base, &recurrent_draft, 40, Type::Array, "recurrent") == 0);
    draft.items[2].u = 8;
    assert(throws(&base, &draft, 40));
    draft.items[2].u = 0;
    draft.items.pop_back();
    assert(throws(&base, &draft, 40));
    draft.items.push_back({4});
    draft.type = Type::Scalar;
    assert(throws(&base, &draft, 40));
    draft.type = Type::Array;
    assert(throws(nullptr, &draft, 40));
    assert(throws(&base, nullptr, 40));
    assert(throws(&base, &draft, 0));
    return 0;
}
