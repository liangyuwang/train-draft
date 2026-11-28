#pragma once
#include "gdn_types.hpp"
#include <cstdint>
#include <type_traits>

namespace gdn {
// Storage only. Arithmetic is deliberately performed through float accessors;
// no BF16 operator overload can introduce an unnoticed intermediate rounding.
struct BFloat16 {
    std::uint16_t bits=0;
    GDN_HD BFloat16() = default;
    GDN_HD BFloat16(float value) {
        union { float f; std::uint32_t u; } word;
        word.f=value;
        if ((word.u&0x7fffffffU)>0x7f800000U) bits=std::uint16_t((word.u>>16)|0x0040U);
        else bits=std::uint16_t((word.u+0x7fffU+((word.u>>16)&1U))>>16);
    }
    GDN_HD operator float() const {
        union { float f; std::uint32_t u; } word;
        word.u=std::uint32_t(bits)<<16; return word.f;
    }
};
static_assert(sizeof(BFloat16)==2,"BF16 storage must be two bytes");
static_assert(std::is_trivially_copyable<BFloat16>::value,"BF16 storage must be trivially copyable");

template<class T,class Storage> struct ReadStorage {
    const Storage* data;
    GDN_HD T operator[](std::size_t i) const { return T(data[i]); }
};
template<class T> GDN_HD inline T bf16_round(T value) { return T(float(BFloat16(float(value)))); }
template<class T,class Storage> GDN_HD inline T projection_operand(T value,bool bf16_dot=false) {
    if constexpr (std::is_same<Storage,BFloat16>::value) return bf16_round(value);
    return bf16_dot?bf16_round(value):value;
}
template<class T> GDN_HD inline T gradient_operand(T value,bool bf16_dot) {
    return bf16_dot?bf16_round(value):value;
}
} // namespace gdn
