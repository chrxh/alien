#pragma once

#include <ranges>
#include <utility>
#include <version>

namespace Views
{
#if defined(__cpp_lib_ranges_enumerate) && __cpp_lib_ranges_enumerate >= 202302L
    inline constexpr auto enumerate = std::views::enumerate;
#else
    struct Enumerate : std::ranges::range_adaptor_closure<Enumerate>
    {
        template <std::ranges::viewable_range Range>
        auto operator()(Range&& range) const
        {
            using Difference = std::ranges::range_difference_t<Range>;
            return std::views::zip(std::views::iota(Difference{0}), std::forward<Range>(range));
        }
    };

    inline constexpr Enumerate enumerate;
#endif
}
