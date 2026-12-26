#pragma once

#include <string>

namespace math_engine {

struct result {
    bool ok = false;
    std::string text;
};

// Evaluate a math expression or solve an equation.
// angle_unit: "rad" (default) or "deg" - unit for plain-number trig arguments.
// form: "both" (default, exact form plus decimal approximation), "exact" (no decimal approximation),
//       or "decimal" (decimal result only when the expression evaluates to a real number).
// decimal_places: -1 (default significant-digit output) or 0..15 fixed decimal places.
result calculate(const std::string & expression, const std::string & angle_unit,
                 const std::string & form = "both", int decimal_places = -1);

} // namespace math_engine
