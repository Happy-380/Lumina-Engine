#include "math-engine.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace math_engine {
namespace {

struct MathError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

enum class ResultForm { Both, Exact, Decimal };
thread_local ResultForm g_result_form = ResultForm::Both;
thread_local int g_decimal_places = -1;

bool looks_like_zero(std::string s) {
    size_t start = (!s.empty() && (s[0] == '-' || s[0] == '+')) ? 1 : 0;
    for (size_t i = start; i < s.size(); ++i) {
        if (s[i] != '0' && s[i] != '.') {
            return false;
        }
    }
    return true;
}

std::string format_fixed_decimal(long double v, int places) {
    if (!std::isfinite(v)) {
        return "0";
    }
    std::ostringstream os;
    os << std::fixed << std::setprecision(places) << v;
    std::string s = os.str();
    if (!s.empty() && s[0] == '-' && looks_like_zero(s)) {
        s.erase(0, 1);
    }
    return s;
}

std::string format_general_decimal(long double v, int significant) {
    std::ostringstream os;
    os << std::setprecision(significant) << v;
    std::string s = os.str();
    if (!s.empty() && s[0] == '-' && looks_like_zero(s)) {
        s.erase(0, 1);
    }
    return s;
}

// ---------------------------------------------------------------------------
// numbers: exact rational when possible, floating point otherwise
// ---------------------------------------------------------------------------

struct Num {
    bool rat = true;
    long long n = 0;
    long long d = 1;
    long double val = 0;
};

long long iabs(long long x) { return x < 0 ? -x : x; }

long long gcd_ll(long long a, long long b);

Num make_rat(long long n, long long d) {
    if (d == 0) {
        throw MathError("division by zero");
    }
    if (d < 0) {
        n = -n;
        d = -d;
    }
    if (n == 0) {
        return Num{true, 0, 1, 0};
    }
    long long g = gcd_ll(iabs(n), d);
    n /= g;
    d /= g;
    Num r;
    r.rat = true;
    r.n = n;
    r.d = d;
    r.val = (long double) n / (long double) d;
    return r;
}

Num make_float(long double v) {
    if (!std::isfinite(v)) {
        throw MathError("result is not a finite real number");
    }
    Num r;
    r.rat = false;
    r.val = v;
    return r;
}

long double nval(const Num & a) {
    return a.rat ? (long double) a.n / (long double) a.d : a.val;
}

bool is_zero(const Num & a) { return a.rat ? a.n == 0 : a.val == 0; }
bool is_one(const Num & a) { return a.rat ? (a.n == 1 && a.d == 1) : a.val == 1; }
bool is_neg(const Num & a) { return nval(a) < 0; }

bool fits_ll(long long & out, long double v) {
    if (!std::isfinite(v) || v > 9.0e18L || v < -9.0e18L) {
        return false;
    }
    out = (long long) v;
    return true;
}

Num num_add(const Num & a, const Num & b) {
    if (!a.rat || !b.rat) {
        return make_float(nval(a) + nval(b));
    }
    long long g = gcd_ll(a.d, b.d);
    long long ad = a.d / g;
    long long bd = b.d / g;
    long double nn = (long double) a.n * bd + (long double) b.n * ad;
    long double dd = (long double) ad * b.d;
    long long n = 0, d = 0;
    if (!fits_ll(n, nn) || !fits_ll(d, dd)) {
        return make_float(nval(a) + nval(b));
    }
    return make_rat(n, d);
}

Num num_neg(const Num & a) {
    if (a.rat) {
        return Num{true, -a.n, a.d, -a.val};
    }
    return make_float(-a.val);
}

Num num_sub(const Num & a, const Num & b) { return num_add(a, num_neg(b)); }

Num num_mul(const Num & a, const Num & b) {
    if (!a.rat || !b.rat) {
        return make_float(nval(a) * nval(b));
    }
    long long g1 = gcd_ll(iabs(a.n), b.d);
    long long g2 = gcd_ll(iabs(b.n), a.d);
    long double nn = (long double) (a.n / g1) * (b.n / g2);
    long double dd = (long double) (a.d / g2) * (b.d / g1);
    long long n = 0, d = 0;
    if (!fits_ll(n, nn) || !fits_ll(d, dd)) {
        return make_float(nval(a) * nval(b));
    }
    return make_rat(n, d);
}

Num num_inv(const Num & a) {
    if (is_zero(a)) {
        throw MathError("division by zero");
    }
    if (a.rat) {
        long long n = a.d;
        long long d = a.n;
        if (d < 0) {
            n = -n;
            d = -d;
        }
        return make_rat(n, d);
    }
    return make_float(1.0L / a.val);
}

Num num_div(const Num & a, const Num & b) { return num_mul(a, num_inv(b)); }

Num num_abs(const Num & a) { return is_neg(a) ? num_neg(a) : a; }

Num num_pow_int(const Num & a, long long e) {
    if (e == 0) {
        return make_rat(1, 1);
    }
    bool neg = e < 0;
    unsigned long long ue = neg ? (unsigned long long) (-e) : (unsigned long long) e;
    if (!a.rat) {
        long double v = std::pow(a.val, (long double) e);
        return make_float(v);
    }
    if (a.n == 0) {
        if (neg) {
            throw MathError("division by zero");
        }
        return make_rat(0, 1);
    }
    Num r = make_rat(1, 1);
    Num base = a;
    while (ue > 0) {
        if (ue & 1ULL) {
            r = num_mul(r, base);
        }
        ue >>= 1ULL;
        if (ue > 0) {
            base = num_mul(base, base);
        }
    }
    return neg ? num_inv(r) : r;
}

Num rat_sqrt_exact(const Num & a, bool & ok) {
    ok = false;
    if (!a.rat || a.n < 0) {
        return a;
    }
    long long rn = (long long) std::llround(std::sqrt((long double) a.n));
    long long rd = (long long) std::llround(std::sqrt((long double) a.d));
    if (rn * rn == a.n && rd * rd == a.d) {
        ok = true;
        return make_rat(rn, rd);
    }
    return a;
}

Num num_from_approx(long double v) {
    if (!std::isfinite(v)) {
        throw MathError("result is not a finite real number");
    }
    long double av = std::fabs(v);
    if (av < 1e-14L) {
        return make_rat(0, 1);
    }
    long double r = std::round(v);
    if (std::fabs(v - r) <= 1e-12L * (1.0L + av) && std::fabs(r) < 9.0e15L) {
        return make_rat((long long) r, 1);
    }
    // continued fraction approximation
    long long h0 = 0, h1 = 1, k0 = 1, k1 = 0;
    long double x = v;
    for (int i = 0; i < 30; ++i) {
        long double a = std::floor(x);
        long double h2 = a * h1 + h0;
        long double k2 = a * k1 + k0;
        if (k2 > 10000 || std::fabs(h2) > 1e15L) {
            break;
        }
        long long hh = (long long) h2;
        long long kk = (long long) k2;
        if (kk > 0 && std::fabs(v - (long double) hh / kk) <= 1e-12L * (1.0L + av)) {
            return make_rat(hh, kk);
        }
        h0 = h1;
        h1 = hh;
        k0 = k1;
        k1 = kk;
        long double frac = x - a;
        if (std::fabs(frac) < 1e-18L) {
            break;
        }
        x = 1.0L / frac;
    }
    return make_float(v);
}

std::string num_str(const Num & a) {
    if (a.rat) {
        if (a.d == 1) {
            return std::to_string(a.n);
        }
        if (g_result_form == ResultForm::Decimal) {
            if (g_decimal_places >= 0) {
                return format_fixed_decimal(a.val, g_decimal_places);
            }
            return format_general_decimal(a.val, 10);
        }
        return std::to_string(a.n) + "/" + std::to_string(a.d);
    }
    if (g_result_form == ResultForm::Decimal && g_decimal_places >= 0) {
        return format_fixed_decimal(a.val, g_decimal_places);
    }
    return format_general_decimal(a.val, 12);
}

// ---------------------------------------------------------------------------
// expression tree
// ---------------------------------------------------------------------------

struct Expr;
using E = std::shared_ptr<Expr>;

struct Expr {
    enum class Kind { Num, Sym, Add, Mul, Pow, Call };
    Kind kind = Kind::Num;
    Num num;
    std::string name;
    E base;
    E expo;
    std::vector<E> args;
};

E mk_num(const Num & n) {
    E e = std::make_shared<Expr>();
    e->kind = Expr::Kind::Num;
    e->num = n;
    return e;
}

E mk_sym(const std::string & s) {
    E e = std::make_shared<Expr>();
    e->kind = Expr::Kind::Sym;
    e->name = s;
    return e;
}

E mk_add_raw(std::vector<E> args) {
    E e = std::make_shared<Expr>();
    e->kind = Expr::Kind::Add;
    e->args = std::move(args);
    return e;
}

E mk_mul_raw(std::vector<E> args) {
    E e = std::make_shared<Expr>();
    e->kind = Expr::Kind::Mul;
    e->args = std::move(args);
    return e;
}

E mk_pow_raw(const E & b, const E & p) {
    E e = std::make_shared<Expr>();
    e->kind = Expr::Kind::Pow;
    e->base = b;
    e->expo = p;
    return e;
}

E mk_call(const std::string & name, std::vector<E> args) {
    E e = std::make_shared<Expr>();
    e->kind = Expr::Kind::Call;
    e->name = name;
    e->args = std::move(args);
    return e;
}

std::string expr_key(const E & e);

E simplify(const E & e);
E expand(const E & e);
E factor_expr(const E & e);

E norm_add(std::vector<E> terms);
E norm_mul(std::vector<E> factors);

E mk_num_i(long long v) { return mk_num(make_rat(v, 1)); }

E mk_add_raw(std::initializer_list<E> args) {
    return mk_add_raw(std::vector<E>(args));
}

void split_coeff(const E & t, Num & coeff, E & base) {
    coeff = make_rat(1, 1);
    base = nullptr;
    if (t->kind == Expr::Kind::Num) {
        coeff = t->num;
        return;
    }
    if (t->kind == Expr::Kind::Mul && t->args.size() >= 2 && t->args[0]->kind == Expr::Kind::Num) {
        coeff = t->args[0]->num;
        if (t->args.size() == 2) {
            base = t->args[1];
        } else {
            base = mk_mul_raw(std::vector<E>(t->args.begin() + 1, t->args.end()));
        }
        return;
    }
    base = t;
}

std::string expr_key(const E & e) {
    switch (e->kind) {
        case Expr::Kind::Num: {
            if (e->num.rat) {
                return "#" + std::to_string(e->num.n) + "/" + std::to_string(e->num.d);
            }
            char buf[64];
            std::snprintf(buf, sizeof(buf), "#f%a", (double) e->num.val);
            return buf;
        }
        case Expr::Kind::Sym:
            return "$" + e->name;
        case Expr::Kind::Add: {
            std::string s = "+(";
            for (const auto & a : e->args) {
                s += expr_key(a);
                s += ",";
            }
            s += ")";
            return s;
        }
        case Expr::Kind::Mul: {
            std::string s = "*(";
            for (const auto & a : e->args) {
                s += expr_key(a);
                s += ",";
            }
            s += ")";
            return s;
        }
        case Expr::Kind::Pow:
            return "^(" + expr_key(e->base) + "," + expr_key(e->expo) + ")";
        case Expr::Kind::Call: {
            std::string s = "call:" + e->name + "(";
            for (const auto & a : e->args) {
                s += expr_key(a);
                s += ",";
            }
            s += ")";
            return s;
        }
    }
    return "?";
}

// ---------------------------------------------------------------------------
// formatting
// ---------------------------------------------------------------------------

std::string fmt(const E & e);

std::string fmt_wrapped(const E & e) {
    bool wrap = false;
    if (e->kind == Expr::Kind::Add || e->kind == Expr::Kind::Mul) {
        wrap = true;
    }
    if (e->kind == Expr::Kind::Num) {
        if (e->num.rat && e->num.d != 1) {
            wrap = true;
        } else if (!e->num.rat && nval(e->num) < 0) {
            wrap = true;
        }
    }
    if (e->kind == Expr::Kind::Call || e->kind == Expr::Kind::Sym) {
        wrap = false;
    }
    std::string s = fmt(e);
    return wrap ? "(" + s + ")" : s;
}

std::string fmt(const E & e) {
    switch (e->kind) {
        case Expr::Kind::Num:
            return num_str(e->num);
        case Expr::Kind::Sym:
            return e->name;
        case Expr::Kind::Call: {
            std::string s = e->name + "(";
            for (size_t i = 0; i < e->args.size(); ++i) {
                if (i) {
                    s += ", ";
                }
                s += fmt(e->args[i]);
            }
            return s + ")";
        }
        case Expr::Kind::Add: {
            std::string s;
            bool first = true;
            for (const auto & t : e->args) {
                Num coeff;
                E base;
                split_coeff(t, coeff, base);
                bool neg = is_neg(coeff);
                if (!first) {
                    s += neg ? " - " : " + ";
                } else if (neg) {
                    s += "-";
                }
                first = false;
                Num ac = num_abs(coeff);
                if (!base) {
                    s += num_str(ac);
                } else if (is_one(ac)) {
                    s += fmt(base);
                } else {
                    s += fmt_wrapped(mk_num(ac));
                    s += "*";
                    s += fmt_wrapped(base);
                }
            }
            return s.empty() ? "0" : s;
        }
        case Expr::Kind::Mul: {
            std::string s;
            size_t start = 0;
            if (!e->args.empty() && e->args[0]->kind == Expr::Kind::Num) {
                const Num & c = e->args[0]->num;
                if (is_one(c) && e->args.size() > 1) {
                    start = 1;
                } else if (c.rat && c.n == -1 && c.d == 1 && e->args.size() > 1) {
                    s += "-";
                    start = 1;
                }
            }
            for (size_t i = start; i < e->args.size(); ++i) {
                if (i > start) {
                    s += "*";
                }
                s += fmt_wrapped(e->args[i]);
            }
            return s.empty() ? "1" : s;
        }
        case Expr::Kind::Pow: {
            std::string b;
            const E & be = e->base;
            if (be->kind == Expr::Kind::Add || be->kind == Expr::Kind::Mul ||
                (be->kind == Expr::Kind::Num && (is_neg(be->num) || (be->num.rat && be->num.d != 1))) ||
                (be->kind == Expr::Kind::Pow)) {
                b = "(" + fmt(be) + ")";
            } else {
                b = fmt(be);
            }
            std::string p;
            const E & pe = e->expo;
            if (pe->kind == Expr::Kind::Add || pe->kind == Expr::Kind::Mul ||
                (pe->kind == Expr::Kind::Num && (is_neg(pe->num) || (pe->num.rat && pe->num.d != 1)))) {
                p = "(" + fmt(pe) + ")";
            } else {
                p = fmt(pe);
            }
            return b + "^" + p;
        }
    }
    return "?";
}

// ---------------------------------------------------------------------------
// tokenizer
// ---------------------------------------------------------------------------

std::string replace_all(std::string s, const std::string & from, const std::string & to) {
    if (from.empty()) {
        return s;
    }
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string normalize_input(const std::string & in) {
    std::string s = in;
    s = replace_all(s, "\xC3\x97", "*");              // multiplication sign
    s = replace_all(s, "\xC3\xB7", "/");              // division sign
    s = replace_all(s, "\xE2\x88\x92", "-");          // minus sign
    s = replace_all(s, "\xE2\x80\x93", "-");          // en dash
    s = replace_all(s, "\xC2\xB7", "*");              // middle dot
    s = replace_all(s, "\xE2\x8B\x85", "*");          // dot operator
    s = replace_all(s, "\xC3\x97", "*");
    s = replace_all(s, "\xCF\x80", "pi");             // greek small letter pi
    s = replace_all(s, "\xE2\x88\x9A", "sqrt");       // square root sign
    s = replace_all(s, "\xC2\xB2", "^2");             // superscript two
    s = replace_all(s, "\xC2\xB3", "^3");             // superscript three
    s = replace_all(s, "\xC2\xB0", " deg ");          // degree sign
    s = replace_all(s, "\xEF\xBC\x8C", ",");
    s = replace_all(s, "\xEF\xBC\x9B", ";");
    s = replace_all(s, "\xEF\xBC\x88", "(");
    s = replace_all(s, "\xEF\xBC\x89", ")");
    s = replace_all(s, "\xEF\xBC\x9D", "=");
    s = replace_all(s, "\xEF\xBC\x8B", "+");
    s = replace_all(s, "\xEF\xBC\x8D", "-");
    s = replace_all(s, "\xEF\xBC\x8A", "*");
    s = replace_all(s, "\xEF\xBC\x8F", "/");
    return s;
}

bool is_ascii_alpha(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

const std::vector<std::string> & known_functions() {
    static const std::vector<std::string> f = {
        "sin", "cos", "tan", "cot", "sec", "csc",
        "asin", "acos", "atan", "atan2", "arcsin", "arccos", "arctan",
        "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
        "sqrt", "cbrt", "abs", "exp", "ln", "log", "log10", "log2",
        "floor", "ceil", "round", "sign", "fact", "min", "max", "gcd", "lcm",
        "pow", "simplify", "expand", "factor", "solve",
    };
    return f;
}

bool is_function_name(const std::string & s) {
    for (const auto & f : known_functions()) {
        if (f == s) {
            return true;
        }
    }
    return false;
}

const std::vector<std::string> & known_constants() {
    static const std::vector<std::string> c = {"pi", "e", "tau", "deg", "rad", "invdeg", "inf"};
    return c;
}

bool is_constant_name(const std::string & s) {
    for (const auto & f : known_constants()) {
        if (f == s) {
            return true;
        }
    }
    return false;
}

enum class TK { End, Num, Ident, Op };

struct Token {
    TK k = TK::End;
    std::string s;
    Num num;
};

std::vector<Token> tokenize(const std::string & text) {
    std::string s = normalize_input(text);
    std::vector<Token> out;
    size_t i = 0;
    auto is_digit = [](char c) { return c >= '0' && c <= '9'; };
    while (i < s.size()) {
        unsigned char c = (unsigned char) s[i];
        if (std::isspace(c)) {
            ++i;
            continue;
        }
        if (is_digit(s[i]) || (s[i] == '.' && i + 1 < s.size() && is_digit(s[i + 1]))) {
            size_t j = i;
            bool dot = false;
            while (j < s.size() && (is_digit(s[j]) || (s[j] == '.' && !dot))) {
                if (s[j] == '.') {
                    dot = true;
                }
                ++j;
            }
            if (j < s.size() && (s[j] == 'e' || s[j] == 'E')) {
                size_t k = j + 1;
                if (k < s.size() && (s[k] == '+' || s[k] == '-')) {
                    ++k;
                }
                if (k < s.size() && is_digit(s[k])) {
                    while (k < s.size() && is_digit(s[k])) {
                        ++k;
                    }
                    j = k;
                }
            }
            std::string lit = s.substr(i, j - i);
            long double v = std::strtold(lit.c_str(), nullptr);
            long double iv = std::round(v);
            Token t;
            t.k = TK::Num;
            t.s = lit;
            if (std::fabs(v - iv) < 1e-15L && std::fabs(iv) < 9.0e15L) {
                t.num = make_rat((long long) iv, 1);
            } else {
                t.num = make_float(v);
            }
            out.push_back(t);
            i = j;
            continue;
        }
        if (is_ascii_alpha(s[i]) || s[i] == '_' || c >= 0x80) {
            size_t j = i;
            while (j < s.size()) {
                unsigned char d = (unsigned char) s[j];
                if (is_ascii_alpha(s[j]) || s[j] == '_' || is_digit(s[j]) || d >= 0x80) {
                    ++j;
                } else {
                    break;
                }
            }
            std::string word = s.substr(i, j - i);
            std::string lower = word;
            for (auto & ch : lower) {
                if (ch >= 'A' && ch <= 'Z') {
                    ch = (char) (ch - 'A' + 'a');
                }
            }
            if (is_function_name(lower) || is_constant_name(lower) || lower == "lambda") {
                Token t;
                t.k = TK::Ident;
                t.s = lower;
                out.push_back(t);
            } else if (lower.find_first_of("0123456789_") != std::string::npos) {
                Token t;
                t.k = TK::Ident;
                t.s = word;
                out.push_back(t);
            } else {
                // split unknown letter runs into single-letter variables (abc -> a*b*c)
                size_t p = 0;
                while (p < lower.size()) {
                    unsigned char d = (unsigned char) lower[p];
                    size_t len = 1;
                    if (d >= 0x80) {
                        if ((d & 0xE0) == 0xC0) {
                            len = 2;
                        } else if ((d & 0xF0) == 0xE0) {
                            len = 3;
                        } else if ((d & 0xF8) == 0xF0) {
                            len = 4;
                        }
                    }
                    Token t;
                    t.k = TK::Ident;
                    t.s = lower.substr(p, len);
                    out.push_back(t);
                    p += len;
                }
            }
            i = j;
            continue;
        }
        if (s[i] == '*' && i + 1 < s.size() && s[i + 1] == '*') {
            out.push_back(Token{TK::Op, "^", {}});
            i += 2;
            continue;
        }
        const std::string ops = "+-*/^!%(),;={}[]";
        if (ops.find(s[i]) != std::string::npos) {
            out.push_back(Token{TK::Op, std::string(1, s[i]), {}});
            ++i;
            continue;
        }
        throw MathError(std::string("unexpected character: ") + s[i]);
    }
    out.push_back(Token{TK::End, "", {}});
    return out;
}

// ---------------------------------------------------------------------------
// parser
// ---------------------------------------------------------------------------

struct Parser {
    std::vector<Token> t;
    size_t p = 0;

    explicit Parser(std::vector<Token> toks) : t(std::move(toks)) {}

    const Token & peek() const { return t[p]; }
    bool is_op(const char * op) const { return t[p].k == TK::Op && t[p].s == op; }
    void next() {
        if (p + 1 < t.size()) {
            ++p;
        }
    }
    bool accept(const char * op) {
        if (is_op(op)) {
            next();
            return true;
        }
        return false;
    }
    void expect(const char * op) {
        if (!accept(op)) {
            throw MathError(std::string("expected '") + op + "' near '" + t[p].s + "'");
        }
    }

    E parse() {
        E r = parse_expr();
        if (peek().k != TK::End) {
            throw MathError("unexpected token: " + peek().s);
        }
        return r;
    }

    E parse_expr() {
        E left = parse_term();
        while (is_op("+") || is_op("-")) {
            bool minus = is_op("-");
            next();
            E right = parse_term();
            if (minus) {
                right = mk_mul_raw({mk_num_i(-1), right});
            }
            left = mk_add_raw({left, right});
        }
        return left;
    }

    E parse_term() {
        E left = parse_unary();
        while (true) {
            if (is_op("*") || is_op("/")) {
                bool div = is_op("/");
                next();
                E right = parse_unary();
                if (div) {
                    left = mk_mul_raw({left, mk_pow_raw(right, mk_num_i(-1))});
                } else {
                    left = mk_mul_raw({left, right});
                }
                continue;
            }
            if (peek().k == TK::Num || peek().k == TK::Ident || is_op("(") || is_op("[")) {
                E right = parse_unary();
                left = mk_mul_raw({left, right});
                continue;
            }
            break;
        }
        return left;
    }

    E parse_unary() {
        if (accept("+")) {
            return parse_unary();
        }
        if (accept("-")) {
            return mk_mul_raw({mk_num_i(-1), parse_unary()});
        }
        return parse_power();
    }

    E parse_power() {
        E base = parse_postfix();
        if (accept("^")) {
            E exp = parse_unary();
            return mk_pow_raw(base, exp);
        }
        return base;
    }

    E parse_postfix() {
        E e = parse_primary();
        while (true) {
            if (accept("!")) {
                e = mk_call("fact", {e});
                continue;
            }
            if (accept("%")) {
                e = mk_mul_raw({e, mk_num(make_rat(1, 100))});
                continue;
            }
            break;
        }
        return e;
    }

    E parse_primary() {
        const Token & tk = peek();
        if (tk.k == TK::Num) {
            next();
            return mk_num(tk.num);
        }
        if (tk.k == TK::Ident) {
            std::string name = tk.s;
            next();
            if (is_function_name(name)) {
                std::vector<E> args;
                if (is_op("(")) {
                    next();
                    if (!is_op(")")) {
                        while (true) {
                            args.push_back(parse_expr());
                            if (accept(",")) {
                                continue;
                            }
                            break;
                        }
                    }
                    expect(")");
                } else {
                    if (peek().k == TK::End || is_op(")") || is_op(",") || is_op("=")) {
                        throw MathError("missing argument for function " + name);
                    }
                    args.push_back(parse_term());
                }
                if (args.empty()) {
                    throw MathError("missing argument for function " + name);
                }
                if (name == "arcsin") {
                    name = "asin";
                } else if (name == "arccos") {
                    name = "acos";
                } else if (name == "arctan") {
                    name = "atan";
                }
                return mk_call(name, std::move(args));
            }
            return mk_sym(name);
        }
        if (accept("(")) {
            E e = parse_expr();
            expect(")");
            return e;
        }
        if (accept("[")) {
            E e = parse_expr();
            expect("]");
            return e;
        }
        if (tk.k == TK::End) {
            throw MathError("unexpected end of expression");
        }
        throw MathError("unexpected token: " + tk.s);
    }
};

E parse_expression(const std::string & s) {
    Parser parser(tokenize(s));
    return parser.parse();
}

// ---------------------------------------------------------------------------
// numeric evaluation
// ---------------------------------------------------------------------------

long double const_value(const std::string & name, bool & ok) {
    ok = true;
    const long double pi = std::acos(-1.0L);
    if (name == "pi") {
        return pi;
    }
    if (name == "e") {
        return std::exp(1.0L);
    }
    if (name == "tau") {
        return 2.0L * pi;
    }
    if (name == "deg") {
        return pi / 180.0L;
    }
    if (name == "rad") {
        return 1.0L;
    }
    if (name == "invdeg") {
        return 180.0L / pi;
    }
    if (name == "inf") {
        return std::numeric_limits<long double>::infinity();
    }
    ok = false;
    return 0;
}

bool is_numeric_constant(const std::string & name) {
    bool ok = false;
    const_value(name, ok);
    return ok;
}

bool apply_function(const std::string & name, const std::vector<long double> & a, long double & out) {
    const long double pi = std::acos(-1.0L);
    auto need = [&](size_t n) { return a.size() == n; };
    if (name == "sin" && need(1)) { out = std::sin(a[0]); return true; }
    if (name == "cos" && need(1)) { out = std::cos(a[0]); return true; }
    if (name == "tan" && need(1)) { out = std::tan(a[0]); return true; }
    if (name == "cot" && need(1)) { out = 1.0L / std::tan(a[0]); return true; }
    if (name == "sec" && need(1)) { out = 1.0L / std::cos(a[0]); return true; }
    if (name == "csc" && need(1)) { out = 1.0L / std::sin(a[0]); return true; }
    if (name == "asin" && need(1)) { out = std::asin(a[0]); return true; }
    if (name == "acos" && need(1)) { out = std::acos(a[0]); return true; }
    if (name == "atan" && need(1)) { out = std::atan(a[0]); return true; }
    if (name == "atan2" && need(2)) { out = std::atan2(a[0], a[1]); return true; }
    if (name == "sinh" && need(1)) { out = std::sinh(a[0]); return true; }
    if (name == "cosh" && need(1)) { out = std::cosh(a[0]); return true; }
    if (name == "tanh" && need(1)) { out = std::tanh(a[0]); return true; }
    if (name == "asinh" && need(1)) { out = std::asinh(a[0]); return true; }
    if (name == "acosh" && need(1)) { out = std::acosh(a[0]); return true; }
    if (name == "atanh" && need(1)) { out = std::atanh(a[0]); return true; }
    if (name == "sqrt" && need(1)) {
        if (a[0] < 0) {
            return false;
        }
        out = std::sqrt(a[0]);
        return true;
    }
    if (name == "cbrt" && need(1)) { out = std::cbrt(a[0]); return true; }
    if (name == "abs" && need(1)) { out = std::fabs(a[0]); return true; }
    if (name == "exp" && need(1)) { out = std::exp(a[0]); return true; }
    if (name == "ln" && need(1)) {
        if (a[0] <= 0) {
            return false;
        }
        out = std::log(a[0]);
        return true;
    }
    if ((name == "log" || name == "log10") && need(1)) {
        if (a[0] <= 0) {
            return false;
        }
        out = std::log10(a[0]);
        return true;
    }
    if (name == "log2" && need(1)) {
        if (a[0] <= 0) {
            return false;
        }
        out = std::log2(a[0]);
        return true;
    }
    if (name == "log" && need(2)) {
        if (a[0] <= 0 || a[1] <= 0 || a[1] == 1) {
            return false;
        }
        out = std::log(a[0]) / std::log(a[1]);
        return true;
    }
    if (name == "pow" && need(2)) { out = std::pow(a[0], a[1]); return true; }
    if (name == "floor" && need(1)) { out = std::floor(a[0]); return true; }
    if (name == "ceil" && need(1)) { out = std::ceil(a[0]); return true; }
    if (name == "round" && need(1)) { out = std::round(a[0]); return true; }
    if (name == "sign" && need(1)) { out = a[0] > 0 ? 1 : (a[0] < 0 ? -1 : 0); return true; }
    if (name == "fact" && need(1)) {
        long double r = 1;
        long long n = (long long) std::llround(a[0]);
        if (n < 0 || n > 170 || std::fabs(a[0] - (long double) n) > 1e-9L) {
            return false;
        }
        for (long long i = 2; i <= n; ++i) {
            r *= (long double) i;
        }
        out = r;
        return true;
    }
    if (name == "min" && !a.empty()) { out = *std::min_element(a.begin(), a.end()); return true; }
    if (name == "max" && !a.empty()) { out = *std::max_element(a.begin(), a.end()); return true; }
    if ((name == "gcd" || name == "lcm") && a.size() == 2) {
        long long x = (long long) std::llround(a[0]);
        long long y = (long long) std::llround(a[1]);
        x = x < 0 ? -x : x;
        y = y < 0 ? -y : y;
        if (name == "gcd") {
            out = (long double) gcd_ll(x, y);
        } else {
            out = y == 0 ? 0 : (long double) (x / gcd_ll(x, y) * y);
        }
        return true;
    }
    return false;
}

bool eval_to_num(const E & e, const std::map<std::string, long double> & env, long double & out) {
    switch (e->kind) {
        case Expr::Kind::Num:
            out = nval(e->num);
            return true;
        case Expr::Kind::Sym: {
            auto it = env.find(e->name);
            if (it != env.end()) {
                out = it->second;
                return true;
            }
            bool ok = false;
            long double v = const_value(e->name, ok);
            if (ok) {
                out = v;
                return true;
            }
            return false;
        }
        case Expr::Kind::Add: {
            long double s = 0;
            for (const auto & a : e->args) {
                long double v;
                if (!eval_to_num(a, env, v)) {
                    return false;
                }
                s += v;
            }
            out = s;
            return true;
        }
        case Expr::Kind::Mul: {
            long double p = 1;
            for (const auto & a : e->args) {
                long double v;
                if (!eval_to_num(a, env, v)) {
                    return false;
                }
                p *= v;
            }
            out = p;
            return true;
        }
        case Expr::Kind::Pow: {
            long double b, p;
            if (!eval_to_num(e->base, env, b) || !eval_to_num(e->expo, env, p)) {
                return false;
            }
            if (b == 0 && p < 0) {
                return false;
            }
            out = std::pow(b, p);
            return std::isfinite(out);
        }
        case Expr::Kind::Call: {
            std::vector<long double> a;
            for (const auto & x : e->args) {
                long double v;
                if (!eval_to_num(x, env, v)) {
                    return false;
                }
                a.push_back(v);
            }
            return apply_function(e->name, a, out);
        }
    }
    return false;
}

bool contains_symbol(const E & e, const std::string & name) {
    switch (e->kind) {
        case Expr::Kind::Num:
            return false;
        case Expr::Kind::Sym:
            return e->name == name;
        case Expr::Kind::Add:
        case Expr::Kind::Mul:
        case Expr::Kind::Call:
            for (const auto & a : e->args) {
                if (contains_symbol(a, name)) {
                    return true;
                }
            }
            return false;
        case Expr::Kind::Pow:
            return contains_symbol(e->base, name) || contains_symbol(e->expo, name);
    }
    return false;
}

// ---------------------------------------------------------------------------
// simplification
// ---------------------------------------------------------------------------

E simplify(const E & e) {
    switch (e->kind) {
        case Expr::Kind::Num:
        case Expr::Kind::Sym:
            return e;
        case Expr::Kind::Add: {
            std::vector<E> flat;
            for (const auto & a : e->args) {
                E s = simplify(a);
                if (s->kind == Expr::Kind::Add) {
                    flat.insert(flat.end(), s->args.begin(), s->args.end());
                } else {
                    flat.push_back(s);
                }
            }
            return norm_add(std::move(flat));
        }
        case Expr::Kind::Mul: {
            std::vector<E> fs;
            for (const auto & a : e->args) {
                E s = simplify(a);
                if (s->kind == Expr::Kind::Mul) {
                    fs.insert(fs.end(), s->args.begin(), s->args.end());
                } else {
                    fs.push_back(s);
                }
            }
            return norm_mul(std::move(fs));
        }
        case Expr::Kind::Pow: {
            E b = simplify(e->base);
            E x = simplify(e->expo);
            if (b->kind == Expr::Kind::Num && x->kind == Expr::Kind::Num) {
                if (x->num.rat && x->num.d == 1) {
                    return mk_num(num_pow_int(b->num, x->num.n));
                }
                long double bv = nval(b->num);
                long double xv = nval(x->num);
                if (bv < 0) {
                    throw MathError("negative number raised to a fractional power is not real");
                }
                return mk_num(num_from_approx(std::pow(bv, xv)));
            }
            if (x->kind == Expr::Kind::Num) {
                if (is_zero(x->num)) {
                    return mk_num_i(1);
                }
                if (is_one(x->num)) {
                    return b;
                }
            }
            if (b->kind == Expr::Kind::Num) {
                if (is_one(b->num)) {
                    return mk_num_i(1);
                }
                if (is_zero(b->num)) {
                    if (x->kind == Expr::Kind::Num && is_neg(x->num)) {
                        throw MathError("division by zero");
                    }
                    return mk_num_i(0);
                }
            }
            if (b->kind == Expr::Kind::Pow) {
                E inner = b->expo;
                E newexp;
                bool both_int = x->kind == Expr::Kind::Num && x->num.rat && x->num.d == 1 &&
                                inner->kind == Expr::Kind::Num && inner->num.rat && inner->num.d == 1;
                if (both_int) {
                    newexp = mk_num(num_mul(inner->num, x->num));
                } else {
                    newexp = simplify(mk_add_raw({inner, x}));
                }
                return simplify(mk_pow_raw(b->base, newexp));
            }
            bool exp_int = x->kind == Expr::Kind::Num && x->num.rat && x->num.d == 1;
            if (b->kind == Expr::Kind::Mul && exp_int) {
                std::vector<E> fs;
                for (const auto & f : b->args) {
                    fs.push_back(simplify(mk_pow_raw(f, x)));
                }
                return norm_mul(std::move(fs));
            }
            return mk_pow_raw(b, x);
        }
        case Expr::Kind::Call: {
            std::vector<E> a;
            for (const auto & x : e->args) {
                a.push_back(simplify(x));
            }
            const std::string & n = e->name;
            if (n == "simplify" || n == "expand" || n == "factor" || n == "solve") {
                return mk_call(n, std::move(a));
            }
            if (n == "sqrt" && a.size() == 1 && a[0]->kind == Expr::Kind::Num && a[0]->num.rat) {
                if (a[0]->num.n < 0) {
                    throw MathError("square root of a negative number is not real");
                }
                bool ok = false;
                Num r = rat_sqrt_exact(a[0]->num, ok);
                if (ok) {
                    return mk_num(r);
                }
            }
            if (n == "cbrt" && a.size() == 1 && a[0]->kind == Expr::Kind::Num && a[0]->num.rat) {
                long long rn = (long long) std::llround(std::cbrt((long double) a[0]->num.n));
                long long rd = (long long) std::llround(std::cbrt((long double) a[0]->num.d));
                if (rn * rn * rn == a[0]->num.n && rd * rd * rd == a[0]->num.d) {
                    return mk_num(make_rat(rn, rd));
                }
            }
            if ((n == "sqrt" || n == "cbrt") && a.size() == 1 && a[0]->kind == Expr::Kind::Num) {
                return mk_call(n, std::move(a));
            }
            if (n == "fact" && a.size() == 1 && a[0]->kind == Expr::Kind::Num && a[0]->num.rat &&
                a[0]->num.d == 1 && a[0]->num.n >= 0 && a[0]->num.n <= 20) {
                long long r = 1;
                for (long long i = 2; i <= a[0]->num.n; ++i) {
                    r *= i;
                }
                return mk_num(make_rat(r, 1));
            }
            if (n == "exp" && a.size() == 1 && a[0]->kind == Expr::Kind::Num && a[0]->num.rat &&
                a[0]->num.d == 1 && a[0]->num.n >= 1 && a[0]->num.n <= 20) {
                if (a[0]->num.n == 1) {
                    return mk_sym("e");
                }
                return mk_pow_raw(mk_sym("e"), a[0]);
            }
            E call = mk_call(n, a);
            long double v = 0;
            if (eval_to_num(call, {}, v)) {
                if (std::isfinite(v)) {
                    return mk_num(num_from_approx(v));
                }
            }
            return call;
        }
    }
    return e;
}

E norm_add(std::vector<E> terms) {
    std::vector<E> flat;
    for (const auto & t0 : terms) {
        if (t0->kind == Expr::Kind::Add) {
            flat.insert(flat.end(), t0->args.begin(), t0->args.end());
        } else {
            flat.push_back(t0);
        }
    }
    Num csum = make_rat(0, 1);
    std::map<std::string, std::pair<Num, E>> groups;
    for (const auto & t : flat) {
        if (t->kind == Expr::Kind::Num) {
            csum = num_add(csum, t->num);
            continue;
        }
        Num coeff;
        E base;
        split_coeff(t, coeff, base);
        if (!base) {
            csum = num_add(csum, coeff);
            continue;
        }
        std::string k = expr_key(base);
        auto it = groups.find(k);
        if (it == groups.end()) {
            groups.emplace(k, std::make_pair(coeff, base));
        } else {
            it->second.first = num_add(it->second.first, coeff);
        }
    }
    std::vector<E> out;
    if (!is_zero(csum)) {
        out.push_back(mk_num(csum));
    }
    for (auto & kv : groups) {
        if (is_zero(kv.second.first)) {
            continue;
        }
        if (is_one(kv.second.first)) {
            out.push_back(kv.second.second);
        } else {
            out.push_back(mk_mul_raw({mk_num(kv.second.first), kv.second.second}));
        }
    }
    std::sort(out.begin(), out.end(), [](const E & a, const E & b) { return expr_key(a) < expr_key(b); });
    if (out.empty()) {
        return mk_num_i(0);
    }
    if (out.size() == 1) {
        return out[0];
    }
    return mk_add_raw(std::move(out));
}

E norm_mul(std::vector<E> factors) {
    std::vector<E> flat;
    for (const auto & f0 : factors) {
        if (f0->kind == Expr::Kind::Mul) {
            flat.insert(flat.end(), f0->args.begin(), f0->args.end());
        } else {
            flat.push_back(f0);
        }
    }
    Num c = make_rat(1, 1);
    std::map<std::string, std::pair<E, E>> pw;
    for (const auto & f : flat) {
        if (f->kind == Expr::Kind::Num) {
            c = num_mul(c, f->num);
            continue;
        }
        E base;
        E expo;
        if (f->kind == Expr::Kind::Pow) {
            base = f->base;
            expo = f->expo;
        } else {
            base = f;
            expo = mk_num_i(1);
        }
        std::string k = expr_key(base);
        auto it = pw.find(k);
        if (it == pw.end()) {
            pw.emplace(k, std::make_pair(base, expo));
        } else {
            it->second.second = simplify(mk_add_raw({it->second.second, expo}));
        }
    }
    if (is_zero(c)) {
        return mk_num_i(0);
    }
    std::vector<std::pair<std::string, E>> nonnum;
    for (auto & kv : pw) {
        E ex = kv.second.second;
        if (ex->kind == Expr::Kind::Num) {
            if (is_zero(ex->num)) {
                continue;
            }
            if (is_one(ex->num)) {
                nonnum.emplace_back(kv.first, kv.second.first);
                continue;
            }
        }
        nonnum.emplace_back(kv.first, mk_pow_raw(kv.second.first, ex));
    }
    std::sort(nonnum.begin(), nonnum.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
    std::vector<E> out;
    bool omit_one = nonnum.empty() ? false : is_one(c);
    if (!omit_one) {
        out.push_back(mk_num(c));
    }
    for (auto & kv : nonnum) {
        out.push_back(kv.second);
    }
    if (out.empty()) {
        return mk_num_i(1);
    }
    if (out.size() == 1) {
        return out[0];
    }
    return mk_mul_raw(std::move(out));
}

// ---------------------------------------------------------------------------
// expansion
// ---------------------------------------------------------------------------

E expand(const E & e);

E multiply_expanded(const E & a, const E & b) {
    std::vector<E> termsA;
    std::vector<E> termsB;
    if (a->kind == Expr::Kind::Add) {
        termsA = a->args;
    } else {
        termsA.push_back(a);
    }
    if (b->kind == Expr::Kind::Add) {
        termsB = b->args;
    } else {
        termsB.push_back(b);
    }
    std::vector<E> out;
    out.reserve(termsA.size() * termsB.size());
    for (const auto & x : termsA) {
        for (const auto & y : termsB) {
            out.push_back(norm_mul({x, y}));
        }
    }
    return norm_add(std::move(out));
}

E expand(const E & e) {
    switch (e->kind) {
        case Expr::Kind::Num:
        case Expr::Kind::Sym:
            return e;
        case Expr::Kind::Add: {
            std::vector<E> a;
            for (const auto & x : e->args) {
                a.push_back(expand(x));
            }
            return norm_add(std::move(a));
        }
        case Expr::Kind::Call: {
            std::vector<E> a;
            for (const auto & x : e->args) {
                a.push_back(expand(x));
            }
            return simplify(mk_call(e->name, std::move(a)));
        }
        case Expr::Kind::Pow: {
            E b = expand(e->base);
            E x = expand(e->expo);
            if (x->kind == Expr::Kind::Num && x->num.rat && x->num.d == 1) {
                long long n = x->num.n;
                if (n >= 0 && n <= 40) {
                    E r = mk_num_i(1);
                    for (long long i = 0; i < n; ++i) {
                        r = multiply_expanded(r, b);
                    }
                    return r;
                }
            }
            return simplify(mk_pow_raw(b, x));
        }
        case Expr::Kind::Mul: {
            E r = mk_num_i(1);
            for (const auto & x : e->args) {
                r = multiply_expanded(r, expand(x));
            }
            return r;
        }
    }
    return e;
}

// ---------------------------------------------------------------------------
// factoring
// ---------------------------------------------------------------------------

std::map<std::string, std::pair<E, int>> mono_factors(const E & t, Num & coeff) {
    std::map<std::string, std::pair<E, int>> m;
    coeff = make_rat(1, 1);
    std::vector<E> factors;
    if (t->kind == Expr::Kind::Mul) {
        factors = t->args;
    } else {
        factors.push_back(t);
    }
    for (const auto & f : factors) {
        if (f->kind == Expr::Kind::Num) {
            coeff = num_mul(coeff, f->num);
        } else if (f->kind == Expr::Kind::Pow && f->expo->kind == Expr::Kind::Num &&
                   f->expo->num.rat && f->expo->num.d == 1 && f->expo->num.n > 0) {
            std::string k = expr_key(f->base);
            auto it = m.find(k);
            if (it == m.end()) {
                m.emplace(k, std::make_pair(f->base, (int) f->expo->num.n));
            } else {
                it->second.second += (int) f->expo->num.n;
            }
        } else {
            std::string k = expr_key(f);
            auto it = m.find(k);
            if (it == m.end()) {
                m.emplace(k, std::make_pair(f, 1));
            } else {
                it->second.second += 1;
            }
        }
    }
    return m;
}

E build_mono(const Num & coeff, const std::map<std::string, std::pair<E, int>> & m) {
    std::vector<E> fs;
    bool one = is_one(coeff);
    if (!one) {
        fs.push_back(mk_num(coeff));
    }
    for (const auto & kv : m) {
        if (kv.second.second == 1) {
            fs.push_back(kv.second.first);
        } else {
            fs.push_back(mk_pow_raw(kv.second.first, mk_num_i(kv.second.second)));
        }
    }
    if (fs.empty()) {
        return mk_num_i(1);
    }
    if (fs.size() == 1) {
        return fs[0];
    }
    return norm_mul(std::move(fs));
}

long long gcd_ll(long long a, long long b) {
    a = iabs(a);
    b = iabs(b);
    while (b != 0) {
        long long t = a % b;
        a = b;
        b = t;
    }
    return a;
}

long long lcm_ll(long long a, long long b) {
    a = iabs(a);
    b = iabs(b);
    if (a == 0 || b == 0) {
        return 0;
    }
    return a / gcd_ll(a, b) * b;
}

Num gcd_num(const Num & a, const Num & b) {
    if (!a.rat || !b.rat) {
        return make_rat(1, 1);
    }
    long long g = gcd_ll(a.n, b.n);
    long long l = lcm_ll(a.d, b.d);
    return make_rat(g, l);
}

bool is_perfect_square_num(const Num & a, Num & root) {
    if (!a.rat || a.n < 0) {
        return false;
    }
    long long rn = (long long) std::llround(std::sqrt((long double) a.n));
    long long rd = (long long) std::llround(std::sqrt((long double) a.d));
    if (rn * rn == a.n && rd * rd == a.d) {
        root = make_rat(rn, rd);
        return true;
    }
    return false;
}

E sqrt_expr(const E & e) {
    if (e->kind == Expr::Kind::Num) {
        Num r;
        if (is_perfect_square_num(e->num, r)) {
            return mk_num(r);
        }
    }
    if (e->kind == Expr::Kind::Pow && e->expo->kind == Expr::Kind::Num && e->expo->num.rat &&
        e->expo->num.d == 1 && e->expo->num.n % 2 == 0) {
        return mk_pow_raw(e->base, mk_num(make_rat(e->expo->num.n / 2, 1)));
    }
    if (e->kind == Expr::Kind::Mul) {
        std::vector<E> fs;
        for (const auto & f : e->args) {
            if (f->kind == Expr::Kind::Num) {
                Num r;
                if (!is_perfect_square_num(f->num, r)) {
                    return nullptr;
                }
                fs.push_back(mk_num(r));
            } else if (f->kind == Expr::Kind::Pow && f->expo->kind == Expr::Kind::Num && f->expo->num.rat &&
                       f->expo->num.d == 1 && f->expo->num.n % 2 == 0) {
                fs.push_back(mk_pow_raw(f->base, mk_num(make_rat(f->expo->num.n / 2, 1))));
            } else {
                return nullptr;
            }
        }
        return norm_mul(std::move(fs));
    }
    if (e->kind == Expr::Kind::Sym) {
        return mk_pow_raw(e, mk_num(make_rat(1, 2)));
    }
    return nullptr;
}

bool poly_in_var(const E & expanded, const std::string & var, std::vector<Num> & c) {
    c.clear();
    c.push_back(make_rat(0, 1));
    std::vector<E> terms;
    if (expanded->kind == Expr::Kind::Add) {
        terms = expanded->args;
    } else {
        terms.push_back(expanded);
    }
    for (const auto & t : terms) {
        Num coeff = make_rat(1, 1);
        long long power = 0;
        std::vector<E> fs;
        if (t->kind == Expr::Kind::Mul) {
            fs = t->args;
        } else {
            fs.push_back(t);
        }
        for (const auto & f : fs) {
            if (f->kind == Expr::Kind::Num) {
                coeff = num_mul(coeff, f->num);
            } else if (f->kind == Expr::Kind::Sym && f->name == var) {
                power += 1;
            } else if (f->kind == Expr::Kind::Pow && f->base->kind == Expr::Kind::Sym && f->base->name == var &&
                       f->expo->kind == Expr::Kind::Num && f->expo->num.rat && f->expo->num.d == 1 &&
                       f->expo->num.n >= 0) {
                power += f->expo->num.n;
            } else {
                return false;
            }
        }
        if ((size_t) power >= c.size()) {
            c.resize((size_t) power + 1, make_rat(0, 1));
        }
        c[(size_t) power] = num_add(c[(size_t) power], coeff);
    }
    while (c.size() > 1 && is_zero(c.back())) {
        c.pop_back();
    }
    return true;
}

E factor_expr(const E & e) {
    switch (e->kind) {
        case Expr::Kind::Num:
        case Expr::Kind::Sym:
            return e;
        case Expr::Kind::Call: {
            std::vector<E> a;
            for (const auto & x : e->args) {
                a.push_back(factor_expr(x));
            }
            return mk_call(e->name, std::move(a));
        }
        case Expr::Kind::Pow: {
            E b = factor_expr(e->base);
            if (e->expo->kind == Expr::Kind::Num) {
                return mk_pow_raw(b, e->expo);
            }
            return mk_pow_raw(b, e->expo);
        }
        case Expr::Kind::Mul: {
            std::vector<E> fs;
            for (const auto & x : e->args) {
                fs.push_back(factor_expr(x));
            }
            return norm_mul(std::move(fs));
        }
        case Expr::Kind::Add:
            break;
    }
    // Add: work on an expanded copy
    E ex = expand(e);
    if (ex->kind != Expr::Kind::Add) {
        if (ex->kind == Expr::Kind::Num && ex->num.rat && ex->num.d == 1 && iabs(ex->num.n) > 1) {
            return ex;
        }
        return ex;
    }
    const std::vector<E> & terms = ex->args;
    std::vector<Num> coeffs;
    std::vector<std::map<std::string, std::pair<E, int>>> facs;
    for (const auto & t : terms) {
        Num c;
        facs.push_back(mono_factors(t, c));
        coeffs.push_back(c);
    }
    Num g = num_abs(coeffs[0]);
    for (size_t i = 1; i < coeffs.size(); ++i) {
        g = gcd_num(g, coeffs[i]);
    }
    std::map<std::string, std::pair<E, int>> common;
    for (const auto & kv : facs[0]) {
        int mn = kv.second.second;
        bool all = true;
        for (size_t i = 1; i < facs.size(); ++i) {
            auto it = facs[i].find(kv.first);
            if (it == facs[i].end()) {
                all = false;
                break;
            }
            mn = std::min(mn, it->second.second);
        }
        if (all && mn > 0) {
            common.emplace(kv.first, std::make_pair(kv.second.first, mn));
        }
    }
    bool has_common = !common.empty() || !is_one(g);
    if (has_common) {
        std::vector<E> rems;
        for (size_t i = 0; i < terms.size(); ++i) {
            Num c = num_div(coeffs[i], g);
            std::map<std::string, std::pair<E, int>> m = facs[i];
            for (const auto & kv : common) {
                m[kv.first].second -= kv.second.second;
                if (m[kv.first].second == 0) {
                    m.erase(kv.first);
                }
            }
            rems.push_back(build_mono(c, m));
        }
        E inner = norm_add(std::move(rems));
        std::vector<E> cfs;
        if (!is_one(g)) {
            cfs.push_back(mk_num(g));
        }
        for (const auto & kv : common) {
            if (kv.second.second == 1) {
                cfs.push_back(kv.second.first);
            } else {
                cfs.push_back(mk_pow_raw(kv.second.first, mk_num_i(kv.second.second)));
            }
        }
        E factored_inner = factor_expr(inner);
        cfs.push_back(factored_inner);
        return norm_mul(std::move(cfs));
    }
    // difference of squares, two monomial terms
    if (terms.size() == 2) {
        Num c0, c1;
        E base0, base1;
        split_coeff(terms[0], c0, base0);
        split_coeff(terms[1], c1, base1);
        if (base0 && base1) {
            const E & pos = is_neg(c0) ? terms[1] : terms[0];
            const E & neg = is_neg(c0) ? terms[0] : terms[1];
            Num cp, cn;
            E bp = nullptr, bn = nullptr;
            split_coeff(pos, cp, bp);
            split_coeff(neg, cn, bn);
            if (is_neg(cn) && !is_neg(cp)) {
                Num acn = num_abs(cn);
                E A = sqrt_expr(norm_mul({mk_num(cp), bp}));
                E B = sqrt_expr(norm_mul({mk_num(acn), bn}));
                if (A && B) {
                    E f1 = norm_add({A, norm_mul({mk_num_i(-1), B})});
                    E f2 = norm_add({A, B});
                    return norm_mul({factor_expr(f1), factor_expr(f2)});
                }
            }
        }
    }
    // quadratic polynomial in one variable with rational coefficients
    std::set<std::string> vars;
    for (const auto & t : terms) {
        std::vector<E> fs = t->kind == Expr::Kind::Mul ? t->args : std::vector<E>{t};
        for (const auto & f : fs) {
            if (f->kind == Expr::Kind::Sym) {
                vars.insert(f->name);
            } else if (f->kind == Expr::Kind::Pow && f->base->kind == Expr::Kind::Sym) {
                vars.insert(f->base->name);
            }
        }
    }
    if (vars.size() == 1) {
        const std::string var = *vars.begin();
        std::vector<Num> c;
        if (poly_in_var(ex, var, c) && c.size() == 3) {
            Num a = c[2], b = c[1], cc = c[0];
            Num D = num_sub(num_mul(b, b), num_mul(num_mul(make_rat(4, 1), a), cc));
            Num sD;
            if (D.rat && D.n >= 0 && is_perfect_square_num(D, sD)) {
                Num r1 = num_div(num_add(num_neg(b), sD), num_mul(make_rat(2, 1), a));
                Num r2 = num_div(num_sub(num_neg(b), sD), num_mul(make_rat(2, 1), a));
                E x = mk_sym(var);
                E f1 = norm_add({norm_mul({mk_num(a), x}), mk_num(num_neg(num_mul(a, r1)))});
                E f2 = norm_add({x, mk_num(num_neg(r2))});
                return norm_mul({f1, f2});
            }
        }
    }
    return ex;
}

// ---------------------------------------------------------------------------
// equation solving
// ---------------------------------------------------------------------------

thread_local bool g_deg_mode = false;

E apply_degree_mode(const E & e) {
    switch (e->kind) {
        case Expr::Kind::Num:
        case Expr::Kind::Sym:
            return e;
        case Expr::Kind::Pow:
            return mk_pow_raw(apply_degree_mode(e->base), apply_degree_mode(e->expo));
        case Expr::Kind::Add:
        case Expr::Kind::Mul: {
            std::vector<E> a;
            for (const auto & x : e->args) {
                a.push_back(apply_degree_mode(x));
            }
            return e->kind == Expr::Kind::Add ? mk_add_raw(std::move(a)) : mk_mul_raw(std::move(a));
        }
        case Expr::Kind::Call: {
            std::vector<E> a;
            for (const auto & x : e->args) {
                a.push_back(apply_degree_mode(x));
            }
            static const std::set<std::string> direct = {"sin", "cos", "tan", "cot", "sec", "csc"};
            static const std::set<std::string> inverse = {"asin", "acos", "atan"};
            if (g_deg_mode && direct.count(e->name) && a.size() == 1 && !contains_symbol(a[0], "deg") &&
                !contains_symbol(a[0], "rad")) {
                a[0] = mk_mul_raw({a[0], mk_sym("deg")});
            }
            if (inverse.count(e->name) && g_deg_mode) {
                return mk_mul_raw({mk_call(e->name, std::move(a)), mk_sym("invdeg")});
            }
            return mk_call(e->name, std::move(a));
        }
    }
    return e;
}

void collect_symbols(const E & e, std::set<std::string> & out) {
    switch (e->kind) {
        case Expr::Kind::Num:
            break;
        case Expr::Kind::Sym:
            if (!is_numeric_constant(e->name)) {
                out.insert(e->name);
            }
            break;
        case Expr::Kind::Add:
        case Expr::Kind::Mul:
        case Expr::Kind::Call:
            for (const auto & a : e->args) {
                collect_symbols(a, out);
            }
            break;
        case Expr::Kind::Pow:
            collect_symbols(e->base, out);
            collect_symbols(e->expo, out);
            break;
    }
}

std::string trim(const std::string & s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && std::isspace((unsigned char) s[a])) {
        ++a;
    }
    while (b > a && std::isspace((unsigned char) s[b - 1])) {
        --b;
    }
    return s.substr(a, b - a);
}

std::vector<std::string> split_top_level(const std::string & s, const std::string & seps) {
    std::vector<std::string> parts;
    std::string cur;
    int depth = 0;
    for (char c : s) {
        if (c == '(' || c == '[' || c == '{') {
            ++depth;
        } else if (c == ')' || c == ']' || c == '}') {
            --depth;
        }
        if (depth == 0 && seps.find(c) != std::string::npos) {
            parts.push_back(trim(cur));
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    parts.push_back(trim(cur));
    std::vector<std::string> out;
    for (const auto & p : parts) {
        if (!p.empty()) {
            out.push_back(p);
        }
    }
    return out;
}

void parse_equation_parts(const std::string & raw, E & lhs, E & rhs) {
    std::string s = trim(raw);
    if (s.empty()) {
        throw MathError("empty equation");
    }
    int depth = 0;
    size_t pos = std::string::npos;
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (c == '(' || c == '[' || c == '{') {
            ++depth;
        } else if (c == ')' || c == ']' || c == '}') {
            --depth;
        } else if (c == '=' && depth == 0) {
            if (pos != std::string::npos) {
                throw MathError("an equation may contain only one '='");
            }
            pos = i;
        }
    }
    if (pos == std::string::npos) {
        lhs = parse_expression(s);
        rhs = mk_num_i(0);
    } else {
        lhs = parse_expression(s.substr(0, pos));
        rhs = parse_expression(s.substr(pos + 1));
    }
}

struct Root {
    bool has_expr = false;
    bool complex = false;
    bool numerical = false;
    E expr;
    long double re = 0;
    long double im = 0;
    std::string complex_text;
};

struct UniResult {
    bool all_reals = false;
    bool numeric_used = false;
    std::vector<Root> roots;
};

long double root_approx(const Root & r, bool & ok) {
    ok = true;
    if (r.complex) {
        ok = false;
        return r.re;
    }
    if (r.has_expr) {
        long double v = 0;
        if (eval_to_num(r.expr, {}, v)) {
            return v;
        }
    }
    ok = false;
    return r.re;
}

bool same_root_value(const Root & a, const Root & b) {
    if (a.complex != b.complex) {
        return false;
    }
    if (a.complex) {
        return std::fabs(a.re - b.re) <= 1e-9L * (1.0L + std::fabs(a.re) + std::fabs(b.re)) &&
               std::fabs(a.im - b.im) <= 1e-9L * (1.0L + std::fabs(a.im) + std::fabs(b.im));
    }
    bool ok1 = false;
    bool ok2 = false;
    long double x = root_approx(a, ok1);
    long double y = root_approx(b, ok2);
    if (!ok1 || !ok2) {
        return false;
    }
    return std::fabs(x - y) <= 1e-9L * (1.0L + std::fabs(x) + std::fabs(y));
}

void append_real_root(UniResult & res, const E & expr, bool numerical) {
    Root r;
    r.has_expr = true;
    r.expr = expr;
    r.numerical = numerical;
    long double v = 0;
    if (!eval_to_num(expr, {}, v) || !std::isfinite(v)) {
        return;
    }
    r.re = v;
    for (const auto & old : res.roots) {
        if (same_root_value(old, r)) {
            return;
        }
    }
    res.roots.push_back(r);
}

void append_exact_root(UniResult & res, const Num & v) {
    append_real_root(res, mk_num(v), false);
}

std::string fmt_long_double(long double v) {
    if (g_decimal_places >= 0) {
        return format_fixed_decimal(v, g_decimal_places);
    }
    return format_general_decimal(v, 12);
}

void add_quadratic_roots(const Num & a, const Num & b, const Num & c, UniResult & res) {
    Num D = num_sub(num_mul(b, b), num_mul(num_mul(make_rat(4, 1), a), c));
    long double dv = nval(D);
    Num twoa = num_mul(make_rat(2, 1), a);
    if (std::fabs(dv) <= 1e-18L) {
        append_exact_root(res, num_div(num_neg(b), twoa));
        return;
    }
    if (dv > 0) {
        E sq;
        Num sroot;
        if (is_perfect_square_num(D, sroot)) {
            sq = mk_num(sroot);
        } else {
            sq = mk_call("sqrt", {mk_num(D)});
        }
        E negb = mk_num(num_neg(b));
        E n1 = norm_add({negb, sq});
        E n2 = norm_add({negb, norm_mul({mk_num(make_rat(-1, 1)), sq})});
        E r1 = norm_mul({n1, mk_num(num_inv(twoa))});
        E r2 = norm_mul({n2, mk_num(num_inv(twoa))});
        append_real_root(res, r1, false);
        append_real_root(res, r2, false);
        return;
    }
    Num negD = num_neg(D);
    E imAbs;
    Num sroot;
    if (is_perfect_square_num(negD, sroot)) {
        imAbs = mk_num(sroot);
    } else {
        imAbs = mk_call("sqrt", {mk_num(negD)});
    }
    E imExpr = norm_mul({imAbs, mk_num(num_inv(num_abs(twoa)))});
    Num reNum = num_div(num_neg(b), twoa);
    long double imv = 0;
    if (!eval_to_num(imExpr, {}, imv)) {
        imv = std::sqrt(nval(negD)) / std::fabs(nval(twoa));
    }
    Root rp;
    rp.complex = true;
    rp.re = nval(reNum);
    rp.im = imv;
    rp.complex_text = num_str(reNum) + " + " + fmt(imExpr) + "i";
    Root rm = rp;
    rm.im = -imv;
    rm.complex_text = num_str(reNum) + " - " + fmt(imExpr) + "i";
    res.roots.push_back(rp);
    res.roots.push_back(rm);
}

std::vector<long long> positive_divisors(long long n) {
    n = iabs(n);
    std::vector<long long> d;
    if (n == 0) {
        return d;
    }
    for (long long i = 1; i <= n && i <= 100000; ++i) {
        if (n % i == 0) {
            d.push_back(i);
        }
    }
    return d;
}

bool find_rational_root(const std::vector<Num> & c, Num & root) {
    if (c.size() < 2) {
        return false;
    }
    long long L = 1;
    for (const auto & ci : c) {
        if (!ci.rat) {
            return false;
        }
        long long g = gcd_ll(L, ci.d);
        long long q = ci.d / g;
        if (L > 4000000000000000000LL / q) {
            return false;
        }
        L *= q;
    }
    std::vector<long long> a(c.size());
    for (size_t i = 0; i < c.size(); ++i) {
        long double v = (long double) c[i].n * (long double) L / (long double) c[i].d;
        if (std::fabs(v) > 9.0e18L) {
            return false;
        }
        a[i] = (long long) std::llround(v);
    }
    if (a[0] == 0) {
        root = make_rat(0, 1);
        return true;
    }
    std::vector<long long> ps = positive_divisors(a[0]);
    std::vector<long long> qs = positive_divisors(a.back());
    long long checks = 0;
    for (long long p : ps) {
        for (long long q : qs) {
            for (int sgn = 1; sgn >= -1; sgn -= 2) {
                if (++checks > 200000) {
                    return false;
                }
                Num cand = make_rat(sgn * p, q);
                Num v = make_rat(a.back(), 1);
                for (int i = (int) a.size() - 2; i >= 0; --i) {
                    v = num_add(num_mul(v, cand), make_rat(a[i], 1));
                }
                if (is_zero(v)) {
                    root = cand;
                    return true;
                }
            }
        }
    }
    return false;
}

std::vector<Num> poly_divide_by_root(const std::vector<Num> & c, const Num & r) {
    int d = (int) c.size() - 1;
    std::vector<Num> q((size_t) d, make_rat(0, 1));
    q[(size_t) d - 1] = c[(size_t) d];
    for (int i = d - 1; i >= 1; --i) {
        q[(size_t) i - 1] = num_add(c[(size_t) i], num_mul(r, q[(size_t) i]));
    }
    return q;
}

E build_poly_expr(const std::vector<Num> & c, const std::string & var) {
    std::vector<E> terms;
    E x = mk_sym(var);
    for (size_t i = 0; i < c.size(); ++i) {
        if (is_zero(c[i])) {
            continue;
        }
        if (i == 0) {
            terms.push_back(mk_num(c[i]));
        } else if (i == 1) {
            terms.push_back(norm_mul({mk_num(c[i]), x}));
        } else {
            terms.push_back(norm_mul({mk_num(c[i]), mk_pow_raw(x, mk_num_i((long long) i))}));
        }
    }
    if (terms.empty()) {
        return mk_num_i(0);
    }
    return norm_add(std::move(terms));
}

std::vector<long double> numeric_real_roots(const E & f, const std::string & var) {
    struct Eval {
        const E & f;
        const std::string & var;
        bool operator()(long double x, long double & v) const {
            std::map<std::string, long double> env;
            env[var] = x;
            return eval_to_num(f, env, v);
        }
    } ev{f, var};
    std::vector<long double> roots;
    auto add = [&](long double r) {
        if (!std::isfinite(r)) {
            return;
        }
        for (long double old : roots) {
            if (std::fabs(old - r) <= 1e-6L * (1.0L + std::fabs(old) + std::fabs(r))) {
                return;
            }
        }
        roots.push_back(r);
    };
    const long double lo = -50.0L;
    const long double hi = 50.0L;
    const int N = 40000;
    long double x0 = lo;
    long double f0 = 0;
    bool ok0 = ev(x0, f0);
    for (int i = 1; i <= N; ++i) {
        long double x1 = lo + (hi - lo) * (long double) i / (long double) N;
        long double f1 = 0;
        bool ok1 = ev(x1, f1);
        if (ok1) {
            if (std::fabs(f1) < 1e-9L) {
                add(x1);
            }
            if (ok0 && ((f0 < 0 && f1 > 0) || (f0 > 0 && f1 < 0))) {
                long double a = x0;
                long double b = x1;
                long double fa = f0;
                for (int it = 0; it < 100; ++it) {
                    long double m = (a + b) / 2.0L;
                    long double fm = 0;
                    if (!ev(m, fm)) {
                        break;
                    }
                    if ((fa < 0) == (fm < 0)) {
                        a = m;
                        fa = fm;
                    } else {
                        b = m;
                    }
                }
                long double r = (a + b) / 2.0L;
                long double fr = 0;
                if (ev(r, fr) && std::fabs(fr) < 1e-4L) {
                    add(r);
                }
            }
        }
        x0 = x1;
        f0 = f1;
        ok0 = ok1;
    }
    std::sort(roots.begin(), roots.end());
    return roots;
}

void solve_poly(std::vector<Num> c, const std::string & var, UniResult & res) {
    while (c.size() > 1 && is_zero(c.back())) {
        c.pop_back();
    }
    int deg = (int) c.size() - 1;
    if (deg <= 0) {
        if (is_zero(c[0])) {
            res.all_reals = true;
        }
        return;
    }
    while (deg > 2) {
        Num r;
        if (!find_rational_root(c, r)) {
            break;
        }
        append_exact_root(res, r);
        c = poly_divide_by_root(c, r);
        deg -= 1;
    }
    if (deg == 2) {
        add_quadratic_roots(c[2], c[1], c[0], res);
    } else if (deg == 1) {
        append_exact_root(res, num_div(num_neg(c[0]), c[1]));
    } else if (deg > 2) {
        E f = build_poly_expr(c, var);
        res.numeric_used = true;
        for (long double x : numeric_real_roots(f, var)) {
            append_real_root(res, mk_num(make_float(x)), true);
        }
    }
}

std::string fmt_approx(long double v) {
    if (g_decimal_places >= 0) {
        return format_fixed_decimal(v, g_decimal_places);
    }
    return format_general_decimal(v, 10);
}

std::string format_univariate(const std::string & var, const UniResult & res) {
    std::string out;
    if (res.all_reals) {
        return "恒等式：对所有实数 " + var + " 都成立（解集为全体实数）。";
    }
    if (res.roots.empty()) {
        if (res.numeric_used) {
            return "在实数范围内未找到解（数值求解区间为 [-50, 50]，可能存在区间外的解）。";
        }
        return "此方程没有实数解。";
    }
    out = "解为：";
    for (size_t i = 0; i < res.roots.size(); ++i) {
        const Root & r = res.roots[i];
        if (i) {
            out += "；";
        }
        if (r.complex) {
            out += var + " = " + r.complex_text;
        } else if (r.numerical) {
            long double v = 0;
            eval_to_num(r.expr, {}, v);
            out += var + " ≈ " + fmt_long_double(v);
        } else {
            long double v = 0;
            bool canEval = eval_to_num(r.expr, {}, v) && std::isfinite(v);
            if (g_result_form == ResultForm::Decimal && canEval) {
                out += var + " ≈ " + fmt_approx(v);
            } else {
                out += var + " = " + fmt(r.expr);
                bool need_approx = false;
                if (r.expr->kind != Expr::Kind::Num) {
                    need_approx = true;
                } else if (r.expr->num.rat && r.expr->num.d != 1) {
                    need_approx = true;
                }
                if (g_result_form == ResultForm::Both && need_approx && canEval) {
                    out += " ≈ " + fmt_approx(v);
                }
            }
        }
    }
    if (res.numeric_used) {
        out += "（部分解为数值近似，区间 [-50, 50]）";
    }
    return out + "。";
}

std::string affine_text(const Num & c0, const std::vector<std::pair<Num, std::string>> & terms) {
    std::string s;
    if (!is_zero(c0)) {
        s = num_str(c0);
    }
    for (const auto & t : terms) {
        if (is_zero(t.first)) {
            continue;
        }
        bool neg = is_neg(t.first);
        Num mag = num_abs(t.first);
        std::string body = is_one(mag) ? t.second : num_str(mag) + "*" + t.second;
        if (s.empty()) {
            s = (neg ? "-" : "") + body;
        } else {
            s += (neg ? " - " : " + ") + body;
        }
    }
    if (s.empty()) {
        return "0";
    }
    return s;
}

bool linear_coeffs(const E & expanded, const std::vector<std::string> & vars, std::vector<Num> & a, Num & rhs) {
    int n = (int) vars.size();
    a.assign((size_t) n, make_rat(0, 1));
    Num constant = make_rat(0, 1);
    std::vector<E> terms;
    if (expanded->kind == Expr::Kind::Add) {
        terms = expanded->args;
    } else {
        terms.push_back(expanded);
    }
    for (const auto & t : terms) {
        Num coeff = make_rat(1, 1);
        int vi = -1;
        std::vector<E> fs;
        if (t->kind == Expr::Kind::Mul) {
            fs = t->args;
        } else {
            fs.push_back(t);
        }
        for (const auto & f : fs) {
            if (f->kind == Expr::Kind::Num) {
                coeff = num_mul(coeff, f->num);
                continue;
            }
            int idx = -1;
            if (f->kind == Expr::Kind::Sym) {
                for (int i = 0; i < n; ++i) {
                    if (vars[(size_t) i] == f->name) {
                        idx = i;
                        break;
                    }
                }
            } else if (f->kind == Expr::Kind::Pow && f->expo->kind == Expr::Kind::Num &&
                       is_one(f->expo->num) && f->base->kind == Expr::Kind::Sym) {
                for (int i = 0; i < n; ++i) {
                    if (vars[(size_t) i] == f->base->name) {
                        idx = i;
                        break;
                    }
                }
            }
            if (idx < 0 || vi >= 0) {
                return false;
            }
            vi = idx;
        }
        if (vi < 0) {
            constant = num_add(constant, coeff);
        } else {
            a[(size_t) vi] = num_add(a[(size_t) vi], coeff);
        }
    }
    rhs = num_neg(constant);
    return true;
}

std::string solve_linear_system_text(std::vector<std::vector<Num>> M, const std::vector<std::string> & vars) {
    int m = (int) M.size();
    int n = (int) vars.size();
    std::vector<int> where((size_t) n, -1);
    int row = 0;
    for (int col = 0; col < n && row < m; ++col) {
        int sel = -1;
        for (int i = row; i < m; ++i) {
            if (!is_zero(M[(size_t) i][(size_t) col])) {
                sel = i;
                break;
            }
        }
        if (sel < 0) {
            continue;
        }
        std::swap(M[(size_t) sel], M[(size_t) row]);
        Num piv = M[(size_t) row][(size_t) col];
        for (int j = col; j <= n; ++j) {
            M[(size_t) row][(size_t) j] = num_div(M[(size_t) row][(size_t) j], piv);
        }
        for (int i = 0; i < m; ++i) {
            if (i == row || is_zero(M[(size_t) i][(size_t) col])) {
                continue;
            }
            Num f = M[(size_t) i][(size_t) col];
            for (int j = col; j <= n; ++j) {
                M[(size_t) i][(size_t) j] = num_sub(M[(size_t) i][(size_t) j],
                                                     num_mul(f, M[(size_t) row][(size_t) j]));
            }
        }
        where[(size_t) col] = row;
        ++row;
    }
    for (int i = 0; i < m; ++i) {
        bool any = false;
        for (int j = 0; j < n; ++j) {
            if (!is_zero(M[(size_t) i][(size_t) j])) {
                any = true;
                break;
            }
        }
        if (!any && !is_zero(M[(size_t) i][(size_t) n])) {
            return "方程组无解（方程之间相互矛盾）。";
        }
    }
    std::vector<int> freeCols;
    for (int col = 0; col < n; ++col) {
        if (where[(size_t) col] < 0) {
            freeCols.push_back(col);
        }
    }
    if (freeCols.empty()) {
        std::string out = "唯一解：";
        for (int col = 0; col < n; ++col) {
            if (col) {
                out += "，";
            }
            out += vars[(size_t) col] + " = " + num_str(M[(size_t) where[(size_t) col]][(size_t) n]);
        }
        return out + "。";
    }
    std::vector<std::string> tnames;
    for (size_t j = 0; j < freeCols.size(); ++j) {
        tnames.push_back("t" + std::to_string(j + 1));
    }
    std::string out = "有无穷多组解：";
    for (int col = 0; col < n; ++col) {
        if (col) {
            out += "，";
        }
        std::vector<std::pair<Num, std::string>> terms;
        if (where[(size_t) col] < 0) {
            for (size_t j = 0; j < freeCols.size(); ++j) {
                if (freeCols[j] == col) {
                    out += vars[(size_t) col] + " = " + tnames[j];
                    break;
                }
            }
            continue;
        }
        int r = where[(size_t) col];
        for (size_t j = 0; j < freeCols.size(); ++j) {
            Num c = num_neg(M[(size_t) r][(size_t) freeCols[j]]);
            terms.push_back({c, tnames[j]});
        }
        out += vars[(size_t) col] + " = " + affine_text(M[(size_t) r][(size_t) n], terms);
    }
    out += "，其中 ";
    for (size_t j = 0; j < tnames.size(); ++j) {
        if (j) {
            out += "、";
        }
        out += tnames[j];
    }
    out += " 为任意实数。";
    return out;
}

E substitute_expr(const E & e, const std::string & name, const E & repl) {
    switch (e->kind) {
        case Expr::Kind::Num:
            return e;
        case Expr::Kind::Sym:
            return e->name == name ? repl : e;
        case Expr::Kind::Add:
        case Expr::Kind::Mul: {
            std::vector<E> a;
            for (const auto & x : e->args) {
                a.push_back(substitute_expr(x, name, repl));
            }
            return e->kind == Expr::Kind::Add ? mk_add_raw(std::move(a)) : mk_mul_raw(std::move(a));
        }
        case Expr::Kind::Pow:
            return mk_pow_raw(substitute_expr(e->base, name, repl), substitute_expr(e->expo, name, repl));
        case Expr::Kind::Call: {
            std::vector<E> a;
            for (const auto & x : e->args) {
                a.push_back(substitute_expr(x, name, repl));
            }
            return mk_call(e->name, std::move(a));
        }
    }
    return e;
}

E moved_equation(const std::string & raw) {
    E l;
    E r;
    parse_equation_parts(raw, l, r);
    l = apply_degree_mode(l);
    r = apply_degree_mode(r);
    E sum = mk_add_raw({l, mk_mul_raw({mk_num_i(-1), r})});
    return expand(simplify(sum));
}

bool contains_nonconstant_symbols(const E & e) {
    std::set<std::string> syms;
    collect_symbols(e, syms);
    return !syms.empty();
}

bool try_symbolic_linear(const E & eq, const std::string & var, std::string & text) {
    E B = simplify(substitute_expr(eq, var, mk_num_i(0)));
    E E1 = simplify(substitute_expr(eq, var, mk_num_i(1)));
    if (contains_symbol(B, var) || contains_symbol(E1, var)) {
        return false;
    }
    E A = simplify(mk_add_raw({E1, mk_mul_raw({mk_num_i(-1), B})}));
    E rebuilt = simplify(expand(mk_add_raw({mk_mul_raw({A, mk_sym(var)}), B})));
    E diff = simplify(expand(mk_add_raw({eq, mk_mul_raw({mk_num_i(-1), rebuilt})})));
    if (!(diff->kind == Expr::Kind::Num && is_zero(diff->num))) {
        return false;
    }
    if (A->kind == Expr::Kind::Num && is_zero(A->num)) {
        if (B->kind == Expr::Kind::Num && is_zero(B->num)) {
            text = "方程是恒等式：对任意实数都成立。";
        } else {
            text = "方程无解（化简后为矛盾等式）。";
        }
        return true;
    }
    E sol = simplify(expand(norm_mul({mk_num_i(-1), B, mk_pow_raw(A, mk_num_i(-1))})));
    if (contains_symbol(sol, var)) {
        return false;
    }
    long double solValue = 0;
    bool solNumeric = eval_to_num(sol, {}, solValue) && std::isfinite(solValue);
    if (g_result_form == ResultForm::Decimal && solNumeric) {
        text = "解为：" + var + " ≈ " + fmt_approx(solValue);
        return true;
    }
    text = "解为：" + var + " = " + fmt(sol);
    if (g_result_form == ResultForm::Both && sol->kind == Expr::Kind::Num && sol->num.rat && sol->num.d != 1) {
        text += " ≈ " + fmt_approx(nval(sol->num));
    }
    return true;
}

std::string solve_single_expanded(const E & eq, const std::string & var) {
    UniResult res;
    std::vector<Num> c;
    bool ispoly = poly_in_var(eq, var, c);
    if (ispoly) {
        solve_poly(c, var, res);
    } else {
        std::string text;
        if (try_symbolic_linear(eq, var, text)) {
            return text;
        }
        std::set<std::string> freeSyms;
        collect_symbols(eq, freeSyms);
        freeSyms.erase(var);
        if (!freeSyms.empty()) {
            std::string names;
            for (const auto & s : freeSyms) {
                if (!names.empty()) {
                    names += ", ";
                }
                names += s;
            }
            throw MathError("方程含符号参数（" + names + "），当前只支持数值系数方程和线性符号方程；请先代入参数值。");
        }
        res.numeric_used = true;
        for (long double x : numeric_real_roots(eq, var)) {
            append_real_root(res, mk_num(make_float(x)), true);
        }
    }
    return format_univariate(var, res);
}

bool try_substitution(const E & e0, const E & e1, const std::string & v, const std::string & u,
                      std::string & text) {
    E B = simplify(substitute_expr(e0, v, mk_num_i(0)));
    E E1 = simplify(substitute_expr(e0, v, mk_num_i(1)));
    E A = simplify(mk_add_raw({E1, mk_mul_raw({mk_num_i(-1), B})}));
    if (contains_symbol(A, v) || contains_symbol(B, v)) {
        return false;
    }
    if (A->kind == Expr::Kind::Num && is_zero(A->num)) {
        return false;
    }
    E vExpr = simplify(norm_mul({mk_num_i(-1), B, mk_pow_raw(A, mk_num_i(-1))}));
    E other = substitute_expr(e1, v, vExpr);
    other = expand(simplify(other));
    if (contains_symbol(other, v)) {
        return false;
    }
    UniResult res;
    std::vector<Num> c;
    if (poly_in_var(other, u, c)) {
        solve_poly(c, u, res);
    } else {
        res.numeric_used = true;
        for (long double x : numeric_real_roots(other, u)) {
            append_real_root(res, mk_num(make_float(x)), true);
        }
    }
    std::vector<Root> reals;
    for (const auto & r : res.roots) {
        if (!r.complex) {
            reals.push_back(r);
        }
    }
    if (reals.empty()) {
        if (res.all_reals) {
            text = "方程组没有孤立的实数解（化简后为恒等关系）。";
        } else {
            text = "方程组无实数解。";
        }
        return true;
    }
    std::string out = "解为：";
    bool first = true;
    for (const auto & r : reals) {
        bool okv = false;
        long double uv = root_approx(r, okv);
        if (!okv) {
            continue;
        }
        std::map<std::string, long double> env;
        env[u] = uv;
        long double vv = 0;
        if (!eval_to_num(vExpr, env, vv) || !std::isfinite(vv)) {
            continue;
        }
        env[v] = vv;
        bool valid = true;
        for (const E * orig : {&e0, &e1}) {
            long double val = 0;
            if (!eval_to_num(*orig, env, val) || std::fabs(val) > 1e-4L) {
                valid = false;
                break;
            }
        }
        if (!valid) {
            continue;
        }
        std::string us;
        if (r.numerical) {
            us = "≈ " + fmt_long_double(uv);
        } else if (g_result_form == ResultForm::Decimal) {
            us = "≈ " + fmt_approx(uv);
        } else {
            us = "= " + fmt(r.expr);
            if (g_result_form == ResultForm::Both &&
                (r.expr->kind != Expr::Kind::Num || (r.expr->num.rat && r.expr->num.d != 1))) {
                us += " ≈ " + fmt_approx(uv);
            }
        }
        E vsub = simplify(substitute_expr(vExpr, u, r.expr));
        std::string vs;
        if (g_result_form == ResultForm::Decimal && vsub->kind != Expr::Kind::Num) {
            vs = "≈ " + fmt_approx(vv);
        } else if (vsub->kind == Expr::Kind::Num) {
            vs = "= " + num_str(vsub->num);
            if (g_result_form == ResultForm::Both && vsub->num.rat && vsub->num.d != 1) {
                vs += " ≈ " + fmt_approx(vv);
            }
        } else {
            vs = "= " + fmt(vsub);
            if (g_result_form == ResultForm::Both) {
                vs += " ≈ " + fmt_approx(vv);
            }
        }
        if (!first) {
            out += "；";
        }
        first = false;
        out += u + " " + us + ", " + v + " " + vs;
    }
    if (first) {
        text = "方程组无实数解（候选解未通过原方程检验）。";
    } else {
        text = out + "。";
    }
    return true;
}

std::string solve_equations(std::vector<std::string> eqStrs, std::vector<std::string> vars) {
    std::vector<E> eqs;
    for (const auto & s : eqStrs) {
        eqs.push_back(moved_equation(s));
    }
    if (eqs.empty()) {
        throw MathError("未提供方程");
    }
    if (vars.empty()) {
        std::set<std::string> syms;
        for (const auto & e : eqs) {
            collect_symbols(e, syms);
        }
        vars.assign(syms.begin(), syms.end());
    } else {
        for (const auto & v : vars) {
            bool found = false;
            for (const auto & e : eqs) {
                if (contains_symbol(e, v)) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                throw MathError("方程中没有出现变量 \"" + v + "\"");
            }
        }
    }
    if (vars.empty()) {
        for (const auto & e : eqs) {
            long double val = 0;
            if (!eval_to_num(e, {}, val) || std::fabs(val) > 1e-9L) {
                return "此关系不成立（常数等式无解）。";
            }
        }
        return "恒等式：对所有实数都成立。";
    }
    if (eqs.size() == 1) {
        if (vars.size() == 1) {
            return solve_single_expanded(eqs[0], vars[0]);
        }
        throw MathError("方程含有多个变量，请用 solve(方程, 变量) 指定求解变量，例如 solve(x+y=5, y)");
    }
    bool allLin = true;
    std::vector<std::vector<Num>> M;
    for (const auto & e : eqs) {
        std::vector<Num> a;
        Num rhs = make_rat(0, 1);
        if (!linear_coeffs(e, vars, a, rhs)) {
            allLin = false;
            break;
        }
        a.push_back(rhs);
        M.push_back(std::move(a));
    }
    if (allLin) {
        return solve_linear_system_text(M, vars);
    }
    if (vars.size() == 2 && eqs.size() == 2) {
        std::string text;
        for (int i = 0; i < 2; ++i) {
            const E & e0 = eqs[(size_t) i];
            const E & e1 = eqs[(size_t) (1 - i)];
            for (int vi = 0; vi < 2; ++vi) {
                std::string v = vars[(size_t) vi];
                std::string u = vars[(size_t) (1 - vi)];
                if (try_substitution(e0, e1, v, u, text)) {
                    return text;
                }
            }
        }
        throw MathError("这两个方程无法通过线性代入消元；请使用更简单的方程形式，或分别求解。");
    }
    throw MathError("目前仅支持线性方程组（任意元数），以及可由一个线性变量代入消元的二元方程组；其他方程请单独求解。");
}

std::string strip_outer_braces(std::string s) {
    s = trim(s);
    if (s.size() >= 2 &&
        ((s.front() == '{' && s.back() == '}') || (s.front() == '[' && s.back() == ']'))) {
        return trim(s.substr(1, s.size() - 2));
    }
    return s;
}

bool is_identifier_token(const std::string & t) {
    if (t.empty()) {
        return false;
    }
    for (size_t i = 0; i < t.size(); ++i) {
        unsigned char c = (unsigned char) t[i];
        bool ok = std::isalpha(c) || c == '_' || c >= 128 || (i > 0 && std::isdigit(c));
        if (!ok) {
            return false;
        }
    }
    if (is_function_name(t) || is_constant_name(t)) {
        return false;
    }
    return true;
}

std::string lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = (char) (c - 'A' + 'a');
        }
    }
    return s;
}

std::string format_symbolic_result(const std::string & prefix, const E & expr, bool tryApprox) {
    if (g_result_form == ResultForm::Decimal) {
        long double v = 0;
        if (eval_to_num(expr, {}, v) && std::isfinite(v)) {
            std::string num = g_decimal_places >= 0 ? format_fixed_decimal(v, g_decimal_places)
                                                    : format_general_decimal(v, 10);
            return "结果: " + num;
        }
    }
    std::string out = prefix + fmt(expr);
    if (expr->kind == Expr::Kind::Num) {
        if (g_result_form == ResultForm::Both && !expr->num.rat && g_decimal_places >= 0) {
            return prefix + format_fixed_decimal(expr->num.val, g_decimal_places);
        }
        if (g_result_form == ResultForm::Both && expr->num.rat && expr->num.d != 1) {
            out += " ≈ " + fmt_approx(nval(expr->num));
        }
        return out;
    }
    if (tryApprox && g_result_form == ResultForm::Both) {
        long double v = 0;
        if (eval_to_num(expr, {}, v) && std::isfinite(v)) {
            out += " ≈ " + fmt_approx(v);
        }
    }
    return out;
}

} // namespace
} // namespace math_engine

namespace math_engine {

result calculate(const std::string & expression, const std::string & angle_unit,
                 const std::string & form, int decimal_places) {
    result res;
    g_result_form = ResultForm::Both;
    g_decimal_places = -1;
    try {
        std::string normalizedForm = lower_ascii(trim(form));
        if (normalizedForm.empty() || normalizedForm == "both") {
            g_result_form = ResultForm::Both;
        } else if (normalizedForm == "exact") {
            g_result_form = ResultForm::Exact;
        } else if (normalizedForm == "decimal") {
            g_result_form = ResultForm::Decimal;
        } else {
            res.text = "result_form 只能是 \"both\"（精确式+小数近似，默认）、\"exact\"（仅精确式）或 \"decimal\"（仅小数）。";
            return res;
        }
        if (decimal_places < -1 || decimal_places > 15) {
            res.text = "decimal_places 必须是 -1 到 15 之间的整数（-1 表示默认精度，0~15 表示固定小数位）。";
            return res;
        }
        g_decimal_places = decimal_places;
        std::string unit = trim(angle_unit);
        if (unit.empty()) {
            unit = "rad";
        }
        if (unit != "rad" && unit != "deg") {
            res.text = "angle_unit 只能是 \"rad\"（弧度，默认）或 \"deg\"（角度）。";
            return res;
        }
        g_deg_mode = (unit == "deg");
        std::string src = trim(normalize_input(expression));
        if (src.empty()) {
            res.text = "表达式为空。";
            return res;
        }
        // ---- solve(...) textual command ----
        std::string lowerHead = lower_ascii(src.substr(0, src.size() < 6 ? src.size() : 6));
        bool isSolve = false;
        if (lowerHead.rfind("solve", 0) == 0 && src.size() >= 5) {
            if (src.size() == 5 || src[5] == '(' || std::isspace((unsigned char) src[5])) {
                isSolve = true;
            }
        }
        if (isSolve) {
            std::string rest = trim(src.substr(5));
            std::string inside;
            if (!rest.empty() && rest.front() == '(') {
                int depth = 0;
                size_t close = std::string::npos;
                for (size_t i = 0; i < rest.size(); ++i) {
                    if (rest[i] == '(') {
                        ++depth;
                    } else if (rest[i] == ')') {
                        --depth;
                        if (depth == 0) {
                            close = i;
                            break;
                        }
                    }
                }
                if (close == std::string::npos) {
                    throw MathError("solve 的括号不匹配");
                }
                if (!trim(rest.substr(close + 1)).empty()) {
                    throw MathError("solve(...) 之后存在多余内容");
                }
                inside = rest.substr(1, close - 1);
            } else {
                inside = rest;
            }
            inside = trim(inside);
            if (inside.empty()) {
                throw MathError("solve 缺少参数");
            }
            std::vector<std::string> args = split_top_level(inside, ",");
            std::vector<std::string> vars;
            bool varsGiven = false;
            if (args.size() >= 2) {
                std::string cand = strip_outer_braces(args.back());
                std::vector<std::string> tokens;
                std::string cur;
                for (char c : cand) {
                    if (c == ',' || std::isspace((unsigned char) c)) {
                        if (!cur.empty()) {
                            tokens.push_back(cur);
                            cur.clear();
                        }
                    } else {
                        cur.push_back(c);
                    }
                }
                if (!cur.empty()) {
                    tokens.push_back(cur);
                }
                bool allIds = !tokens.empty();
                for (const auto & t : tokens) {
                    if (!is_identifier_token(t)) {
                        allIds = false;
                        break;
                    }
                }
                if (allIds) {
                    vars = tokens;
                    args.pop_back();
                    varsGiven = true;
                }
            }
            std::vector<std::string> eqs;
            for (auto a : args) {
                a = strip_outer_braces(a);
                for (const auto & part : split_top_level(a, ",;\n")) {
                    if (!part.empty()) {
                        eqs.push_back(part);
                    }
                }
            }
            if (eqs.empty()) {
                throw MathError("solve 缺少方程");
            }
            if (!varsGiven) {
                vars.clear();
            }
            res.text = solve_equations(eqs, vars);
            res.ok = true;
            return res;
        }
        // ---- bare equations ----
        bool hasEq = false;
        {
            int depth = 0;
            for (char c : src) {
                if (c == '(' || c == '[' || c == '{') {
                    ++depth;
                } else if (c == ')' || c == ']' || c == '}') {
                    --depth;
                } else if (c == '=' && depth == 0) {
                    hasEq = true;
                    break;
                }
            }
        }
        if (hasEq) {
            std::vector<std::string> eqs = split_top_level(src, ",;\n");
            std::vector<std::string> vars;
            res.text = solve_equations(eqs, vars);
            res.ok = true;
            return res;
        }
        // ---- ordinary expression ----
        E e = parse_expression(src);
        if (g_deg_mode) {
            e = apply_degree_mode(e);
        }
        E s = simplify(e);
        if (s->kind == Expr::Kind::Call &&
            (s->name == "simplify" || s->name == "expand" || s->name == "factor") && s->args.size() == 1) {
            E internal = s->args[0];
            if (s->name == "simplify") {
                res.text = format_symbolic_result("化简结果: ", simplify(internal), true);
            } else if (s->name == "expand") {
                res.text = format_symbolic_result("展开结果: ", expand(simplify(internal)), true);
            } else {
                E f = factor_expr(simplify(internal));
                res.text = format_symbolic_result("因式分解结果: ", f, true);
            }
            res.ok = true;
            return res;
        }
        if (s->kind == Expr::Kind::Num) {
            res.text = format_symbolic_result("结果: ", s, false);
            res.ok = true;
            return res;
        }
        res.text = format_symbolic_result("化简结果: ", s, true);
        res.ok = true;
        return res;
    } catch (const std::exception & ex) {
        res.ok = false;
        res.text = std::string("错误: ") + ex.what();
        return res;
    }
}

} // namespace math_engine
