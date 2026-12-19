#include "skills.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace fs = std::filesystem;

// Project-level directories, in lookup order. The list covers the layouts used
// by codex, claude code, deepseek harness, cursor, copilot, gemini cli, cline,
// kiro, junie, devin/windsurf and opencode so one skill tree can be shared.
static const char * PROJECT_SKILL_DIRS[] = {
    ".agents/skills",
    ".codex/skills",
    ".claude/skills",
    ".dsh/skills",
    ".cursor/skills",
    ".github/skills",
    ".gemini/skills",
    ".opencode/skills",
    ".cline/skills",
    ".kiro/skills",
    ".junie/skills",
    ".devin/skills",
    ".windsurf/skills",
    ".copilot/skills",
};

// User-level directories, tried after the project-level ones. The Lumina-Engine
// specific directory comes first so its skills win over the shared ones.
static const char * USER_SKILL_DIRS[] = {
    ".Lumina/skills",
    ".agents/skills",
    ".codex/skills",
    ".claude/skills",
    ".dsh/skills",
    ".cursor/skills",
    ".copilot/skills",
    ".gemini/skills",
    ".cline/skills",
    ".kiro/skills",
    ".junie/skills",
    ".config/opencode/skills",
    ".config/devin/skills",
};

static const size_t MAX_DESCRIPTION_CHARS = 1024;
static const size_t MAX_BODY_CHARS        = 200000;

static std::string trim(const std::string & s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && std::isspace((unsigned char) s[a])) {
        a++;
    }
    while (b > a && std::isspace((unsigned char) s[b - 1])) {
        b--;
    }
    return s.substr(a, b - a);
}

static std::string strip_cr(const std::string & s) {
    if (!s.empty() && s.back() == '\r') {
        return s.substr(0, s.size() - 1);
    }
    return s;
}

static std::string unquote(const std::string & value) {
    if (value.size() >= 2) {
        const char q = value.front();
        if ((q == '"' || q == '\'') && value.back() == q) {
            return value.substr(1, value.size() - 2);
        }
    }
    return value;
}

static std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

static std::string read_file(const fs::path & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return std::string();
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string text = ss.str();
    // strip a UTF-8 BOM; it would otherwise hide the front matter marker
    if (text.size() >= 3 && (unsigned char) text[0] == 0xEF && (unsigned char) text[1] == 0xBB && (unsigned char) text[2] == 0xBF) {
        text = text.substr(3);
    }
    return text;
}

// Parses the optional "---" front matter block. Returns the offset where the body starts.
static size_t parse_front_matter(const std::string & text, std::string & name, std::string & description) {
    size_t pos = text.find_first_not_of(" \t\r\n");
    if (pos == std::string::npos || text.compare(pos, 3, "---") != 0) {
        return 0;
    }
    // the opening marker must be a line of its own
    const size_t line_end = text.find('\n', pos);
    if (line_end == std::string::npos) {
        return 0;
    }
    if (!trim(text.substr(pos + 3, line_end - (pos + 3))).empty()) {
        return 0;
    }

    const size_t fm_start = line_end + 1;
    size_t fm_end = std::string::npos;
    size_t body_start = std::string::npos;
    {
        size_t p = fm_start;
        while (p <= text.size()) {
            const size_t e = text.find('\n', p);
            const std::string line = trim(strip_cr(text.substr(p, e == std::string::npos ? std::string::npos : e - p)));
            if (line == "---") {
                fm_end = (e == std::string::npos) ? text.size() : e;
                body_start = (e == std::string::npos) ? text.size() : e + 1;
                break;
            }
            if (e == std::string::npos) {
                break;
            }
            p = e + 1;
        }
    }
    if (fm_end == std::string::npos) {
        return 0;
    }

    const std::string fm = text.substr(fm_start, fm_end - fm_start);
    std::vector<std::string> lines;
    {
        std::istringstream ss(fm);
        std::string line;
        while (std::getline(ss, line)) {
            lines.push_back(strip_cr(line));
        }
    }

    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string line = lines[i];
        const std::string trimmed = trim(line);
        if (trimmed.empty() || trimmed[0] == '#') {
            continue;
        }
        const size_t colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        const std::string key = lower(trim(line.substr(0, colon)));
        if (key != "name" && key != "description") {
            continue;
        }
        std::string value = trim(line.substr(colon + 1));

        // block scalar: `description: >` (folded) or `|` (literal)
        if (value == ">" || value == "|" || value == ">-" || value == "|-" || value == ">+" || value == "|+") {
            const bool literal = value[0] == '|';
            std::string block;
            while (i + 1 < lines.size()) {
                const std::string & next = lines[i + 1];
                if (!next.empty() && next[0] != ' ' && next[0] != '\t') {
                    break;
                }
                ++i;
                const std::string part = trim(next);
                if (!part.empty()) {
                    if (!block.empty()) {
                        block += literal ? "\n" : " ";
                    }
                    block += part;
                }
            }
            value = block;
        } else {
            value = unquote(value);
        }

        if (key == "name") {
            name = trim(value);
        } else {
            description = trim(value);
        }
    }

    return body_start;
}

static std::string first_meaningful_line(const std::string & body) {
    std::istringstream ss(body);
    std::string line;
    while (std::getline(ss, line)) {
        std::string s = trim(strip_cr(line));
        if (s.empty()) {
            continue;
        }
        // markdown heading / html comment / horizontal rule: drop the decoration
        while (!s.empty() && s[0] == '#') {
            s = trim(s.substr(1));
        }
        if (s.empty() || s == "---" || s.rfind("<!--", 0) == 0) {
            continue;
        }
        return s;
    }
    return std::string();
}

static bool load_skill_file(const fs::path & file, common_skill & out) {
    const std::string text = read_file(file);
    if (trim(text).empty()) {
        return false;
    }

    std::string name;
    std::string description;
    const size_t body_start = parse_front_matter(text, name, description);

    out.path = file.u8string();
    out.dir  = file.parent_path().u8string();
    out.body = text.substr(body_start == 0 ? 0 : body_start);

    if (name.empty()) {
        name = file.stem().u8string();
        if (lower(file.filename().u8string()) == "skill.md") {
            name = file.parent_path().filename().u8string();
        }
    }
    if (description.empty()) {
        description = first_meaningful_line(out.body);
    }
    if (description.size() > MAX_DESCRIPTION_CHARS) {
        description = description.substr(0, MAX_DESCRIPTION_CHARS - 3) + "...";
    }

    out.name        = trim(name);
    out.description = trim(description);
    return !out.name.empty();
}

static bool try_load_skill_dir(const fs::path & dir, common_skill & out) {
    static const char * candidates[] = { "SKILL.md", "skill.md", "Skill.md" };
    for (const char * candidate : candidates) {
        const fs::path file = dir / candidate;
        std::error_code ec;
        if (fs::is_regular_file(file, ec)) {
            return load_skill_file(file, out);
        }
    }
    return false;
}

static std::vector<fs::path> scan_roots(const std::string & cwd) {
    const char * home_env = std::getenv("USERPROFILE");
    if (!home_env || !home_env[0]) {
        home_env = std::getenv("HOME");
    }

    std::vector<fs::path> roots;
    const fs::path base = cwd.empty() ? std::filesystem::current_path() : fs::path(cwd);
    for (const char * rel : PROJECT_SKILL_DIRS) {
        roots.push_back(base / rel);
    }
    if (home_env && home_env[0]) {
        for (const char * rel : USER_SKILL_DIRS) {
            roots.push_back(fs::path(home_env) / rel);
        }
    }
    return roots;
}

std::string common_skills_ensure_lumina_dir(bool * created) {
    if (created) {
        *created = false;
    }
    const char * home_env = std::getenv("USERPROFILE");
    if (!home_env || !home_env[0]) {
        home_env = std::getenv("HOME");
    }
    if (!home_env || !home_env[0]) {
        return std::string();
    }
    const fs::path dir = fs::path(home_env) / ".Lumina" / "skills";
    std::error_code ec;
    const bool existed = fs::is_directory(dir, ec);
    ec.clear();
    fs::create_directories(dir, ec);
    if (ec) {
        return std::string();
    }
    if (created && !existed) {
        *created = true;
    }
    return dir.u8string();
}

std::vector<std::string> common_skills_dirs(const std::string & cwd) {
    std::vector<std::string> out;
    for (const auto & root : scan_roots(cwd)) {
        std::error_code ec;
        if (fs::is_directory(root, ec)) {
            out.push_back(root.u8string());
        }
    }
    return out;
}

std::vector<common_skill> common_skills_scan(const std::string & cwd) {
    std::vector<common_skill> skills;
    std::set<std::string> seen;

    for (const auto & root : scan_roots(cwd)) {
        std::error_code ec;
        if (!fs::is_directory(root, ec)) {
            continue;
        }

        std::vector<fs::path> entries;
        for (fs::directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end; it != end; it.increment(ec)) {
            if (ec) {
                break;
            }
            entries.push_back(it->path());
        }
        std::sort(entries.begin(), entries.end());

        for (const auto & entry : entries) {
            std::error_code entry_ec;
            common_skill skill;
            bool ok = false;

            if (fs::is_directory(entry, entry_ec)) {
                ok = try_load_skill_dir(entry, skill);
            } else if (fs::is_regular_file(entry, entry_ec)) {
                const std::string ext = lower(entry.extension().u8string());
                const std::string stem = lower(entry.stem().u8string());
                if (ext == ".md" && stem != "readme" && stem != "license" && stem != "changelog") {
                    ok = load_skill_file(entry, skill);
                }
            }

            if (!ok) {
                continue;
            }
            if (seen.count(skill.name) > 0) {
                continue; // project scope wins over user scope, first root wins
            }
            seen.insert(skill.name);
            skills.push_back(std::move(skill));
        }
    }

    std::sort(skills.begin(), skills.end(), [](const common_skill & a, const common_skill & b) {
        return a.name < b.name;
    });
    return skills;
}

std::string common_skills_body(const common_skill & skill) {
    std::string body = skill.body;
    if (body.size() > MAX_BODY_CHARS) {
        body = body.substr(0, MAX_BODY_CHARS) + "\n\n[...skill truncated, open the file for the rest...]";
    }

    std::string out = "# Skill: " + skill.name + "\n";
    out += "Location: " + skill.path + "\n";
    out += "Resources: " + skill.dir + "\n\n";
    out += body;
    return out;
}

std::string common_skills_catalog(const std::vector<common_skill> & skills) {
    std::string out;
    for (const auto & skill : skills) {
        out += "- ";
        out += skill.name;
        if (!skill.description.empty()) {
            out += ": ";
            out += skill.description;
        }
        out += "\n";
    }
    return out;
}
