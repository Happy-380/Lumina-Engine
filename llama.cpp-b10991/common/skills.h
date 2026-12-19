#pragma once

#include <string>
#include <vector>

// Build 41: agent skills, compatible with the codex / claude / agents layout.
//
// A skill is either <dir>/<name>/SKILL.md or <dir>/<name>.md. The file may carry
// a YAML front matter block with `name` and `description`; the rest is the skill
// body that is sent to the model when the skill is invoked.
struct common_skill {
    std::string name;        // invocation name, unique across the catalog
    std::string description; // short L1 catalog text, visible to the model upfront
    std::string path;        // absolute path to SKILL.md or <name>.md
    std::string dir;         // directory holding the skill (scripts/, references/)
    std::string body;        // SKILL.md content without the front matter
};

// Scans the standard skill directories, project level first and then user level:
//   <cwd>/.agents/skills, <cwd>/.codex/skills, <cwd>/.claude/skills, ...
//   <home>/.Lumina/skills (Lumina-Engine specific, highest user priority)
//   <home>/.agents/skills, <home>/.codex/skills, <home>/.claude/skills, ...
// A user-level skill with the same name as a project-level one is ignored.
// The result is sorted by name.
std::vector<common_skill> common_skills_scan(const std::string & cwd = std::string());

// Directories that were scanned, for logging / diagnostics.
std::vector<std::string> common_skills_dirs(const std::string & cwd = std::string());

// Build 42: makes sure the Lumina-specific user skill directory
// (<home>/.Lumina/skills) exists. Called when --skill is enabled so a fresh
// install always has an obvious place to drop SKILL.md folders. Returns the
// directory path, or an empty string when no home directory could be resolved.
std::string common_skills_ensure_lumina_dir(bool * created = nullptr);

// Full instructions for one skill: a small header (name and location) plus the
// SKILL.md body, so the model can follow it and find referenced files.
std::string common_skills_body(const common_skill & skill);

// "name: description" lines, the catalog shown to the model.
std::string common_skills_catalog(const std::vector<common_skill> & skills);
