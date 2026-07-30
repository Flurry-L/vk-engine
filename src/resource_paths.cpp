#include "resource_paths.h"

#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {
bool is_resource_root(const std::filesystem::path& path)
{
    return !path.empty()
        && std::filesystem::is_directory(path / "assets")
        && std::filesystem::is_directory(path / "shaders");
}

void add_candidate(std::vector<std::filesystem::path>& candidates,
                   const std::filesystem::path& candidate)
{
    if (!candidate.empty()) {
        candidates.push_back(candidate.lexically_normal());
    }
}
}

ResourcePaths ResourcePaths::discover(const std::filesystem::path& executablePath,
                                      const std::filesystem::path& overrideRoot)
{
    std::vector<std::filesystem::path> candidates;
    add_candidate(candidates, overrideRoot);

    if (const char* environmentRoot = std::getenv("VKRENDERER_RESOURCE_ROOT")) {
        add_candidate(candidates, environmentRoot);
    }

    std::error_code error;
    const auto executable = std::filesystem::absolute(executablePath, error);
    if (!error && !executable.empty()) {
        const auto executableDirectory = executable.parent_path();
        add_candidate(candidates, executableDirectory);
        add_candidate(candidates, executableDirectory / ".." / "share" / "vkrenderer");
    }

    add_candidate(candidates, std::filesystem::current_path());
#ifdef VKRENDERER_SOURCE_DIR
    add_candidate(candidates, VKRENDERER_SOURCE_DIR);
#endif

    for (const auto& candidate : candidates) {
        if (is_resource_root(candidate)) {
            return ResourcePaths(std::filesystem::weakly_canonical(candidate));
        }
    }

    throw std::runtime_error(
        "Could not find VkRenderer resources. Set VKRENDERER_RESOURCE_ROOT "
        "to a directory containing assets/ and shaders/.");
}

std::filesystem::path ResourcePaths::asset(std::string_view name) const
{
    return _root / "assets" / name;
}

std::filesystem::path ResourcePaths::shader(std::string_view name) const
{
    const auto installedShader = _root / "shaders" / name;
    if (std::filesystem::is_regular_file(installedShader)) {
        return installedShader;
    }

#ifdef VKRENDERER_SHADER_DIR
    const auto developmentShader = std::filesystem::path(VKRENDERER_SHADER_DIR) / name;
    if (std::filesystem::is_regular_file(developmentShader)) {
        return developmentShader;
    }
#endif
    return installedShader;
}
