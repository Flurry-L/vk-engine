#pragma once

#include <filesystem>
#include <string_view>

class ResourcePaths {
public:
    ResourcePaths() = default;
    static ResourcePaths discover(const std::filesystem::path& executablePath,
                                  const std::filesystem::path& overrideRoot = {});

    [[nodiscard]] const std::filesystem::path& root() const { return _root; }
    [[nodiscard]] std::filesystem::path asset(std::string_view name) const;
    [[nodiscard]] std::filesystem::path shader(std::string_view name) const;

private:
    explicit ResourcePaths(std::filesystem::path root) : _root(std::move(root)) {}
    std::filesystem::path _root;
};
