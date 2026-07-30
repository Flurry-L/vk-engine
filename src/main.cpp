#include <vk_engine.h>

#include <fmt/core.h>

#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>

int main(int argc, char** argv)
{
	try {
		EngineConfig config;
		if (argc > 0) {
			config.executablePath = argv[0];
		}

		for (int index = 1; index < argc; ++index) {
			const std::string_view argument = argv[index];
			auto readValue = [&](std::filesystem::path& destination) {
				if (index + 1 >= argc) {
					throw std::runtime_error("Missing value after " + std::string(argument));
				}
				destination = argv[++index];
			};

			if (argument == "--scene") {
				readValue(config.scene);
			} else if (argument == "--resource-root") {
				readValue(config.resourceRoot);
				} else if (argument == "--frames") {
				if (index + 1 >= argc) {
					throw std::runtime_error("Missing value after --frames");
				}
				const std::string value = argv[++index];
				uint32_t frames = 0;
				const auto [end, error] = std::from_chars(
					value.data(), value.data() + value.size(), frames);
				if (error != std::errc{} || end != value.data() + value.size()
					|| frames == 0) {
					throw std::runtime_error(
						"--frames must be a positive 32-bit integer");
				}
					config.frameLimit = frames;
				} else if (argument == "--lpv-stats") {
					config.lpvStats = true;
				} else if (argument == "--help") {
					fmt::println("VkRenderer [--scene file.glb] "
						"[--resource-root directory] [--frames count] "
						"[--lpv-stats]");
				return 0;
			} else {
				throw std::runtime_error("Unknown argument: " + std::string(argument));
			}
		}

		VulkanEngine engine;
		engine.init(config);
		engine.run();
		engine.cleanup();
		return 0;
	} catch (const std::exception& error) {
		fmt::println(stderr, "VkRenderer: {}", error.what());
		return 1;
	}
}
