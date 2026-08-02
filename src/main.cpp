#include <vk_engine.h>

#include <cstring>

int main(int argc, char** argv)
{
	VulkanEngine engine;

	// --no-ssao: 关闭 SSAO
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--no-ssao") == 0) {
			engine.ssaoEnabled = false;
		}
	}

	engine.init();

	engine.run();

	engine.cleanup();

	return 0;
}
