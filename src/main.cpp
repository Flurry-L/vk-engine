#include <vk_engine.h>

#include <cstdlib>
#include <cstring>

int main(int argc, char** argv)
{
	VulkanEngine engine;

	// --frames N: run N frames then exit (smoke-test mode)
	// --capture <path>: 退出前把最后一帧写成 PPM
	// --no-ssao: 关闭 SSAO
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
			engine.maxFrames = std::atoi(argv[++i]);
		} else if (std::strcmp(argv[i], "--capture") == 0 && i + 1 < argc) {
			engine.capturePath = argv[++i];
		} else if (std::strcmp(argv[i], "--no-ssao") == 0) {
			engine.ssaoEnabled = false;
		}
	}

	engine.init();

	engine.run();

	engine.cleanup();

	return 0;
}
