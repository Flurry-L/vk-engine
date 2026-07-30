#pragma once

#include <cstdint>

enum class AntiAliasingMode : uint8_t {
    None,
    Msaa
};

// Runtime controls. Keeping these values together makes the render loop easier
// to read and gives a future application layer one stable configuration point.
struct RendererSettings {
    float renderScale{ 1.f };

    bool frustumCulling{ true };

    AntiAliasingMode antiAliasing{ AntiAliasingMode::Msaa };
    bool fxaa{ false };

    float exposure{ 1.f };
    float bloomThreshold{ 1.f }; // linear HDR scene units
    float bloomStrength{ 0.15f };
    // Gaussian support radius in full-resolution pixels. The bloom pass runs
    // at half resolution and converts this value before filtering.
    float bloomRadius{ 6.f };

    float shadowDistance{ 120.f };
    float shadowSplitLambda{ 0.7f };
    float shadowTransitionFraction{ 0.08f };
    // Multiplier for the world-space receiver offset. The actual offset is
    // scaled by each cascade's world-units-per-shadow-texel.
    float shadowNormalBias{ 1.f };
    float normalStrength{ 1.f };
    float emissiveStrength{ 1.f };
    float sunIntensity{ 3.f };

    bool lpvGi{ true };
    float giIntensity{ 1.f };
    int lpvPropagationIterations{ 16 };
    float lpvPropagationFactor{ 1.f };
    float lpvGeometryOcclusion{ 0.f };
    float lpvInjectionBias{ 1.f };

    int debugView{ 0 };
};
