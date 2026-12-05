//
// plume
//
// Copyright (c) 2024 renderbag and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file for details.
//

// Checks, in a browser, what the WebGPU backend does where core WebGPU has no equivalent (plume_webgpu.h):
// - a READBACK buffer mapped right after execute and wait holds what the GPU wrote, twice in a row;
// - a formatted R8_UINT buffer of 7 bytes, bound as storage and unpacked by the shader;
// - clears of rectangles of color and depth, with a draw after them that needs its own viewport back;
// - push constants beside 4 descriptor sets, sharing bind group 3 with the 4th;
// - push constants across the draws of a pass, the same block again bound once, and instance_index counting from the
//   draw's first instance;
// - a compute shader writing an rgba8unorm storage texture, which WebGPU only allows write-only;
// - a multisampled shader not built in the background for a single-sampled layout, and drawn right with its own;
// - errors no error scope caught, counted by kind, out-of-memory ones handed to the page, and the console log capped
//   (plume_webgpu_device.js), with synthetic errors dispatched on the device;
// - present() paced to animation frames, and the refresh rate it measures.
// Each check prints a line, then "plume WebGPU checks: N of M passed", and the canvas ends green when all passed.
// Its shaders are WGSL written by hand, so it needs no shader tools. Built with -pthread, the checks run on a thread
// of their own through plume_device_thread.h, as RT64 would, and the page's main thread runs the device; presents
// aren't paced then, so that check only counts them.

#include "plume_render_interface.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include <emscripten.h>
#ifdef __EMSCRIPTEN_PTHREADS__
#include <thread>
#include "plume_device_thread.h"
#endif

namespace plume {
    extern std::unique_ptr<RenderInterface> CreateWebGPUInterface();
    extern uint64_t WebGPUFailedBackgroundBuilds();
}

using namespace plume;

static const char UnpackShader[] = R"(
@group(0) @binding(0) var<storage, read> bytes: array<u32>;
@group(0) @binding(1) var<storage, read_write> words: array<u32>;
@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i < arrayLength(&words)) {
        words[i] = (bytes[i / 4u] >> ((i % 4u) * 8u)) & 0xFFu;
    }
}
)";

static const char SharedGroupShader[] = R"(
struct PushConstants { add: u32, slot: u32 }
@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(1) @binding(0) var<storage, read> b: array<u32>;
@group(2) @binding(0) var<storage, read> c: array<u32>;
@group(3) @binding(0) var<storage, read_write> sums: array<u32>;
@group(3) @binding(999) var<uniform> pushConstants: PushConstants;
@compute @workgroup_size(1) fn main() {
    sums[pushConstants.slot] = a[0] + b[0] + c[0] + pushConstants.add;
}
)";

static const char StorageTextureShader[] = R"(
@group(0) @binding(0) var output: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
    textureStore(output, id.xy, vec4f(f32(id.x) / 255.0, f32(id.y) / 255.0, 1.0, 1.0));
}
)";

static const char DrawShader[] = R"(
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.5, 1.0);
}
@fragment fn fs() -> @location(0) vec4f {
    return vec4f(0.0, 0.0, 1.0, 1.0);
}
)";

// A Xenos pixel shader exports depth whatever its draw binds: this one writes a color and a depth.
static const char DepthExportShader[] = R"(
struct Output {
    @location(0) color: vec4f,
    @builtin(frag_depth) depth: f32,
}
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.5, 1.0);
}
@fragment fn fs() -> Output {
    return Output(vec4f(0.0, 1.0, 0.0, 1.0), 0.25);
}
)";

// Four strip vertices covering the target, from their index: a quad.
static const char StripShader[] = R"(
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 2.0 - 1.0, f32(i >> 1u) * 2.0 - 1.0, 0.5, 1.0);
}
@fragment fn fs() -> @location(0) vec4f {
    return vec4f(0.0, 1.0, 0.0, 1.0);
}
)";

// Vertices with a position and a color from a vertex buffer.
static const char VertexColorShader[] = R"(
struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) color: vec4f,
}
@vertex fn vs(@location(0) p: vec2f, @location(1) c: vec4f) -> VOut {
    return VOut(vec4f(p, 0.5, 1.0), c);
}
@fragment fn fs(@location(0) c: vec4f) -> @location(0) vec4f {
    return c;
}
)";

// Every fragment counted in a storage buffer one word long, as re:Blue's occlusion counter is.
static const char WordCounterShader[] = R"(
@group(0) @binding(0) var<storage, read_write> counter: array<atomic<u32>>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.5, 1.0);
}
@fragment fn fs() -> @location(0) vec4f {
    atomicAdd(&counter[0], 1u);
    return vec4f(0.0, 0.0, 1.0, 1.0);
}
)";

static const char PushConstantsDrawShader[] = R"(
struct PushConstants { color: vec4f }
@group(3) @binding(999) var<uniform> pushConstants: PushConstants;
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> @builtin(position) vec4f {
    let corners = array(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0));
    let c = corners[v];
    return vec4f(f32(i) * 0.5 - 1.0 + c.x * 0.5, c.y * 2.0 - 1.0, 0.5, 1.0);
}
@fragment fn fs() -> @location(0) vec4f {
    return pushConstants.color;
}
)";

static const char RootDescriptorsShader[] = R"(
struct Block { color: vec4f }
@group(0) @binding(0) var<uniform> a: Block;
@group(0) @binding(1) var<uniform> b: Block;
@group(0) @binding(2) var<storage, read_write> counter: array<atomic<u32>>;
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> @builtin(position) vec4f {
    let corners = array(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0));
    let c = corners[v];
    return vec4f(f32(i) * 0.5 - 1.0 + c.x * 0.5, c.y * 2.0 - 1.0, 0.5, 1.0);
}
@fragment fn fs() -> @location(0) vec4f {
    atomicAdd(&counter[0], 1u);
    return a.color + b.color;
}
)";

// One texture in group 0, read single-sampled or multisampled: WebGPU refuses either shader with the other's layout.
static const char SingleSampledReadShader[] = R"(
@group(0) @binding(0) var source: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.5, 1.0);
}
@fragment fn fs() -> @location(0) vec4f {
    return textureLoad(source, vec2u(0u, 0u), 0);
}
)";

static const char MultisampledReadShader[] = R"(
@group(0) @binding(0) var source: texture_multisampled_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.5, 1.0);
}
@fragment fn fs(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return textureLoad(source, vec2u(position.xy), 0);
}
)";

static uint32_t passed = 0;
static uint32_t checked = 0;

static void check(bool ok, const char *name, const char *detail = "") {
    checked++;
    passed += ok ? 1 : 0;
    printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", name, (detail[0] != '\0') ? ": " : "", detail);
}

struct Context {
    std::unique_ptr<RenderInterface> renderInterface;
    std::unique_ptr<RenderDevice> device;
    std::unique_ptr<RenderCommandQueue> queue;
    std::unique_ptr<RenderCommandList> commandList;
    std::unique_ptr<RenderCommandFence> fence;

    void execute() {
        commandList->end();
        queue->executeCommandLists(commandList.get(), fence.get());
        queue->waitForCommandFence(fence.get());
    }
};

// Bytes go up in an R8_UINT formatted buffer 7 bytes long, a shader unpacks each into a word, and the words come
// back through a READBACK buffer.
static void checkFormattedBufferAndReadback(Context &ctx) {
    const RenderDescriptorRange ranges[] = {
        RenderDescriptorRange(RenderDescriptorRangeType::FORMATTED_BUFFER, 0, 1),
        RenderDescriptorRange(RenderDescriptorRangeType::READ_WRITE_STRUCTURED_BUFFER, 1, 1)
    };

    const RenderDescriptorSetDesc setDesc(ranges, 2);
    auto layout = ctx.device->createPipelineLayout(RenderPipelineLayoutDesc(nullptr, 0, &setDesc, 1));
    auto shader = ctx.device->createShader(UnpackShader, strlen(UnpackShader), "main", RenderShaderFormat::WGSL);
    auto pipeline = ctx.device->createComputePipeline(RenderComputePipelineDesc(layout.get(), shader.get(), 8, 1, 1));
    auto bytes = ctx.device->createBuffer(RenderBufferDesc::UploadBuffer(7, RenderBufferFlag::FORMATTED));
    auto bytesView = bytes->createBufferFormattedView(RenderFormat::R8_UINT);
    auto words = ctx.device->createBuffer(RenderBufferDesc::DefaultBuffer(8 * sizeof(uint32_t), RenderBufferFlag::STORAGE | RenderBufferFlag::UNORDERED_ACCESS));
    auto readback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(8 * sizeof(uint32_t)));
    auto set = ctx.device->createDescriptorSet(setDesc);
    set->setBuffer(0, bytes.get(), 7, nullptr, bytesView.get());
    set->setBuffer(1, words.get(), 8 * sizeof(uint32_t));

    const uint8_t rounds[2][7] = { { 1, 2, 3, 250, 5, 6, 7 }, { 70, 60, 50, 40, 30, 20, 10 } };
    for (uint32_t round = 0; round < 2; round++) {
        memcpy(bytes->map(), rounds[round], 7);
        bytes->unmap();

        ctx.commandList->begin();
        ctx.commandList->setPipeline(pipeline.get());
        ctx.commandList->setComputePipelineLayout(layout.get());
        ctx.commandList->setComputeDescriptorSet(set.get(), 0);
        ctx.commandList->dispatch(1, 1, 1);
        ctx.commandList->copyBufferRegion(readback.get(), words.get(), 8 * sizeof(uint32_t));
        const auto start = std::chrono::steady_clock::now();
        ctx.execute();
        const uint32_t *values = static_cast<const uint32_t *>(readback->map());
        const double waited = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        bool ok = true;
        char detail[160];
        int length = snprintf(detail, sizeof(detail), "%.1f ms, read", waited);
        for (uint32_t i = 0; i < 7; i++) {
            ok = ok && (values[i] == rounds[round][i]);
            length += snprintf(detail + length, sizeof(detail) - length, " %u", values[i]);
        }

        readback->unmap();
        check(ok, (round == 0) ? "R8 formatted buffer, READBACK after execute and wait" : "the same again with new bytes", detail);
    }
}

// Sets 0-2 hold 1, 20 and 300, set 3 the output, and two dispatches add 4000 and 50000 through push constants into
// slots 0 and 1.
static void checkPushConstantsWithFourSets(Context &ctx) {
    const RenderDescriptorRange inputRange(RenderDescriptorRangeType::STRUCTURED_BUFFER, 0, 1);
    const RenderDescriptorRange outputRange(RenderDescriptorRangeType::READ_WRITE_STRUCTURED_BUFFER, 0, 1);
    const RenderDescriptorSetDesc setDescs[] = {
        RenderDescriptorSetDesc(&inputRange, 1), RenderDescriptorSetDesc(&inputRange, 1), RenderDescriptorSetDesc(&inputRange, 1), RenderDescriptorSetDesc(&outputRange, 1)
    };

    const RenderPushConstantRange pushConstantRange(0, 0, 0, 2 * sizeof(uint32_t), RenderShaderStageFlag::COMPUTE);
    auto layout = ctx.device->createPipelineLayout(RenderPipelineLayoutDesc(&pushConstantRange, 1, setDescs, 4));
    auto shader = ctx.device->createShader(SharedGroupShader, strlen(SharedGroupShader), "main", RenderShaderFormat::WGSL);
    auto pipeline = ctx.device->createComputePipeline(RenderComputePipelineDesc(layout.get(), shader.get(), 1, 1, 1));
    const uint32_t values[] = { 1, 20, 300 };
    std::unique_ptr<RenderBuffer> inputs[3];
    std::unique_ptr<RenderDescriptorSet> sets[4];
    for (uint32_t i = 0; i < 3; i++) {
        inputs[i] = ctx.device->createBuffer(RenderBufferDesc::UploadBuffer(sizeof(uint32_t), RenderBufferFlag::STORAGE));
        memcpy(inputs[i]->map(), &values[i], sizeof(uint32_t));
        inputs[i]->unmap();
        sets[i] = ctx.device->createDescriptorSet(setDescs[i]);
        sets[i]->setBuffer(0, inputs[i].get(), sizeof(uint32_t));
    }

    auto sums = ctx.device->createBuffer(RenderBufferDesc::DefaultBuffer(2 * sizeof(uint32_t), RenderBufferFlag::STORAGE | RenderBufferFlag::UNORDERED_ACCESS));
    auto readback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(2 * sizeof(uint32_t)));
    sets[3] = ctx.device->createDescriptorSet(setDescs[3]);
    sets[3]->setBuffer(0, sums.get(), 2 * sizeof(uint32_t));

    ctx.commandList->begin();
    ctx.commandList->setPipeline(pipeline.get());
    ctx.commandList->setComputePipelineLayout(layout.get());
    for (uint32_t i = 0; i < 4; i++) {
        ctx.commandList->setComputeDescriptorSet(sets[i].get(), i);
    }

    const uint32_t pushConstants[2][2] = { { 4000, 0 }, { 50000, 1 } };
    for (uint32_t i = 0; i < 2; i++) {
        ctx.commandList->setComputePushConstants(0, pushConstants[i], 0, sizeof(pushConstants[i]));
        ctx.commandList->dispatch(1, 1, 1);
    }

    ctx.commandList->copyBufferRegion(readback.get(), sums.get(), 2 * sizeof(uint32_t));
    ctx.execute();
    const uint32_t *results = static_cast<const uint32_t *>(readback->map());
    char detail[96];
    snprintf(detail, sizeof(detail), "read %u %u", results[0], results[1]);
    check((results[0] == 4321) && (results[1] == 50321), "push constants sharing group 3 with a 4th descriptor set", detail);
    readback->unmap();
}

// Four draws in one pass, each into the quarter of the target its first instance picks, set red, red, green and red
// through push constants: the second binds nothing (the pass has the same block bound), and the fourth has to bind red
// again.
static void checkPushConstantsAcrossDraws(Context &ctx) {
    const uint32_t Size = 64;
    auto color = ctx.device->createTexture(RenderTextureDesc::ColorTarget(Size, Size, RenderFormat::R8G8B8A8_UNORM));
    const RenderTexture *colorTargets[] = { color.get() };
    auto framebuffer = ctx.device->createFramebuffer(RenderFramebufferDesc(colorTargets, 1));
    const RenderPushConstantRange pushConstantRange(0, 0, 0, 4 * sizeof(float), RenderShaderStageFlag::VERTEX | RenderShaderStageFlag::PIXEL);
    auto layout = ctx.device->createPipelineLayout(RenderPipelineLayoutDesc(&pushConstantRange, 1, nullptr, 0));
    auto vertexShader = ctx.device->createShader(PushConstantsDrawShader, strlen(PushConstantsDrawShader), "vs", RenderShaderFormat::WGSL);
    auto pixelShader = ctx.device->createShader(PushConstantsDrawShader, strlen(PushConstantsDrawShader), "fs", RenderShaderFormat::WGSL);
    RenderGraphicsPipelineDesc pipelineDesc;
    pipelineDesc.pipelineLayout = layout.get();
    pipelineDesc.vertexShader = vertexShader.get();
    pipelineDesc.pixelShader = pixelShader.get();
    pipelineDesc.renderTargetFormat[0] = RenderFormat::R8G8B8A8_UNORM;
    pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
    pipelineDesc.renderTargetCount = 1;
    auto pipeline = ctx.device->createGraphicsPipeline(pipelineDesc);
    auto readback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(Size * Size * 4));

    const float colors[4][4] = { { 1.0f, 0.0f, 0.0f, 1.0f }, { 1.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 1.0f, 0.0f, 1.0f }, { 1.0f, 0.0f, 0.0f, 1.0f } };
    ctx.commandList->begin();
    ctx.commandList->setFramebuffer(framebuffer.get());
    ctx.commandList->setGraphicsPipelineLayout(layout.get());
    ctx.commandList->setPipeline(pipeline.get());
    ctx.commandList->setViewports(RenderViewport(0.0f, 0.0f, float(Size), float(Size)));
    ctx.commandList->setScissors(RenderRect(0, 0, Size, Size));
    ctx.commandList->clearColor(0, RenderColor(0.0f, 0.0f, 1.0f, 1.0f));
    for (uint32_t i = 0; i < 4; i++) {
        ctx.commandList->setGraphicsPushConstants(0, colors[i], 0, sizeof(colors[i]));
        ctx.commandList->drawInstanced(6, 1, 0, i);
    }

    ctx.commandList->setFramebuffer(nullptr);
    ctx.commandList->copyTextureRegion(RenderTextureCopyLocation::PlacedFootprint(readback.get(), RenderFormat::R8G8B8A8_UNORM, Size, Size, 1, Size), RenderTextureCopyLocation::Subresource(color.get()));
    ctx.execute();

    const uint32_t *pixels = static_cast<const uint32_t *>(readback->map());
    const uint32_t Red = 0xFF0000FF, Green = 0xFF00FF00;
    const uint32_t row = (Size / 2) * Size;
    const uint32_t quarters[4] = { pixels[row + 8], pixels[row + 24], pixels[row + 40], pixels[row + 56] };
    char detail[160];
    snprintf(detail, sizeof(detail), "quarters %08X %08X %08X %08X", quarters[0], quarters[1], quarters[2], quarters[3]);
    check((quarters[0] == Red) && (quarters[1] == Red) && (quarters[2] == Green) && (quarters[3] == Red), "push constants across a pass's draws, placed by their first instance", detail);
    readback->unmap();
}

// A pipeline whose pixel shader exports depth, with a color target and no depth target: D3D12 and Vulkan discard the
// depth, WebGPU refuses such a pipeline unless plume drops the export, so the draw has to color the target.
static void checkDepthExportWithoutDepthTarget(Context &ctx) {
    const uint32_t Size = 64;
    auto color = ctx.device->createTexture(RenderTextureDesc::ColorTarget(Size, Size, RenderFormat::R8G8B8A8_UNORM));
    const RenderTexture *colorTargets[] = { color.get() };
    auto framebuffer = ctx.device->createFramebuffer(RenderFramebufferDesc(colorTargets, 1));
    auto layout = ctx.device->createPipelineLayout(RenderPipelineLayoutDesc(nullptr, 0, nullptr, 0));
    auto vertexShader = ctx.device->createShader(DepthExportShader, strlen(DepthExportShader), "vs", RenderShaderFormat::WGSL);
    auto pixelShader = ctx.device->createShader(DepthExportShader, strlen(DepthExportShader), "fs", RenderShaderFormat::WGSL);
    RenderGraphicsPipelineDesc pipelineDesc;
    pipelineDesc.pipelineLayout = layout.get();
    pipelineDesc.vertexShader = vertexShader.get();
    pipelineDesc.pixelShader = pixelShader.get();
    pipelineDesc.renderTargetFormat[0] = RenderFormat::R8G8B8A8_UNORM;
    pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
    pipelineDesc.renderTargetCount = 1;
    auto pipeline = ctx.device->createGraphicsPipeline(pipelineDesc);
    auto readback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(Size * Size * 4));

    ctx.commandList->begin();
    ctx.commandList->setFramebuffer(framebuffer.get());
    ctx.commandList->setGraphicsPipelineLayout(layout.get());
    ctx.commandList->setPipeline(pipeline.get());
    ctx.commandList->setViewports(RenderViewport(0.0f, 0.0f, float(Size), float(Size)));
    ctx.commandList->setScissors(RenderRect(0, 0, Size, Size));
    ctx.commandList->clearColor(0, RenderColor(1.0f, 0.0f, 0.0f, 1.0f));
    ctx.commandList->drawInstanced(3, 1, 0, 0);
    ctx.commandList->setFramebuffer(nullptr);
    ctx.commandList->copyTextureRegion(RenderTextureCopyLocation::PlacedFootprint(readback.get(), RenderFormat::R8G8B8A8_UNORM, Size, Size, 1, Size), RenderTextureCopyLocation::Subresource(color.get()));
    ctx.execute();

    const uint32_t *pixels = static_cast<const uint32_t *>(readback->map());
    const uint32_t Green = 0xFF00FF00;
    const uint32_t center = pixels[(Size / 2) * Size + Size / 2];
    char detail[64];
    snprintf(detail, sizeof(detail), "center %08X", center);
    check(center == Green, "a pixel shader's depth export without a depth target is dropped, its color drawn", detail);
    readback->unmap();
}

// An indexed draw with a triangle strip pipeline: WebGPU refuses it unless the pipeline was built with the index
// buffer's format, so plume builds a variant for it. The strip's quad has to cover the target.
static void checkIndexedTriangleStrip(Context &ctx) {
    const uint32_t Size = 64;
    auto color = ctx.device->createTexture(RenderTextureDesc::ColorTarget(Size, Size, RenderFormat::R8G8B8A8_UNORM));
    const RenderTexture *colorTargets[] = { color.get() };
    auto framebuffer = ctx.device->createFramebuffer(RenderFramebufferDesc(colorTargets, 1));
    auto layout = ctx.device->createPipelineLayout(RenderPipelineLayoutDesc(nullptr, 0, nullptr, 0));
    auto vertexShader = ctx.device->createShader(StripShader, strlen(StripShader), "vs", RenderShaderFormat::WGSL);
    auto pixelShader = ctx.device->createShader(StripShader, strlen(StripShader), "fs", RenderShaderFormat::WGSL);
    RenderGraphicsPipelineDesc pipelineDesc;
    pipelineDesc.pipelineLayout = layout.get();
    pipelineDesc.vertexShader = vertexShader.get();
    pipelineDesc.pixelShader = pixelShader.get();
    pipelineDesc.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_STRIP;
    pipelineDesc.renderTargetFormat[0] = RenderFormat::R8G8B8A8_UNORM;
    pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
    pipelineDesc.renderTargetCount = 1;
    auto pipeline = ctx.device->createGraphicsPipeline(pipelineDesc);

    const uint16_t indices[4] = { 0, 1, 2, 3 };
    auto indexBuffer = ctx.device->createBuffer(RenderBufferDesc::IndexBuffer(sizeof(indices), RenderHeapType::UPLOAD));
    memcpy(indexBuffer->map(), indices, sizeof(indices));
    indexBuffer->unmap();
    const RenderIndexBufferView indexView(RenderBufferReference(indexBuffer.get()), sizeof(indices), RenderFormat::R16_UINT);
    auto readback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(Size * Size * 4));

    ctx.commandList->begin();
    ctx.commandList->setFramebuffer(framebuffer.get());
    ctx.commandList->setGraphicsPipelineLayout(layout.get());
    ctx.commandList->setPipeline(pipeline.get());
    ctx.commandList->setViewports(RenderViewport(0.0f, 0.0f, float(Size), float(Size)));
    ctx.commandList->setScissors(RenderRect(0, 0, Size, Size));
    ctx.commandList->clearColor(0, RenderColor(1.0f, 0.0f, 0.0f, 1.0f));
    ctx.commandList->setIndexBuffer(&indexView);
    ctx.commandList->drawIndexedInstanced(4, 1, 0, 0, 0);
    ctx.commandList->setFramebuffer(nullptr);
    ctx.commandList->copyTextureRegion(RenderTextureCopyLocation::PlacedFootprint(readback.get(), RenderFormat::R8G8B8A8_UNORM, Size, Size, 1, Size), RenderTextureCopyLocation::Subresource(color.get()));
    ctx.execute();

    const uint32_t *pixels = static_cast<const uint32_t *>(readback->map());
    const uint32_t Green = 0xFF00FF00;
    const uint32_t corners[4] = { pixels[1 * Size + 1], pixels[1 * Size + Size - 2], pixels[(Size - 2) * Size + 1], pixels[(Size - 2) * Size + Size - 2] };
    char detail[96];
    snprintf(detail, sizeof(detail), "corners %08X %08X %08X %08X", corners[0], corners[1], corners[2], corners[3]);
    check((corners[0] == Green) && (corners[1] == Green) && (corners[2] == Green) && (corners[3] == Green), "an indexed draw with a triangle strip pipeline (16-bit indices)", detail);
    readback->unmap();
}

// Draws from one vertex buffer and one index buffer at different offsets, as re:Blue draws from its rings: plume binds
// each from where it starts to the buffer's end and draws a later view a whole number of vertices (or indices) on
// through baseVertex (firstIndex) instead of binding again. Four quads, one per quarter of the target: the second
// folded, the third folded with a base vertex of its own, the fourth at an offset that isn't a whole vertex on (so it is
// bound again).
static void checkVertexAndIndexOffsets(Context &ctx) {
    const uint32_t Size = 64;
    auto color = ctx.device->createTexture(RenderTextureDesc::ColorTarget(Size, Size, RenderFormat::R8G8B8A8_UNORM));
    const RenderTexture *colorTargets[] = { color.get() };
    auto framebuffer = ctx.device->createFramebuffer(RenderFramebufferDesc(colorTargets, 1));
    auto layout = ctx.device->createPipelineLayout(RenderPipelineLayoutDesc(nullptr, 0, nullptr, 0));
    auto vertexShader = ctx.device->createShader(VertexColorShader, strlen(VertexColorShader), "vs", RenderShaderFormat::WGSL);
    auto pixelShader = ctx.device->createShader(VertexColorShader, strlen(VertexColorShader), "fs", RenderShaderFormat::WGSL);
    const RenderInputSlot inputSlot(0, 12, RenderInputSlotClassification::PER_VERTEX_DATA);
    const RenderInputElement inputElements[] = {
        RenderInputElement("POSITION", 0, 0, RenderFormat::R32G32_FLOAT, 0, 0),
        RenderInputElement("COLOR", 0, 1, RenderFormat::R8G8B8A8_UNORM, 0, 8),
    };
    RenderGraphicsPipelineDesc pipelineDesc;
    pipelineDesc.pipelineLayout = layout.get();
    pipelineDesc.vertexShader = vertexShader.get();
    pipelineDesc.pixelShader = pixelShader.get();
    pipelineDesc.inputSlots = &inputSlot;
    pipelineDesc.inputSlotsCount = 1;
    pipelineDesc.inputElements = inputElements;
    pipelineDesc.inputElementsCount = 2;
    pipelineDesc.renderTargetFormat[0] = RenderFormat::R8G8B8A8_UNORM;
    pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
    pipelineDesc.renderTargetCount = 1;
    auto pipeline = ctx.device->createGraphicsPipeline(pipelineDesc);

    // The quads' vertices, 12 bytes each: three quads one after another, the fourth 4 bytes past a whole vertex.
    struct Vertex { float x, y; uint8_t r, g, b, a; };
    static_assert(sizeof(Vertex) == 12);
    const uint32_t QuadOffsets[4] = { 0, 48, 96, 196 };
    const float Left[4] = { -1.0f, 0.0f, -1.0f, 0.0f };
    const float Bottom[4] = { 0.0f, 0.0f, -1.0f, -1.0f };
    const uint8_t Colors[4][4] = { { 255, 0, 0, 255 }, { 0, 255, 0, 255 }, { 0, 0, 255, 255 }, { 255, 255, 255, 255 } };
    auto vertexBuffer = ctx.device->createBuffer(RenderBufferDesc::VertexBuffer(256, RenderHeapType::UPLOAD));
    uint8_t *vertexBytes = static_cast<uint8_t *>(vertexBuffer->map());
    memset(vertexBytes, 0, 256);
    for (uint32_t q = 0; q < 4; q++) {
        for (uint32_t v = 0; v < 4; v++) {
            const Vertex vertex = { Left[q] + float(v & 1u), Bottom[q] + float(v >> 1u), Colors[q][0], Colors[q][1], Colors[q][2], Colors[q][3] };
            memcpy(vertexBytes + QuadOffsets[q] + v * sizeof(Vertex), &vertex, sizeof(Vertex));
        }
    }
    vertexBuffer->unmap();

    const uint16_t quadIndices[6] = { 0, 1, 2, 2, 1, 3 };
    auto indexBuffer = ctx.device->createBuffer(RenderBufferDesc::IndexBuffer(4 * sizeof(quadIndices), RenderHeapType::UPLOAD));
    uint8_t *indexBytes = static_cast<uint8_t *>(indexBuffer->map());
    for (uint32_t q = 0; q < 4; q++) {
        memcpy(indexBytes + q * sizeof(quadIndices), quadIndices, sizeof(quadIndices));
    }
    indexBuffer->unmap();
    auto readback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(Size * Size * 4));

    // (vertex view offset, base vertex) per quad: the third reads from the second's view, 4 vertices on.
    const uint32_t ViewOffsets[4] = { 0, 48, 48, 196 };
    const int32_t BaseVertices[4] = { 0, 0, 4, 0 };
    ctx.commandList->begin();
    ctx.commandList->setFramebuffer(framebuffer.get());
    ctx.commandList->setGraphicsPipelineLayout(layout.get());
    ctx.commandList->setPipeline(pipeline.get());
    ctx.commandList->setViewports(RenderViewport(0.0f, 0.0f, float(Size), float(Size)));
    ctx.commandList->setScissors(RenderRect(0, 0, Size, Size));
    ctx.commandList->clearColor(0, RenderColor(0.0f, 0.0f, 0.0f, 1.0f));
    for (uint32_t q = 0; q < 4; q++) {
        const RenderVertexBufferView vertexView(RenderBufferReference(vertexBuffer.get(), ViewOffsets[q]), 48);
        ctx.commandList->setVertexBuffers(0, &vertexView, 1, &inputSlot);
        const RenderIndexBufferView indexView(RenderBufferReference(indexBuffer.get(), q * sizeof(quadIndices)), sizeof(quadIndices), RenderFormat::R16_UINT);
        ctx.commandList->setIndexBuffer(&indexView);
        ctx.commandList->drawIndexedInstanced(6, 1, 0, BaseVertices[q], 0);
    }
    ctx.commandList->setFramebuffer(nullptr);
    ctx.commandList->copyTextureRegion(RenderTextureCopyLocation::PlacedFootprint(readback.get(), RenderFormat::R8G8B8A8_UNORM, Size, Size, 1, Size), RenderTextureCopyLocation::Subresource(color.get()));
    ctx.execute();

    const uint32_t *pixels = static_cast<const uint32_t *>(readback->map());
    // Quarter centers, top left first: red, green, blue, white.
    const uint32_t seen[4] = { pixels[16 * Size + 16], pixels[16 * Size + 48], pixels[48 * Size + 16], pixels[48 * Size + 48] };
    const uint32_t want[4] = { 0xFF0000FF, 0xFF00FF00, 0xFFFF0000, 0xFFFFFFFF };
    char detail[96];
    snprintf(detail, sizeof(detail), "quarters %08X %08X %08X %08X", seen[0], seen[1], seen[2], seen[3]);
    check((seen[0] == want[0]) && (seen[1] == want[1]) && (seen[2] == want[2]) && (seen[3] == want[3]),
          "draws from one vertex and index buffer at different offsets, folded or bound again", detail);
    readback->unmap();
}

// A storage root descriptor on a buffer one word long: plume rounded its binding down to 16 bytes, to nothing, and
// the browser then refused the frame's commands.
static void checkWordStorageRootDescriptor(Context &ctx) {
    const uint32_t Size = 64;
    auto color = ctx.device->createTexture(RenderTextureDesc::ColorTarget(Size, Size, RenderFormat::R8G8B8A8_UNORM));
    const RenderTexture *colorTargets[] = { color.get() };
    auto framebuffer = ctx.device->createFramebuffer(RenderFramebufferDesc(colorTargets, 1));
    const RenderRootDescriptorDesc rootDesc(0, 0, RenderRootDescriptorType::UNORDERED_ACCESS);
    RenderPipelineLayoutDesc layoutDesc;
    layoutDesc.rootDescriptorDescs = &rootDesc;
    layoutDesc.rootDescriptorDescsCount = 1;
    auto layout = ctx.device->createPipelineLayout(layoutDesc);
    auto vertexShader = ctx.device->createShader(WordCounterShader, strlen(WordCounterShader), "vs", RenderShaderFormat::WGSL);
    auto pixelShader = ctx.device->createShader(WordCounterShader, strlen(WordCounterShader), "fs", RenderShaderFormat::WGSL);
    RenderGraphicsPipelineDesc pipelineDesc;
    pipelineDesc.pipelineLayout = layout.get();
    pipelineDesc.vertexShader = vertexShader.get();
    pipelineDesc.pixelShader = pixelShader.get();
    pipelineDesc.renderTargetFormat[0] = RenderFormat::R8G8B8A8_UNORM;
    pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
    pipelineDesc.renderTargetCount = 1;
    auto pipeline = ctx.device->createGraphicsPipeline(pipelineDesc);

    auto zero = ctx.device->createBuffer(RenderBufferDesc::UploadBuffer(sizeof(uint32_t)));
    memset(zero->map(), 0, sizeof(uint32_t));
    zero->unmap();
    auto counter = ctx.device->createBuffer(RenderBufferDesc::DefaultBuffer(sizeof(uint32_t), RenderBufferFlag::STORAGE | RenderBufferFlag::UNORDERED_ACCESS));
    auto readback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(sizeof(uint32_t)));

    ctx.commandList->begin();
    ctx.commandList->copyBufferRegion(counter.get(), zero.get(), sizeof(uint32_t));
    ctx.commandList->setFramebuffer(framebuffer.get());
    ctx.commandList->setGraphicsPipelineLayout(layout.get());
    ctx.commandList->setPipeline(pipeline.get());
    ctx.commandList->setViewports(RenderViewport(0.0f, 0.0f, float(Size), float(Size)));
    ctx.commandList->setScissors(RenderRect(0, 0, Size, Size));
    ctx.commandList->setGraphicsRootDescriptor(RenderBufferReference(counter.get()), 0);
    ctx.commandList->drawInstanced(3, 1, 0, 0);
    ctx.commandList->setFramebuffer(nullptr);
    ctx.commandList->copyBufferRegion(readback.get(), counter.get(), sizeof(uint32_t));
    ctx.execute();

    const uint32_t counted = static_cast<const uint32_t *>(readback->map())[0];
    char detail[64];
    snprintf(detail, sizeof(detail), "%u fragments counted", counted);
    check(counted == Size * Size, "a storage root descriptor on a buffer one word long", detail);
    readback->unmap();
}

// A compute shader writes each texel of a 64x64 rgba8unorm storage texture with its own coordinates, and the
// texture comes back through a READBACK buffer.
static void checkStorageTexture(Context &ctx) {
    const uint32_t Size = 64;
    const RenderDescriptorRange ranges[] = { RenderDescriptorRange(RenderDescriptorRangeType::READ_WRITE_TEXTURE, 0, 1) };
    const RenderDescriptorSetDesc setDesc(ranges, 1);
    auto layout = ctx.device->createPipelineLayout(RenderPipelineLayoutDesc(nullptr, 0, &setDesc, 1));
    auto shader = ctx.device->createShader(StorageTextureShader, strlen(StorageTextureShader), "main", RenderShaderFormat::WGSL);
    auto pipeline = ctx.device->createComputePipeline(RenderComputePipelineDesc(layout.get(), shader.get(), 8, 8, 1));
    auto texture = ctx.device->createTexture(RenderTextureDesc::Texture2D(Size, Size, 1, RenderFormat::R8G8B8A8_UNORM, RenderTextureFlag::STORAGE | RenderTextureFlag::UNORDERED_ACCESS));
    auto readback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(Size * Size * 4));
    auto set = ctx.device->createDescriptorSet(setDesc);
    set->setTexture(0, texture.get(), RenderTextureLayout::GENERAL);

    ctx.commandList->begin();
    ctx.commandList->setPipeline(pipeline.get());
    ctx.commandList->setComputePipelineLayout(layout.get());
    ctx.commandList->setComputeDescriptorSet(set.get(), 0);
    ctx.commandList->dispatch(Size / 8, Size / 8, 1);
    ctx.commandList->copyTextureRegion(RenderTextureCopyLocation::PlacedFootprint(readback.get(), RenderFormat::R8G8B8A8_UNORM, Size, Size, 1, Size), RenderTextureCopyLocation::Subresource(texture.get()));
    ctx.execute();

    const uint32_t *texels = static_cast<const uint32_t *>(readback->map());
    uint32_t wrong = 0;
    for (uint32_t y = 0; y < Size; y++) {
        for (uint32_t x = 0; x < Size; x++) {
            wrong += (texels[y * Size + x] != (0xFFFF0000U | (y << 8) | x)) ? 1 : 0;
        }
    }

    char detail[160];
    snprintf(detail, sizeof(detail), "(5,9) %08X (63,63) %08X, %u of %u texels wrong", texels[9 * Size + 5], texels[Size * Size - 1], wrong, Size * Size);
    check(wrong == 0, "an rgba8unorm storage texture written by a compute shader", detail);
    readback->unmap();
}

// Full clears to red and depth 1, then green rectangles, depth 0.25 over the bottom half (asking for the stencil too,
// as clearDepthStencil's defaults do, which D32_FLOAT hasn't got), and a blue triangle at
// depth 0.5 tested LESS over everything: blue on top, red and green kept below, and the depth it wrote is 0.5, which
// it only is if the clears gave the draw its viewport back.
static void checkRectangleClears(Context &ctx) {
    const uint32_t Size = 64;
    auto color = ctx.device->createTexture(RenderTextureDesc::ColorTarget(Size, Size, RenderFormat::R8G8B8A8_UNORM));
    auto depth = ctx.device->createTexture(RenderTextureDesc::DepthTarget(Size, Size, RenderFormat::D32_FLOAT));
    const RenderTexture *colorTargets[] = { color.get() };
    auto framebuffer = ctx.device->createFramebuffer(RenderFramebufferDesc(colorTargets, 1, depth.get()));
    auto layout = ctx.device->createPipelineLayout(RenderPipelineLayoutDesc());
    auto vertexShader = ctx.device->createShader(DrawShader, strlen(DrawShader), "vs", RenderShaderFormat::WGSL);
    auto pixelShader = ctx.device->createShader(DrawShader, strlen(DrawShader), "fs", RenderShaderFormat::WGSL);
    RenderGraphicsPipelineDesc pipelineDesc;
    pipelineDesc.pipelineLayout = layout.get();
    pipelineDesc.vertexShader = vertexShader.get();
    pipelineDesc.pixelShader = pixelShader.get();
    pipelineDesc.depthEnabled = true;
    pipelineDesc.depthWriteEnabled = true;
    pipelineDesc.depthFunction = RenderComparisonFunction::LESS;
    pipelineDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
    pipelineDesc.renderTargetFormat[0] = RenderFormat::R8G8B8A8_UNORM;
    pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
    pipelineDesc.renderTargetCount = 1;
    auto pipeline = ctx.device->createGraphicsPipeline(pipelineDesc);
    auto colorReadback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(Size * Size * 4));
    auto depthReadback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(Size * Size * 4));

    const RenderRect greenRects[] = { RenderRect(8, 8, 24, 24), RenderRect(40, 40, 56, 56) };
    const RenderRect bottomHalf(0, Size / 2, Size, Size);
    ctx.commandList->begin();
    ctx.commandList->setFramebuffer(framebuffer.get());
    ctx.commandList->setGraphicsPipelineLayout(layout.get());
    ctx.commandList->setPipeline(pipeline.get());
    ctx.commandList->setViewports(RenderViewport(0.0f, 0.0f, float(Size), float(Size)));
    ctx.commandList->setScissors(RenderRect(0, 0, Size, Size));
    ctx.commandList->clearColor(0, RenderColor(1.0f, 0.0f, 0.0f, 1.0f));
    ctx.commandList->clearDepth(true, 1.0f);
    ctx.commandList->clearColor(0, RenderColor(0.0f, 1.0f, 0.0f, 1.0f), greenRects, 2);
    ctx.commandList->clearDepthStencil(true, true, 0.25f, 0, &bottomHalf, 1);
    ctx.commandList->drawInstanced(3, 1, 0, 0);
    ctx.commandList->setFramebuffer(nullptr);
    ctx.commandList->copyTextureRegion(RenderTextureCopyLocation::PlacedFootprint(colorReadback.get(), RenderFormat::R8G8B8A8_UNORM, Size, Size, 1, Size), RenderTextureCopyLocation::Subresource(color.get()));
    ctx.commandList->copyTextureRegion(RenderTextureCopyLocation::PlacedFootprint(depthReadback.get(), RenderFormat::D32_FLOAT, Size, Size, 1, Size), RenderTextureCopyLocation::Subresource(depth.get()));
    ctx.execute();

    const uint32_t *pixels = static_cast<const uint32_t *>(colorReadback->map());
    const float *depths = static_cast<const float *>(depthReadback->map());
    auto pixel = [&](uint32_t x, uint32_t y) { return pixels[y * Size + x]; };
    auto depthAt = [&](uint32_t x, uint32_t y) { return depths[y * Size + x]; };
    const uint32_t Red = 0xFF0000FF, Green = 0xFF00FF00, Blue = 0xFFFF0000;
    char detail[160];
    snprintf(detail, sizeof(detail), "(16,16) %08X (48,48) %08X (4,60) %08X (60,4) %08X", pixel(16, 16), pixel(48, 48), pixel(4, 60), pixel(60, 4));
    check((pixel(48, 48) == Green) && (pixel(4, 60) == Red) && (pixel(39, 39) == Red) && (pixel(56, 56) == Red), "color rectangles cleared, the rest kept", detail);
    check((pixel(16, 16) == Blue) && (pixel(60, 4) == Blue) && (pixel(48, 48) == Green), "a draw after them, blocked where the depth rectangle was cleared", detail);
    snprintf(detail, sizeof(detail), "top %.3f, bottom %.3f", depthAt(10, 10), depthAt(10, 50));
    check((std::fabs(depthAt(10, 10) - 0.5f) < 1e-4f) && (std::fabs(depthAt(10, 50) - 0.25f) < 1e-4f), "depth: the draw's 0.5 above the cleared 0.25", detail);
    colorReadback->unmap();
    depthReadback->unmap();
}

// The formats re:Blue's plume adds: a D24_UNORM_S8_UINT depth target (depth24plus-stencil8) and an R11G11B10_FLOAT
// color target, cleared to (1, 0.5, 0.25) with depth 1, then depth 0.25 over the bottom half, and the blue triangle at
// depth 0.5 tested LESS: blue above, the clear color kept below. WebGPU can't copy depth24plus out, so the depth shows
// only through the draw it blocks. R11G11B10_FLOAT renders only with rg11b10ufloat-renderable.
static void checkReBlueFormats(Context &ctx) {
    const uint32_t Size = 64;
    const bool renderable = ctx.device->getSampleCountsSupported(RenderFormat::R11G11B10_FLOAT) != 0;
    const RenderFormat colorFormat = renderable ? RenderFormat::R11G11B10_FLOAT : RenderFormat::R8G8B8A8_UNORM;
    auto color = ctx.device->createTexture(RenderTextureDesc::ColorTarget(Size, Size, colorFormat));
    auto depth = ctx.device->createTexture(RenderTextureDesc::DepthTarget(Size, Size, RenderFormat::D24_UNORM_S8_UINT));
    const RenderTexture *colorTargets[] = { color.get() };
    auto framebuffer = ctx.device->createFramebuffer(RenderFramebufferDesc(colorTargets, 1, depth.get()));
    auto layout = ctx.device->createPipelineLayout(RenderPipelineLayoutDesc());
    auto vertexShader = ctx.device->createShader(DrawShader, strlen(DrawShader), "vs", RenderShaderFormat::WGSL);
    auto pixelShader = ctx.device->createShader(DrawShader, strlen(DrawShader), "fs", RenderShaderFormat::WGSL);
    RenderGraphicsPipelineDesc pipelineDesc;
    pipelineDesc.pipelineLayout = layout.get();
    pipelineDesc.vertexShader = vertexShader.get();
    pipelineDesc.pixelShader = pixelShader.get();
    pipelineDesc.depthEnabled = true;
    pipelineDesc.depthWriteEnabled = true;
    pipelineDesc.depthFunction = RenderComparisonFunction::LESS;
    pipelineDesc.depthTargetFormat = RenderFormat::D24_UNORM_S8_UINT;
    pipelineDesc.renderTargetFormat[0] = colorFormat;
    pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
    pipelineDesc.renderTargetCount = 1;
    auto pipeline = ctx.device->createGraphicsPipeline(pipelineDesc);
    auto readback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(Size * Size * 4));

    const RenderRect bottomHalf(0, Size / 2, Size, Size);
    ctx.commandList->begin();
    ctx.commandList->setFramebuffer(framebuffer.get());
    ctx.commandList->setGraphicsPipelineLayout(layout.get());
    ctx.commandList->setPipeline(pipeline.get());
    ctx.commandList->setViewports(RenderViewport(0.0f, 0.0f, float(Size), float(Size)));
    ctx.commandList->setScissors(RenderRect(0, 0, Size, Size));
    ctx.commandList->clearColor(0, RenderColor(1.0f, 0.5f, 0.25f, 1.0f));
    ctx.commandList->clearDepthStencil(true, true, 1.0f, 0);
    ctx.commandList->clearDepthStencil(true, true, 0.25f, 0, &bottomHalf, 1);
    ctx.commandList->drawInstanced(3, 1, 0, 0);
    ctx.commandList->setFramebuffer(nullptr);
    ctx.commandList->copyTextureRegion(RenderTextureCopyLocation::PlacedFootprint(readback.get(), colorFormat, Size, Size, 1, Size), RenderTextureCopyLocation::Subresource(color.get()));
    ctx.execute();

    const uint32_t *pixels = static_cast<const uint32_t *>(readback->map());
    const uint32_t top = pixels[10 * Size + 10], bottom = pixels[50 * Size + 10];
    // R11G11B10_FLOAT packs R and G as 6e5 floats (bias 15) in bits 0-10 and 11-21, and B as a 5e5 float in 22-31:
    // 1.0 is 0x3C0 (11 bits) or 0x1E0 (10 bits), 0.5 is 0x380, and 0.25 is 0x1A0 (10 bits).
    const uint32_t Blue = renderable ? (0x1E0u << 22) : 0xFFFF0000u;
    const uint32_t Cleared = renderable ? (0x3C0u | (0x380u << 11) | (0x1A0u << 22)) : 0xFF4080FFu;
    char detail[160];
    snprintf(detail, sizeof(detail), "%s, top %08X bottom %08X", renderable ? "R11G11B10_FLOAT" : "R8G8B8A8_UNORM (no rg11b10ufloat-renderable)", top, bottom);
    check((top == Blue) && (bottom == Cleared), "D24_UNORM_S8_UINT depth blocking a draw, into an R11G11B10_FLOAT target", detail);
    readback->unmap();
}

// Root descriptors, which re:Blue binds its constant buffers and a counter with: two constant buffers and a storage
// buffer in group 0 (their register space), set to other offsets of one buffer for each of four draws in one pass,
// each into the quarter of the target its first instance picks. The quarters come out red, green, magenta and cyan,
// the sum of the two blocks each draw was given, and every fragment counted once through the storage buffer.
static void checkRootDescriptors(Context &ctx) {
    const uint32_t Size = 64;
    auto color = ctx.device->createTexture(RenderTextureDesc::ColorTarget(Size, Size, RenderFormat::R8G8B8A8_UNORM));
    const RenderTexture *colorTargets[] = { color.get() };
    auto framebuffer = ctx.device->createFramebuffer(RenderFramebufferDesc(colorTargets, 1));
    const RenderRootDescriptorDesc rootDescs[] = {
        RenderRootDescriptorDesc(0, 0, RenderRootDescriptorType::CONSTANT_BUFFER),
        RenderRootDescriptorDesc(1, 0, RenderRootDescriptorType::CONSTANT_BUFFER),
        RenderRootDescriptorDesc(2, 0, RenderRootDescriptorType::UNORDERED_ACCESS)
    };
    RenderPipelineLayoutDesc layoutDesc;
    layoutDesc.rootDescriptorDescs = rootDescs;
    layoutDesc.rootDescriptorDescsCount = 3;
    auto layout = ctx.device->createPipelineLayout(layoutDesc);
    auto vertexShader = ctx.device->createShader(RootDescriptorsShader, strlen(RootDescriptorsShader), "vs", RenderShaderFormat::WGSL);
    auto pixelShader = ctx.device->createShader(RootDescriptorsShader, strlen(RootDescriptorsShader), "fs", RenderShaderFormat::WGSL);
    RenderGraphicsPipelineDesc pipelineDesc;
    pipelineDesc.pipelineLayout = layout.get();
    pipelineDesc.vertexShader = vertexShader.get();
    pipelineDesc.pixelShader = pixelShader.get();
    pipelineDesc.renderTargetFormat[0] = RenderFormat::R8G8B8A8_UNORM;
    pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
    pipelineDesc.renderTargetCount = 1;
    auto pipeline = ctx.device->createGraphicsPipeline(pipelineDesc);

    // Blocks 256 bytes apart: red, green, nothing, blue.
    auto constants = ctx.device->createBuffer(RenderBufferDesc::UploadBuffer(4096, RenderBufferFlag::CONSTANT));
    float *blocks = static_cast<float *>(constants->map());
    memset(blocks, 0, 4096);
    const float colors[4][4] = { { 1.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 1.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f, 0.0f } };
    for (uint32_t i = 0; i < 4; i++) {
        memcpy(blocks + i * 64, colors[i], sizeof(colors[i]));
    }

    constants->unmap();
    auto zeros = ctx.device->createBuffer(RenderBufferDesc::UploadBuffer(256));
    memset(zeros->map(), 0, 256);
    zeros->unmap();
    auto counter = ctx.device->createBuffer(RenderBufferDesc::DefaultBuffer(256, RenderBufferFlag::STORAGE | RenderBufferFlag::UNORDERED_ACCESS));
    auto colorReadback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(Size * Size * 4));
    auto counterReadback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(256));

    const uint64_t firstOffsets[4] = { 0, 256, 0, 256 };
    const uint64_t secondOffsets[4] = { 512, 512, 768, 768 };
    ctx.commandList->begin();
    ctx.commandList->copyBufferRegion(counter.get(), zeros.get(), 256);
    ctx.commandList->setFramebuffer(framebuffer.get());
    ctx.commandList->setGraphicsPipelineLayout(layout.get());
    ctx.commandList->setPipeline(pipeline.get());
    ctx.commandList->setViewports(RenderViewport(0.0f, 0.0f, float(Size), float(Size)));
    ctx.commandList->setScissors(RenderRect(0, 0, Size, Size));
    ctx.commandList->setGraphicsRootDescriptor(RenderBufferReference(counter.get()), 2);
    for (uint32_t i = 0; i < 4; i++) {
        ctx.commandList->setGraphicsRootDescriptor(RenderBufferReference(constants.get(), firstOffsets[i]), 0);
        ctx.commandList->setGraphicsRootDescriptor(RenderBufferReference(constants.get(), secondOffsets[i]), 1);
        ctx.commandList->drawInstanced(6, 1, 0, i);
    }

    ctx.commandList->setFramebuffer(nullptr);
    ctx.commandList->copyTextureRegion(RenderTextureCopyLocation::PlacedFootprint(colorReadback.get(), RenderFormat::R8G8B8A8_UNORM, Size, Size, 1, Size), RenderTextureCopyLocation::Subresource(color.get()));
    ctx.commandList->copyBufferRegion(counterReadback.get(), counter.get(), 256);
    ctx.execute();

    const uint32_t *pixels = static_cast<const uint32_t *>(colorReadback->map());
    const uint32_t row = (Size / 2) * Size;
    const uint32_t quarters[4] = { pixels[row + 8], pixels[row + 24], pixels[row + 40], pixels[row + 56] };
    const uint32_t counted = static_cast<const uint32_t *>(counterReadback->map())[0];
    const uint32_t Red = 0xFF0000FF, Green = 0xFF00FF00, Magenta = 0xFFFF00FF, Cyan = 0xFFFFFF00;
    char detail[160];
    snprintf(detail, sizeof(detail), "quarters %08X %08X %08X %08X, %u fragments counted", quarters[0], quarters[1], quarters[2], quarters[3], counted);
    check((quarters[0] == Red) && (quarters[1] == Green) && (quarters[2] == Magenta) && (quarters[3] == Cyan) && (counted == Size * Size), "root descriptors: constant buffers at four offsets and a storage buffer", detail);
    colorReadback->unmap();
    counterReadback->unmap();
}

// markWritten(): an upload buffer that stays mapped sends, at the next submission, only the ranges marked written
// since the last (and the bytes between marked ranges close together: checkMarkedWritesMerged). The buffer is filled
// and copied whole first; then one range is rewritten and marked, another is scribbled on without being marked, and
// only the marked one may reach the GPU.
static void checkMarkedWrites(Context &ctx) {
    const uint32_t Size = 1024;
    auto upload = ctx.device->createBuffer(RenderBufferDesc::UploadBuffer(Size));
    auto target = ctx.device->createBuffer(RenderBufferDesc::DefaultBuffer(Size));
    auto readback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(Size));
    uint8_t *mapped = static_cast<uint8_t *>(upload->map());
    for (uint32_t i = 0; i < Size; i++) {
        mapped[i] = uint8_t(i);
    }

    upload->markWritten(RenderRange(0, Size));
    ctx.commandList->begin();
    ctx.commandList->copyBufferRegion(target.get(), upload.get(), Size);
    ctx.execute();

    memset(mapped + 256, 0xAA, 16);
    upload->markWritten(RenderRange(256, 272));
    memset(mapped + 512, 0x55, 16);  // not marked: must not be sent
    ctx.commandList->begin();
    ctx.commandList->copyBufferRegion(target.get(), upload.get(), Size);
    ctx.commandList->copyBufferRegion(readback.get(), target.get(), Size);
    ctx.execute();

    const uint8_t *bytes = static_cast<const uint8_t *>(readback->map());
    const bool marked = (bytes[256] == 0xAA) && (bytes[271] == 0xAA) && (bytes[272] == 16);
    const bool unmarked = (bytes[512] == 0) && (bytes[527] == 15);
    const bool rest = (bytes[0] == 0) && (bytes[255] == 255) && (bytes[1023] == 255);
    char detail[160];
    snprintf(detail, sizeof(detail), "marked %02X..%02X, unmarked %02X..%02X, ends %02X %02X", bytes[256], bytes[271], bytes[512], bytes[527], bytes[0], bytes[1023]);
    check(marked && unmarked && rest, "a mapped upload buffer sends only the ranges marked written", detail);
    readback->unmap();
    upload->unmap();
}

// Marked ranges close together go as one write, with the bytes between them; ranges far apart don't carry what lies
// between. Two ranges 240 bytes apart (a draw's constants, aligned) send the bytes between too: what the caller wrote
// there on the backend itself, what the GPU already had through the device-thread proxy (which hands the backend only
// the marked ranges). A third 20 KB further on (more than WebGPUBuffer::MarkedWriteMergeGap) leaves an unmarked
// scribble before it where it was.
static void checkMarkedWritesMerged(Context &ctx) {
    const uint32_t Size = 64 * 1024;
    auto upload = ctx.device->createBuffer(RenderBufferDesc::UploadBuffer(Size));
    auto target = ctx.device->createBuffer(RenderBufferDesc::DefaultBuffer(Size));
    auto readback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(Size));
    uint8_t *mapped = static_cast<uint8_t *>(upload->map());
    memset(mapped, 0x11, Size);
    upload->markWritten(RenderRange(0, Size));
    ctx.commandList->begin();
    ctx.commandList->copyBufferRegion(target.get(), upload.get(), Size);
    ctx.execute();

    memset(mapped + 256, 0xAA, 16);
    upload->markWritten(RenderRange(256, 272));
    memset(mapped + 300, 0x55, 16);  // between two marked ranges 240 bytes apart
    memset(mapped + 512, 0xBB, 16);
    upload->markWritten(RenderRange(512, 528));
    memset(mapped + 20000, 0x66, 16);  // over 16 KB from either: stays on the calling side
    memset(mapped + 40000, 0xCC, 16);
    upload->markWritten(RenderRange(40000, 40016));
    ctx.commandList->begin();
    ctx.commandList->copyBufferRegion(target.get(), upload.get(), Size);
    ctx.commandList->copyBufferRegion(readback.get(), target.get(), Size);
    ctx.execute();

    const uint8_t *bytes = static_cast<const uint8_t *>(readback->map());
    const bool marked = (bytes[256] == 0xAA) && (bytes[527] == 0xBB) && (bytes[40015] == 0xCC);
    const bool between = (bytes[300] == bytes[315]) && ((bytes[300] == 0x55) || (bytes[300] == 0x11));
    const bool far = (bytes[20000] == 0x11) && (bytes[20015] == 0x11);
    const bool rest = (bytes[0] == 0x11) && (bytes[528] == 0x11) && (bytes[Size - 1] == 0x11);
    char detail[160];
    snprintf(detail, sizeof(detail), "marked %02X %02X %02X, between %02X, far %02X, rest %02X %02X", bytes[256], bytes[527], bytes[40015], bytes[300], bytes[20000], bytes[0], bytes[Size - 1]);
    check(marked && between && far && rest, "marked ranges close together sent as one, far ones apart", detail);
    readback->unmap();
    upload->unmap();
}

// The same through the device-thread proxy for an upload buffer it leaves mapped at the backend's memory (16 MiB and
// up, as re:Blue's constant chunks): the proxy holds the marks until the next execution and hands them over then, as
// one job (plume_device_thread.cpp, DTBuffer::markWritten). Ranges that touch are merged; an unmarked scribble far
// from any mark isn't sent; and a mark not sent yet when the buffer is unmapped is dropped, as the backend drops its
// own at unmap, so only the range unmap() names goes.
static void checkMarkedWritesLargeBuffer(Context &ctx) {
    const uint32_t Size = 16 * 1024 * 1024;
    auto upload = ctx.device->createBuffer(RenderBufferDesc::UploadBuffer(Size));
    auto target = ctx.device->createBuffer(RenderBufferDesc::DefaultBuffer(Size));
    auto readback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(Size));
    uint8_t *mapped = static_cast<uint8_t *>(upload->map());
    memset(mapped, 0x11, Size);
    upload->markWritten(RenderRange(0, Size));
    ctx.commandList->begin();
    ctx.commandList->copyBufferRegion(target.get(), upload.get(), Size);
    ctx.execute();
    // The caller writes this buffer's backend memory itself, which the device thread sends when it replays an execution,
    // and waitForCommandFence() waits only for the executions queued before the last wait (one frame in flight): a
    // second wait, so the first execution's whole-buffer write is done before the scribble below.
    ctx.queue->waitForCommandFence(ctx.fence.get());

    memset(mapped + 256, 0xAA, 16);
    upload->markWritten(RenderRange(256, 272));
    memset(mapped + 272, 0xBB, 16);
    upload->markWritten(RenderRange(272, 288));  // touches the last: kept as one
    memset(mapped + 1048576, 0x55, 16);         // not marked, far from any mark: must not be sent
    memset(mapped + 2097152, 0xCC, 16);
    upload->markWritten(RenderRange(2097152, 2097168));
    ctx.commandList->begin();
    ctx.commandList->copyBufferRegion(target.get(), upload.get(), Size);
    ctx.commandList->copyBufferRegion(readback.get(), target.get(), Size);
    ctx.execute();

    const uint8_t *bytes = static_cast<const uint8_t *>(readback->map());
    const bool marked = (bytes[256] == 0xAA) && (bytes[271] == 0xAA) && (bytes[272] == 0xBB) && (bytes[287] == 0xBB) && (bytes[2097152] == 0xCC);
    const bool unmarked = (bytes[1048576] == 0x11) && (bytes[1048591] == 0x11);
    const bool rest = (bytes[0] == 0x11) && (bytes[288] == 0x11) && (bytes[Size - 1] == 0x11);
    char detail[200];
    snprintf(detail, sizeof(detail), "marked %02X %02X %02X, unmarked %02X, rest %02X %02X %02X", bytes[256], bytes[272], bytes[2097152], bytes[1048576], bytes[0], bytes[288], bytes[Size - 1]);
    check(marked && unmarked && rest, "a large mapped upload buffer sends its marked ranges through the device thread", detail);
    readback->unmap();

    memset(mapped + 4096, 0xDD, 16);
    upload->markWritten(RenderRange(4096, 4112));  // marked, then unmapped before an execution: dropped
    memset(mapped + 8192, 0xEE, 16);
    const RenderRange written(8192, 8208);
    upload->unmap(0, &written);
    ctx.commandList->begin();
    ctx.commandList->copyBufferRegion(target.get(), upload.get(), Size);
    ctx.commandList->copyBufferRegion(readback.get(), target.get(), Size);
    ctx.execute();
    bytes = static_cast<const uint8_t *>(readback->map());
    snprintf(detail, sizeof(detail), "unmapped range %02X, mark dropped at unmap %02X", bytes[8192], bytes[4096]);
    check((bytes[8192] == 0xEE) && (bytes[4096] == 0x11), "unmap sends the range it names, not marks left pending", detail);
    readback->unmap();
}

// Kept, since unconfiguring the canvas when it goes would clear it.
// A pipeline built in the background before it is drawn is built for a layout draws with its pipeline layout resolved
// to. After a draw with a single-sampled texture, a multisampled shader's pipeline must not be built for that layout
// (WebGPU refuses it: re:Blue logged a dozen such failures in a stage), and a draw with a multisampled texture then
// builds and draws it right.
static void checkMultisampledBackgroundBuilds(Context &ctx) {
    const uint32_t Size = 64; // a readback's rows are 256 bytes apart
    const RenderFormat Format = RenderFormat::R8G8B8A8_UNORM;
    if ((ctx.device->getSampleCountsSupported(Format) & RenderSampleCount::COUNT_4) == 0) {
        check(true, "a multisampled shader built in the background only for a multisampled layout", "skipped: no 4x MSAA");
        return;
    }

    const RenderDescriptorRange ranges[] = { RenderDescriptorRange(RenderDescriptorRangeType::TEXTURE, 0, 1) };
    const RenderDescriptorSetDesc setDesc(ranges, 1);
    auto layout = ctx.device->createPipelineLayout(RenderPipelineLayoutDesc(nullptr, 0, &setDesc, 1));
    auto pipelineFor = [&](const char *source, bool background) {
        auto vertexShader = ctx.device->createShader(source, strlen(source), "vs", RenderShaderFormat::WGSL);
        auto pixelShader = ctx.device->createShader(source, strlen(source), "fs", RenderShaderFormat::WGSL);
        RenderGraphicsPipelineDesc pipelineDesc;
        pipelineDesc.pipelineLayout = layout.get();
        pipelineDesc.vertexShader = vertexShader.get();
        pipelineDesc.pixelShader = pixelShader.get();
        pipelineDesc.renderTargetFormat[0] = Format;
        pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
        pipelineDesc.renderTargetCount = 1;
        pipelineDesc.buildInBackground = background;
        return ctx.device->createGraphicsPipeline(pipelineDesc);
    };

    auto target = ctx.device->createTexture(RenderTextureDesc::ColorTarget(Size, Size, Format));
    const RenderTexture *targets[] = { target.get() };
    auto framebuffer = ctx.device->createFramebuffer(RenderFramebufferDesc(targets, 1));
    auto red = ctx.device->createTexture(RenderTextureDesc::ColorTarget(Size, Size, Format));
    const RenderTexture *redTargets[] = { red.get() };
    auto redFramebuffer = ctx.device->createFramebuffer(RenderFramebufferDesc(redTargets, 1));
    RenderMultisampling multisampling;
    multisampling.sampleCount = RenderSampleCount::COUNT_4;
    auto green = ctx.device->createTexture(RenderTextureDesc::ColorTarget(Size, Size, Format, multisampling));
    const RenderTexture *greenTargets[] = { green.get() };
    auto greenFramebuffer = ctx.device->createFramebuffer(RenderFramebufferDesc(greenTargets, 1));
    auto singleSet = ctx.device->createDescriptorSet(setDesc);
    singleSet->setTexture(0, red.get(), RenderTextureLayout::SHADER_READ);
    auto multiSet = ctx.device->createDescriptorSet(setDesc);
    multiSet->setTexture(0, green.get(), RenderTextureLayout::SHADER_READ);
    auto single = pipelineFor(SingleSampledReadShader, false);

    // A draw with the single-sampled texture: the layout draws have resolved to.
    ctx.commandList->begin();
    ctx.commandList->setFramebuffer(redFramebuffer.get());
    ctx.commandList->clearColor(0, RenderColor(1.0f, 0.0f, 0.0f, 1.0f));
    ctx.commandList->setFramebuffer(greenFramebuffer.get());
    ctx.commandList->clearColor(0, RenderColor(0.0f, 1.0f, 0.0f, 1.0f));
    ctx.commandList->setFramebuffer(framebuffer.get());
    ctx.commandList->setGraphicsPipelineLayout(layout.get());
    ctx.commandList->setPipeline(single.get());
    ctx.commandList->setGraphicsDescriptorSet(singleSet.get(), 0);
    ctx.commandList->setViewports(RenderViewport(0.0f, 0.0f, float(Size), float(Size)));
    ctx.commandList->setScissors(RenderRect(0, 0, Size, Size));
    ctx.commandList->drawInstanced(3, 1, 0, 0);
    ctx.commandList->setFramebuffer(nullptr);
    auto singleReadback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(Size * Size * 4));
    ctx.commandList->copyTextureRegion(RenderTextureCopyLocation::PlacedFootprint(singleReadback.get(), Format, Size, Size, 1, Size), RenderTextureCopyLocation::Subresource(target.get()));
    ctx.execute();
    const uint32_t singleCenter = static_cast<const uint32_t *>(singleReadback->map())[(Size / 2) * Size + Size / 2];
    singleReadback->unmap();

    // A multisampled pipeline created now, to build in the background: ready once whatever build it started is done.
    const uint64_t failedBefore = WebGPUFailedBackgroundBuilds();
    auto multi = pipelineFor(MultisampledReadShader, true);
    auto waitUntilReady = [&]() {
        for (uint32_t i = 0; (i < 200) && !multi->isReady(); i++) {
#ifdef __EMSCRIPTEN_PTHREADS__
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
#else
            emscripten_sleep(10);
#endif
        }
    };
    waitUntilReady();

    // A draw with the multisampled texture, twice: the first, with a layout the pipeline isn't built for yet, starts
    // its build and draws nothing (a background pipeline is never built in line); the second draws.
    auto readback = ctx.device->createBuffer(RenderBufferDesc::ReadbackBuffer(Size * Size * 4));
    for (int pass = 0; pass < 2; pass++) {
        ctx.commandList->begin();
        ctx.commandList->setFramebuffer(framebuffer.get());
        ctx.commandList->setGraphicsPipelineLayout(layout.get());
        ctx.commandList->setPipeline(multi.get());
        ctx.commandList->setGraphicsDescriptorSet(multiSet.get(), 0);
        ctx.commandList->setViewports(RenderViewport(0.0f, 0.0f, float(Size), float(Size)));
        ctx.commandList->setScissors(RenderRect(0, 0, Size, Size));
        ctx.commandList->drawInstanced(3, 1, 0, 0);
        ctx.commandList->setFramebuffer(nullptr);
        ctx.commandList->copyTextureRegion(RenderTextureCopyLocation::PlacedFootprint(readback.get(), Format, Size, Size, 1, Size), RenderTextureCopyLocation::Subresource(target.get()));
        ctx.execute();
        waitUntilReady();
    }

    const uint64_t failed = WebGPUFailedBackgroundBuilds() - failedBefore;

    const uint32_t center = static_cast<const uint32_t *>(readback->map())[(Size / 2) * Size + Size / 2];
    readback->unmap();
    const uint32_t Green = 0xFF00FF00;
    char detail[128];
    snprintf(detail, sizeof(detail), "%llu background builds refused, single-sampled draw %08X, multisampled %08X", static_cast<unsigned long long>(failed), singleCenter, center);
    check((failed == 0) && (singleCenter == 0xFF0000FF) && (center == Green), "a multisampled shader built in the background only for a multisampled layout", detail);
}

static std::unique_ptr<RenderSwapChain> swapChain;

// Presents 30 frames, each cleared to the summary color, and times them.
// Synthetic uncaptured errors on the real device, on the page's main thread (which owns it), each kind once and then
// enough validation errors to pass the log's cap; the page's side returns a bitmask of what went wrong (0: all right).
static void checkUncapturedErrors() {
    const int failed = MAIN_THREAD_EM_ASM_INT({
        const device = Module['preinitializedWebGPUDevice'];
        const errors = Module['plumeWebGPUErrors'];
        if (!device || !errors || typeof GPUOutOfMemoryError === 'undefined' || typeof GPUUncapturedErrorEvent === 'undefined') {
            return 1;
        }

        const before = { ...errors };
        const seen = [];
        const hookBefore = Module['plumeWebGPUOutOfMemory'];
        Module['plumeWebGPUOutOfMemory'] = (message) => seen.push(message);
        const logged = [];
        const consoleError = console.error;
        console.error = (...args) => logged.push(args.join(' '));
        const fire = (error) => device.dispatchEvent(new GPUUncapturedErrorEvent('uncapturederror', { error }));
        let bad = 0;
        try {
            fire(new GPUOutOfMemoryError('synthetic: a texture too big'));
            fire(new GPUValidationError('synthetic: a bad binding'));
            fire(new GPUInternalError('synthetic: internal'));
            if ((errors.outOfMemory !== before.outOfMemory + 1) || (errors.validation !== before.validation + 1) || (errors.internal !== before.internal + 1)) bad |= 2;
            if ((seen.length !== 1) || (seen[0] !== 'synthetic: a texture too big')) bad |= 4;
            if (!logged.some((line) => line.startsWith('WebGPU out of memory: synthetic'))) bad |= 8;
            for (let i = 0; i < 100; i++) fire(new GPUValidationError('synthetic: repeated'));
            if (errors.validation !== before.validation + 101) bad |= 16;
            if (logged.length > 50) bad |= 32;
            Module['plumeWebGPUOutOfMemory'] = () => { throw new Error('a page hook that throws'); };
            fire(new GPUOutOfMemoryError('synthetic: again'));
            if (errors.outOfMemory !== before.outOfMemory + 2) bad |= 64;
        } catch (e) {
            bad |= 128;
        } finally {
            console.error = consoleError;
            Module['plumeWebGPUOutOfMemory'] = hookBefore;
        }
        return bad;
    });

    char detail[96];
    snprintf(detail, sizeof(detail), "failed checks mask %d (1: no device or no error classes)", failed);
    check(failed == 0, "uncaught errors counted by kind, out of memory handed to the page, the log capped", failed ? detail : "");
}

static void checkPresent(Context &ctx) {
    swapChain = ctx.queue->createSwapChain(RenderSwapChainDesc("#canvas", RenderFormat::B8G8R8A8_UNORM, 2));
    swapChain->resize();
    const RenderColor summary = (passed == checked) ? RenderColor(0.0f, 0.6f, 0.2f) : RenderColor(0.8f, 0.0f, 0.0f);
    const uint32_t Frames = 30;
    uint32_t presented = 0;
    const auto start = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < Frames; i++) {
        uint32_t textureIndex = 0;
        if (!swapChain->acquireTexture(nullptr, &textureIndex)) {
            continue;
        }

        const RenderTexture *target = swapChain->getTexture(textureIndex);
        auto framebuffer = ctx.device->createFramebuffer(RenderFramebufferDesc(&target, 1));
        ctx.commandList->begin();
        ctx.commandList->setFramebuffer(framebuffer.get());
        ctx.commandList->clearColor(0, summary);
        ctx.commandList->setFramebuffer(nullptr);
        ctx.execute();
        presented += swapChain->present(textureIndex, nullptr, 0) ? 1 : 0;
    }

    const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const uint32_t refreshRate = swapChain->getRefreshRate();
    char detail[160];
    snprintf(detail, sizeof(detail), "%u frames in %.0f ms, refresh rate %u Hz", presented, elapsed, refreshRate);
#ifdef __EMSCRIPTEN_PTHREADS__
    check(presented == Frames, "presents through the device thread", detail);
#else
    const double expected = 1000.0 * Frames / refreshRate;
    check((presented == Frames) && (elapsed > 0.8 * expected) && (refreshRate >= 24), "present paced to animation frames", detail);
#endif
}

// Kept, like the swap chain.
static Context ctx;

static void runChecks(std::unique_ptr<RenderInterface> renderInterface) {
    ctx.renderInterface = std::move(renderInterface);
    ctx.device = ctx.renderInterface->createDevice();
    if (ctx.device == nullptr) {
        printf("FAIL no WebGPU device\n");
        return;
    }

    ctx.queue = ctx.device->createCommandQueue(RenderCommandListType::DIRECT);
    ctx.commandList = ctx.queue->createCommandList();
    ctx.fence = ctx.device->createCommandFence();
#ifdef __EMSCRIPTEN_PTHREADS__
    printf("this build runs the checks on a thread of their own, through the device thread\n");
#else
    printf("this build %s wait (emscripten_has_asyncify() = %d)\n", emscripten_has_asyncify() ? "can" : "can't", emscripten_has_asyncify());
#endif
    checkFormattedBufferAndReadback(ctx);
    checkPushConstantsWithFourSets(ctx);
    checkPushConstantsAcrossDraws(ctx);
    checkDepthExportWithoutDepthTarget(ctx);
    checkIndexedTriangleStrip(ctx);
    checkVertexAndIndexOffsets(ctx);
    checkWordStorageRootDescriptor(ctx);
    checkStorageTexture(ctx);
    checkRectangleClears(ctx);
    checkReBlueFormats(ctx);
    checkRootDescriptors(ctx);
    checkMarkedWrites(ctx);
    checkMarkedWritesMerged(ctx);
    checkMarkedWritesLargeBuffer(ctx);
    checkMultisampledBackgroundBuilds(ctx);
    checkUncapturedErrors();
    checkPresent(ctx);
    printf("plume WebGPU checks: %u of %u passed\n", passed, checked);
}

int main(int argc, char *argv[]) {
#ifdef __EMSCRIPTEN_PTHREADS__
    // This is the page's main thread, which owns the device: it goes back to its event loop and runs the device's work.
    auto renderInterface = CreateDeviceThreadInterface(CreateEmscriptenDeviceThread(pthread_self()), []() { return CreateWebGPUInterface(); });
    std::thread([renderInterface = std::move(renderInterface)]() mutable { runChecks(std::move(renderInterface)); }).detach();
#else
    runChecks(CreateWebGPUInterface());
#endif
    return 0;
}
