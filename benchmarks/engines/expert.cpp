// Experimental provider for one immutable Inkling GGUF and one serial completion.
#include "adreno.hpp"
#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "gguf.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <memory>

namespace {
constexpr int width = 2304, hidden = 1152, slots = 8, owned = 66;
struct Input {
    int32_t ids[slots];
    float d[9];
    int32_t x[width];
};
struct Scratch {
    float gate[slots * width];
    int32_t aq[slots * hidden];
    float ad[slots * 36];
    float result[slots * width];
};
struct Layer {
    Adreno::Buffer w{};
    VkDescriptorSet set{};
    VkCommandBuffer cmd{};
    size_t bytes{}, down{};
    unsigned type{};
};
struct Engine {
    Adreno a;
    Layer layers[24];
    VkDescriptorPool pool{};
    bool pending = false;
    int submits = 0;
    Engine() {
        std::ifstream shader(std::getenv("EXPERT_SPV"), std::ios::binary | std::ios::ate);
        auto len = shader.tellg();
        if (len <= 0)
            throw std::runtime_error("shader missing");
        std::vector<uint32_t> code(size_t(len) / 4);
        shader.seekg(0);
        shader.read((char *)code.data(), len);
        const char *path = std::getenv("EXPERT_MODEL");
        std::ifstream f(path, std::ios::binary);
        auto file = gguf_init_from_file(path, {true, nullptr});
        if (!file)
            throw std::runtime_error("GGUF error");
        a.init(code, {4, sizeof(Input), sizeof(Scratch)});
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 72};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 24;
        pi.poolSizeCount = 1;
        pi.pPoolSizes = &ps;
        VK_TRY(vkCreateDescriptorPool(a.device, &pi, nullptr, &pool));
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(a.physical, &mp);
        VkPhysicalDeviceProperties prop;
        vkGetPhysicalDeviceProperties(a.physical, &prop);
        for (int i = 0; i < 24; i++) {
            auto &l = layers[i];
            auto prefix = "blk." + std::to_string(i) + ".ffn_";
            auto gi = gguf_find_tensor(file, (prefix + "gate_up_exps.weight").c_str());
            auto di = gguf_find_tensor(file, (prefix + "down_exps.weight").c_str());
            if (gi < 0 || di < 0 || gguf_get_tensor_type(file, gi) != GGML_TYPE_Q4_K)
                throw std::runtime_error("wrong gate format");
            auto downType = gguf_get_tensor_type(file, di);
            l.type = downType == GGML_TYPE_Q8_0 ? 8 : 5;
            if (downType != GGML_TYPE_Q8_0 && downType != GGML_TYPE_Q5_0)
                throw std::runtime_error("wrong down format");
            l.down = gguf_get_tensor_size(file, gi) / 128 * owned;
            l.bytes = l.down + gguf_get_tensor_size(file, di) / 128 * owned;
            if (l.bytes > prop.limits.maxStorageBufferRange)
                throw std::runtime_error("weight range too large");
            VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bc.size = l.bytes;
            bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            VK_TRY(vkCreateBuffer(a.device, &bc, nullptr, &l.w.handle));
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(a.device, l.w.handle, &req);
            unsigned mt = 0;
            // Prefer device-local coherent cached shared memory.
            for (; mt < mp.memoryTypeCount; mt++)
                if ((req.memoryTypeBits & (1u << mt)) && (mp.memoryTypes[mt].propertyFlags & 15) == 15)
                    break;
            if (mt == mp.memoryTypeCount)
                throw std::runtime_error("chosen Adreno memory unavailable");
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = mt;
            VK_TRY(vkAllocateMemory(a.device, &ai, nullptr, &l.w.memory));
            VK_TRY(vkBindBufferMemory(a.device, l.w.handle, l.w.memory, 0));
            VK_TRY(vkMapMemory(a.device, l.w.memory, 0, VK_WHOLE_SIZE, 0, &l.w.mapped));
            for (auto id : {gi, di}) {
                bool down = id == di;
                f.seekg(gguf_get_data_offset(file) + gguf_get_tensor_offset(file, id));
                if (!f.read((char *)l.w.mapped + (down ? l.down : 0), down ? l.bytes - l.down : l.down))
                    throw std::runtime_error("short weights");
            }
            VkDescriptorSetAllocateInfo ds{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ds.descriptorPool = pool;
            ds.descriptorSetCount = 1;
            ds.pSetLayouts = &a.layout;
            VK_TRY(vkAllocateDescriptorSets(a.device, &ds, &l.set));
            VkDescriptorBufferInfo infos[] = {{l.w.handle, 0, l.bytes},
                                              {a.buffers[1].handle, 0, sizeof(Input)},
                                              {a.buffers[2].handle, 0, sizeof(Scratch)}};
            for (unsigned j = 0; j < 3; j++) {
                VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                wr.dstSet = l.set;
                wr.dstBinding = j;
                wr.descriptorCount = 1;
                wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                wr.pBufferInfo = &infos[j];
                vkUpdateDescriptorSets(a.device, 1, &wr, 0, nullptr);
            }
            VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ca.commandPool = a.commands;
            ca.commandBufferCount = 1;
            VK_TRY(vkAllocateCommandBuffers(a.device, &ca, &l.cmd));
            VkCommandBufferBeginInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK_TRY(vkBeginCommandBuffer(l.cmd, &cb));
            vkCmdBindPipeline(l.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a.pipeline);
            vkCmdBindDescriptorSets(l.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a.pipe_layout, 0, 1, &l.set, 0,
                                    nullptr);
            for (unsigned stage = 0; stage < 3; stage++) {
                unsigned pc[] = {stage, unsigned(l.down), l.type};
                vkCmdPushConstants(l.cmd, a.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
                vkCmdDispatch(l.cmd, stage == 1 ? 36 : 2304, 8, 1);
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                mb.dstAccessMask = stage == 2 ? VK_ACCESS_HOST_READ_BIT
                                              : VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(l.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     stage == 2 ? VK_PIPELINE_STAGE_HOST_BIT
                                                : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 1, &mb, 0, nullptr, 0, nullptr);
            }
            VK_TRY(vkEndCommandBuffer(l.cmd));
        }
        gguf_free(file);
        std::fprintf(stderr, "Adreno experts 0..65 resident across 24 physical layers\n");
    }
    void start(int layer, const int *ids, const block_q8_K *q) {
        if (pending)
            throw std::runtime_error("unconsumed output");
        auto *in = (Input *)a.buffers[1].mapped;
        std::memcpy(in->ids, ids, sizeof(in->ids));
        for (int i = 0; i < 9; i++) {
            in->d[i] = q[i].d;
            for (int k = 0; k < 256; k++)
                in->x[i * 256 + k] = q[i].qs[k];
        }
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &layers[layer].cmd;
        VK_TRY(vkResetFences(a.device, 1, &a.fence));
        VK_TRY(vkQueueSubmit(a.queue, 1, &si, a.fence));
        pending = true;
        submits++;
    }
    void finish(const int *ids, float *out) {
        if (!pending)
            throw std::runtime_error("missing expert submission");
        VK_TRY(vkWaitForFences(a.device, 1, &a.fence, VK_TRUE, UINT64_MAX));
        pending = false;
        auto *s = (Scratch *)a.buffers[2].mapped;
        for (int i = 0; i < slots; i++)
            if (ids[i] < owned)
                std::memcpy(out + i * width, s->result + i * width, width * 4);
    }
    ~Engine() {
        vkDeviceWaitIdle(a.device);
        vkDestroyDescriptorPool(a.device, pool, nullptr);
        for (auto &l : layers) {
            vkUnmapMemory(a.device, l.w.memory);
            vkDestroyBuffer(a.device, l.w.handle, nullptr);
            vkFreeMemory(a.device, l.w.memory, nullptr);
        }
        std::fprintf(stderr, "expert GPU submissions=%d\n", submits);
    }
};
std::unique_ptr<Engine> engine;
} // namespace
extern "C" ggml_status ggml_graph_compute(ggml_cgraph *g, ggml_cplan *p) {
    static auto real = (decltype(&ggml_graph_compute))dlsym(RTLD_NEXT, "ggml_graph_compute");
    if (!engine && !getenv("EXPERT_AUDIT_ONLY") && ggml_graph_n_nodes(g) > 1000)
        engine = std::make_unique<Engine>();
    auto path = getenv("EXPERT_LOGITS");
    int token = -1;
    if (path && ggml_graph_n_nodes(g) > 1000) {
        auto first = ggml_graph_node(g, 0), last = ggml_graph_node(g, ggml_graph_n_nodes(g) - 1);
        if (first->op == GGML_OP_GET_ROWS && ggml_nelements(first->src[1]) == 1 &&
            !strcmp(last->name, "result_output") && last->type == GGML_TYPE_F32 &&
            ggml_nelements(last) == 200058) {
            // The graph allocator may reuse the input storage before the sampler runs.
            std::memcpy(&token, first->src[1]->data, sizeof(token));
        }
    }
    auto status = real(g, p);
    if (token >= 0 && status == GGML_STATUS_SUCCESS) {
        auto last = ggml_graph_node(g, ggml_graph_n_nodes(g) - 1);
        auto f = fopen(path, "ab");
        if (!f || fwrite(&token, 4, 1, f) != 1 || fwrite(last->data, ggml_nbytes(last), 1, f) != 1 ||
            fclose(f))
            std::abort();
    }
    return status;
}
extern "C" bool ggml_cpu_extra_compute_forward(ggml_compute_params *p, ggml_tensor *dst) {
    using F = bool (*)(ggml_compute_params *, ggml_tensor *);
    static auto real = (F)dlsym(RTLD_NEXT, "ggml_cpu_extra_compute_forward");
    if (!engine || p->use_ref || dst->op != GGML_OP_MUL_MAT_ID || dst->ne[0] != width ||
        dst->ne[1] != slots || ggml_nrows(dst) != slots)
        return real(p, dst);
    auto w = dst->src[0], x = dst->src[1], route = dst->src[2];
    int layer = -1;
    if (std::sscanf(w->name, "blk.%d.", &layer) != 1 || layer < 0 || layer >= 24)
        return real(p, dst);
    bool gate = strstr(w->name, ".ffn_gate_up_exps.weight") != nullptr;
    if (!gate && !strstr(w->name, ".ffn_down_exps.weight"))
        return real(p, dst);
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(dst) || route->nb[0] != 4 ||
        x->ne[0] != (gate ? width : hidden))
        std::abort();
    auto ids = (const int *)route->data;
    auto out = (float *)dst->data;
    auto dot = ggml_get_type_traits_cpu(w->type);
    alignas(64) char packed[sizeof(block_q8_K) * 9];
    if (gate) {
        ggml_get_type_traits_cpu(dot->vec_dot_type)->from_float((const float *)x->data, packed, width);
        if (p->ith == 0)
            engine->start(layer, ids, (const block_q8_K *)packed);
        ggml_barrier(p->threadpool);
    }
    int begin = width * p->ith / p->nth, end = width * (p->ith + 1) / p->nth;
    for (int i = 0; i < slots; i++) {
        if (ids[i] < owned) {
            if (gate)
                std::fill(out + i * width + begin, out + i * width + end, 0.f);
            continue;
        }
        if (!gate)
            ggml_get_type_traits_cpu(dot->vec_dot_type)
                ->from_float((const float *)((char *)x->data + i * x->nb[1]), packed, hidden);
        for (int row = begin; row < end; row++)
            dot->vec_dot(x->ne[0], out + i * width + row, 0,
                         (const char *)w->data + ids[i] * w->nb[2] + row * w->nb[1], 0, packed, 0, 1);
    }
    if (!gate && p->ith == 0)
        engine->finish(ids, out);
    return true;
}
