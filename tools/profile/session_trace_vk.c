/* Observes one benchmark device and one queue. Captures the exact recorded pipeline after
 * fusion and reads query pairs after public session_step has waited for the frame. */
#include "session_trace.h"
#include "backend.h"
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    char ops[256];
    int pipe;
    uint32_t gx, gy;
} dispatch;

typedef struct command_trace {
    VkCommandBuffer cmd;
    VkCommandPool owner_pool;
    VkQueryPool pool;
    dispatch *events;
    uint64_t *ticks;
    uint32_t count, capacity;
    bool submitted;
    struct command_trace *next;
} command_trace;

typedef struct {
    const vk_encoded_dispatch *enc;
    const velri_submit_item *items;
    uint32_t group_size;
} enc_label;

static velri_backend_device *device;
static const velri_backend_vtable *real_vk_vtable;
static PFN_vkCmdDispatch real_dispatch;
static PFN_vkCmdDispatchIndirect real_dispatch_ind;
static PFN_vkCmdBindPipeline real_bind;
static PFN_vkCmdPushConstants real_push_const;
static PFN_vkBeginCommandBuffer real_begin;
static PFN_vkEndCommandBuffer real_end;
static PFN_vkAllocateCommandBuffers real_alloc_cmds;
static PFN_vkDestroyCommandPool real_destroy_cmd_pool;
static PFN_vkQueueSubmit2 real_submit2;
static PFN_vkDestroyDevice real_destroy;
static PFN_vkCreateQueryPool create_pool;
static PFN_vkDestroyQueryPool destroy_pool;
static PFN_vkCmdResetQueryPool reset_pool;
static PFN_vkCmdWriteTimestamp write_time;
static PFN_vkGetQueryPoolResults read_results;
static command_trace *commands;
static float ns_per_tick;
static uint64_t tick_mask;
static const velri_submit_item *active_items;
static const velri_submit_item *submit_items;
static uint32_t submit_count;
static uint32_t group_size, batch_remaining, capture_count, pending_stages;
static bool in_capture;
static enc_label *labels;
static uint32_t num_labels, labels_cap;
static int pipeline;

static void collect_command(command_trace *c);
static void populate_labels(const velri_submit_item *items, uint32_t num_items,
                            const vk_encoded_dispatch *enc, uint32_t num_enc);
static const enc_label *find_label_for_ptr(const void *ptr);

static command_trace *find_command(VkCommandBuffer cmd) {
    for (command_trace *c = commands; c; c = c->next)
        if (c->cmd == cmd) return c;
    return NULL;
}

static command_trace *get_or_create_command(VkCommandBuffer cmd) {
    command_trace *c = find_command(cmd);
    if (!c) {
        c = calloc(1, sizeof(*c));
        if (!c) trace_fail("allocating query batch");
        c->cmd = cmd;
        c->next = commands;
        commands = c;
    }
    return c;
}

static void free_command_trace(VkDevice vk, command_trace *c) {
    if (c->pool) destroy_pool(vk, c->pool, NULL);
    free(c->events);
    free(c->ticks);
    free(c);
}

static VkResult VKAPI_CALL alloc_cmds(VkDevice vk, const VkCommandBufferAllocateInfo *info,
                                      VkCommandBuffer *out) {
    VkResult res = real_alloc_cmds(vk, info, out);
    if (res == VK_SUCCESS && info && out) {
        for (uint32_t i = 0; i < info->commandBufferCount; ++i) {
            command_trace *c = get_or_create_command(out[i]);
            c->owner_pool = info->commandPool;
            c->count = 0;
            c->submitted = false;
        }
    }
    return res;
}

static void VKAPI_CALL destroy_cmd_pool(VkDevice vk, VkCommandPool pool,
                                        const VkAllocationCallbacks *callbacks) {
    if (pool != VK_NULL_HANDLE) {
        command_trace **pp = &commands;
        while (*pp) {
            command_trace *c = *pp;
            if (c->owner_pool == pool) {
                *pp = c->next;
                free_command_trace(vk, c);
            } else {
                pp = &c->next;
            }
        }
    }
    real_destroy_cmd_pool(vk, pool, callbacks);
}

static VkResult VKAPI_CALL begin(VkCommandBuffer cmd, const VkCommandBufferBeginInfo *info) {
    command_trace *c = get_or_create_command(cmd);
    if (c->submitted) {
        collect_command(c);
    }
    c->count = 0;
    c->submitted = false;
    active_items = NULL;
    group_size = 0U;
    if (!in_capture && submit_items && submit_count > 0U && device) {
        for (uint32_t i = 0U; i < VK_CMD_RING_SIZE; ++i) {
            if (device->ring[i].cmd == cmd && device->ring[i].enc_scratch) {
                const vk_encoded_dispatch *enc = device->ring[i].enc_scratch;
                uint32_t cap = device->ring[i].enc_scratch_cap;
                uint32_t item_idx = 0U, num_enc = 0U;
                while (num_enc < cap && item_idx < submit_count) {
                    uint32_t cons = enc[num_enc].consumed;
                    if (cons == 0U) break;
                    item_idx += cons;
                    ++num_enc;
                }
                populate_labels(submit_items, submit_count, enc, num_enc);
                break;
            }
        }
    }
    return real_begin(cmd, info);
}

static VkResult VKAPI_CALL end_cmd(VkCommandBuffer cmd) {
    active_items = NULL;
    group_size = 0U;
    num_labels = 0U;
    pending_stages = 0U;
    if (!in_capture) batch_remaining = 0U;
    return real_end(cmd);
}

static void VKAPI_CALL bind(VkCommandBuffer cmd, VkPipelineBindPoint bp, VkPipeline p) {
    int found = -4; /* External/custom op pipeline (outside built-in 0..PIPE_COUNT-1). */
    for (int i = 0; i < PIPE_COUNT; ++i) {
        if (velri_vk_load_pipe(device, i) == p) {
            found = i;
            break;
        }
    }
    pipeline = found;
    active_items = NULL;
    group_size = 0U;
    real_bind(cmd, bp, p);
}

static void VKAPI_CALL push_const(VkCommandBuffer cmd, VkPipelineLayout layout,
                                  VkShaderStageFlags stage_flags, uint32_t offset, uint32_t size,
                                  const void *values) {
    const enc_label *lbl = find_label_for_ptr(values);
    if (lbl) {
        active_items = lbl->items;
        group_size = lbl->group_size;
    } else {
        active_items = NULL;
        group_size = 0U;
    }
    real_push_const(cmd, layout, stage_flags, offset, size, values);
}

static command_trace *reserve(VkCommandBuffer cmd) {
    command_trace *c = get_or_create_command(cmd);
    if (!c->count) {
        uint32_t est = in_capture ? capture_count : batch_remaining;
        if (est > (UINT32_MAX / 2U - 16U) / VK_MAX_DISPATCH_STAGES)
            trace_fail("command buffer exceeds timestamp index range");
        uint32_t capacity = est * VK_MAX_DISPATCH_STAGES + 16U;
        if (pending_stages <= UINT32_MAX / 2U - 16U && pending_stages + 16U > capacity) {
            capacity = pending_stages + 16U;
        }
        if (capacity < 8192U) capacity = 8192U;
        if (capacity > c->capacity) {
            if (c->pool) {
                destroy_pool(device->device, c->pool, NULL);
                c->pool = VK_NULL_HANDLE;
            }
            c->capacity = capacity; /* Includes empty bracket and optional logits readback. */
            c->ticks = realloc(c->ticks, 2U * c->capacity * sizeof(*c->ticks));
            c->events = realloc(c->events, c->capacity * sizeof(*c->events));
            VkQueryPoolCreateInfo info = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2U * c->capacity};
            if (!c->ticks || !c->events || create_pool(device->device, &info, NULL, &c->pool) != VK_SUCCESS)
                trace_fail("allocating GPU timestamp queries");
        }
        reset_pool(cmd, c->pool, 0, 2U * c->capacity);
    }
    return c;
}

/* Drain shader writes at a transfer-stage boundary before the closing GPU timestamp.
 * The next dispatch follows this diagnostic barrier; one empty pair records its idle cost. */
static void fence_commands(VkCommandBuffer cmd) {
    VkMemoryBarrier memory = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
    device->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &memory, 0, NULL, 0, NULL);
}

static dispatch *event_begin(command_trace *c) {
    if (c->count >= c->capacity) trace_fail("exceeded command query capacity");
    write_time(c->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->pool, 2U * c->count);
    return &c->events[c->count];
}

static void event_end(command_trace *c) {
    fence_commands(c->cmd);
    write_time(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->pool, 2U * c->count + 1U);
    ++c->count;
}

static void VKAPI_CALL measure(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z) {
    const bool want = in_capture || trace_active || (getenv("VELRI_TRACE_ALL") != NULL);
    if (!want) { real_dispatch(cmd, x, y, z); active_items = NULL; group_size = 0U; return; }
    command_trace *c = reserve(cmd);
    if (!c->count) {
        *event_begin(c) = (dispatch){.pipe = -2, .ops = "empty:0"};
        event_end(c);
    }
    const int eff_pipe = (pipeline >= 0 && pipeline < PIPE_COUNT) ? pipeline : -4;
    dispatch *e = event_begin(c);
    *e = (dispatch){.pipe = eff_pipe, .gx = x, .gy = y};
    if (active_items && group_size > 0U) trace_shape(e->ops, sizeof(e->ops), active_items, group_size);
    else snprintf(e->ops, sizeof(e->ops), "pipe:%d", eff_pipe);
    real_dispatch(cmd, x, y, z);
    event_end(c);
    active_items = NULL;
    group_size = 0U;
}

static void VKAPI_CALL measure_ind(VkCommandBuffer cmd, VkBuffer buf, VkDeviceSize off) {
    const bool want = in_capture || trace_active || (getenv("VELRI_TRACE_ALL") != NULL);
    if (!want) { real_dispatch_ind(cmd, buf, off); active_items = NULL; group_size = 0U; return; }
    command_trace *c = reserve(cmd);
    if (!c->count) {
        *event_begin(c) = (dispatch){.pipe = -2, .ops = "empty:0"};
        event_end(c);
    }
    const int eff_pipe = (pipeline >= 0 && pipeline < PIPE_COUNT) ? pipeline : -4;
    dispatch *e = event_begin(c);
    *e = (dispatch){.pipe = eff_pipe, .gx = 0, .gy = 0};
    if (active_items && group_size > 0U) trace_shape(e->ops, sizeof(e->ops), active_items, group_size);
    else snprintf(e->ops, sizeof(e->ops), "ind_pipe:%d", eff_pipe);
    real_dispatch_ind(cmd, buf, off);
    event_end(c);
    active_items = NULL;
    group_size = 0U;
}

void __real_velri_vk_record_readback(velri_backend_device *, VkCommandBuffer, VkBuffer,
                                     velri_io_range, VkBuffer);
void __wrap_velri_vk_record_readback(velri_backend_device *dev, VkCommandBuffer cmd, VkBuffer src,
                                     velri_io_range range, VkBuffer dst) {
    command_trace *c = find_command(cmd);
    if (c && c->count) {
        dispatch *event = event_begin(c);
        *event = (dispatch){.pipe = -3};
        snprintf(event->ops, sizeof(event->ops), "readback:%zu", range.bytes);
    }
    __real_velri_vk_record_readback(dev, cmd, src, range, dst);
    if (c && c->count) event_end(c);
}

static VkResult VKAPI_CALL submit2(VkQueue queue, uint32_t count, const VkSubmitInfo2 *info, VkFence fence) {
    if (trace_active) {
        for (uint32_t s = 0; s < count; ++s) {
            for (uint32_t i = 0; i < info[s].commandBufferInfoCount; ++i) {
                command_trace *c = find_command(info[s].pCommandBufferInfos[i].commandBuffer);
                if (!c || !c->count) continue;
                if (c->submitted) {
                    collect_command(c);
                }
            }
        }
    }
    VkResult res = real_submit2(queue, count, info, fence);
    if (trace_active && res == VK_SUCCESS) {
        for (uint32_t s = 0; s < count; ++s) {
            for (uint32_t i = 0; i < info[s].commandBufferInfoCount; ++i) {
                command_trace *c = find_command(info[s].pCommandBufferInfos[i].commandBuffer);
                if (!c || !c->count) continue;
                c->submitted = true;
            }
        }
    }
    return res;
}

static void collect_command(command_trace *c) {
    if (!c || !c->submitted) return;
    if (trace_active && c->count > 0U) {
        uint32_t n = 2U * c->count;
        if (read_results(device->device, c->pool, 0, n, n * sizeof(*c->ticks), c->ticks,
                         sizeof(*c->ticks),
                         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS)
            trace_fail("unavailable GPU timestamps after completed step");
        for (uint32_t i = 0; i < c->count; ++i) {
            const dispatch *e = &c->events[i];
            uint64_t dt = (c->ticks[2U * i + 1U] - c->ticks[2U * i]) & tick_mask;
            trace_sample(e->pipe, e->ops, (double)dt * ns_per_tick, e->gx, e->gy);
        }
    }
    c->submitted = false;
}

void trace_gpu_collect(void) {
    for (command_trace *c = commands; c; c = c->next) {
        collect_command(c);
    }
}

static void VKAPI_CALL destroy(VkDevice vk, const VkAllocationCallbacks *callbacks) {
    while (commands) {
        command_trace *next = commands->next;
        free_command_trace(vk, commands);
        commands = next;
    }
    free(labels);
    labels = NULL;
    num_labels = 0U;
    labels_cap = 0U;
    batch_remaining = 0U;
    capture_count = 0U;
    pending_stages = 0U;
    in_capture = false;
    active_items = NULL;
    group_size = 0U;
    real_destroy(vk, callbacks);
    device = NULL;
}

static void install(velri_backend_device *dev) {
    device = dev;
    VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    dev->inst.vkGetPhysicalDeviceProperties2(dev->phys, &props);
    ns_per_tick = props.properties.limits.timestampPeriod;
    uint32_t n = 0;
    dev->inst.vkGetPhysicalDeviceQueueFamilyProperties(dev->phys, &n, NULL);
    VkQueueFamilyProperties *q = calloc(n, sizeof(*q));
    if (!q) trace_fail("allocating queue properties");
    dev->inst.vkGetPhysicalDeviceQueueFamilyProperties(dev->phys, &n, q);
    uint32_t bits = q[dev->queue_family].timestampValidBits;
    free(q);
    if (!bits || bits > 64) trace_fail("compute queue lacks timestamps");
    tick_mask = UINT64_MAX >> (64U - bits);
#define LOAD(dest, name) do { dest = (PFN_##name)dev->inst.vkGetDeviceProcAddr(dev->device, #name); \
    if (!dest) trace_fail("missing " #name); } while (0)
    LOAD(create_pool, vkCreateQueryPool);
    LOAD(destroy_pool, vkDestroyQueryPool);
    LOAD(reset_pool, vkCmdResetQueryPool);
    LOAD(write_time, vkCmdWriteTimestamp);
    LOAD(read_results, vkGetQueryPoolResults);
#undef LOAD
    real_dispatch = dev->vkCmdDispatch; dev->vkCmdDispatch = measure;
    real_dispatch_ind = dev->vkCmdDispatchIndirect; dev->vkCmdDispatchIndirect = measure_ind;
    real_bind = dev->vkCmdBindPipeline; dev->vkCmdBindPipeline = bind;
    real_push_const = dev->vkCmdPushConstants; dev->vkCmdPushConstants = push_const;
    real_begin = dev->vkBeginCommandBuffer; dev->vkBeginCommandBuffer = begin;
    real_end = dev->vkEndCommandBuffer; dev->vkEndCommandBuffer = end_cmd;
    real_alloc_cmds = dev->vkAllocateCommandBuffers; dev->vkAllocateCommandBuffers = alloc_cmds;
    real_destroy_cmd_pool = dev->vkDestroyCommandPool; dev->vkDestroyCommandPool = destroy_cmd_pool;
    real_submit2 = dev->vkQueueSubmit2; dev->vkQueueSubmit2 = submit2;
    real_destroy = dev->vkDestroyDevice; dev->vkDestroyDevice = destroy;
}

static void ensure_installed(velri_backend_device *dev) {
    if (!dev) return;
    if (!device) {
        if (!dev->device) {
            velri_os_mutex_lock(dev->mtx);
            velri_status st = velri_vk_activate_locked(dev);
            velri_os_mutex_unlock(dev->mtx);
            if (st != VELRI_OK || !dev->device) return;
        }
        install(dev);
    }
    if (device != dev) trace_fail("expected a single GPU device");
}

static void record_label(const vk_encoded_dispatch *enc, const velri_submit_item *items,
                         uint32_t gsize) {
    if (!enc || !items) return;
    if (num_labels == labels_cap) {
        uint32_t ncap = labels_cap ? labels_cap * 2U : 512U;
        enc_label *nl = realloc(labels, (size_t)ncap * sizeof(*nl));
        if (!nl) trace_fail("allocating dispatch label table");
        labels = nl;
        labels_cap = ncap;
    }
    labels[num_labels++] = (enc_label){.enc = enc, .items = items, .group_size = gsize};
}

static const enc_label *find_label_for_ptr(const void *ptr) {
    if (!ptr || num_labels == 0U) return NULL;
    const uintptr_t sp = (uintptr_t)ptr;
    uint32_t lo = 0U, hi = num_labels;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2U;
        const uintptr_t base = (uintptr_t)&labels[mid].enc->stages[0];
        const uintptr_t end = (uintptr_t)&labels[mid].enc->stages[VK_MAX_DISPATCH_STAGES];
        if (sp < base) {
            hi = mid;
        } else if (sp >= end) {
            lo = mid + 1U;
        } else {
            return &labels[mid];
        }
    }
    return NULL;
}

static void populate_labels(const velri_submit_item *items, uint32_t num_items,
                            const vk_encoded_dispatch *enc, uint32_t num_enc) {
    num_labels = 0U;
    pending_stages = 0U;
    uint32_t item_idx = 0U;
    for (uint32_t e = 0U; e < num_enc; ++e) {
        pending_stages += enc[e].num_stages;
        uint32_t consumed = enc[e].consumed;
        if (consumed > 0U && items && item_idx < num_items) {
            uint32_t g = (consumed <= num_items - item_idx) ? consumed : (num_items - item_idx);
            record_label(&enc[e], &items[item_idx], g);
        }
        item_idx += consumed;
    }
    if (num_enc > batch_remaining) batch_remaining = num_enc;
}

void __real_velri_vk_record_encoded_dispatches(velri_backend_device *, VkCommandBuffer,
                                               const velri_submit_item *, uint32_t,
                                               const vk_encoded_dispatch *, uint32_t, uint64_t,
                                               size_t);
void __wrap_velri_vk_record_encoded_dispatches(velri_backend_device *dev, VkCommandBuffer cmd,
                                               const velri_submit_item *items, uint32_t num_items,
                                               const vk_encoded_dispatch *enc, uint32_t num_enc,
                                               uint64_t splitk_bda, size_t splitk_cap) {
    ensure_installed(dev);
    populate_labels(items, num_items, enc, num_enc);
    __real_velri_vk_record_encoded_dispatches(dev, cmd, items, num_items, enc, num_enc, splitk_bda,
                                              splitk_cap);
    num_labels = 0U;
    pending_stages = 0U;
}

static velri_status vk_submit_batch_wrap(velri_backend_device *dev, const velri_submit_item *items,
                                         uint32_t count, velri_completion **out_completion) {
    ensure_installed(dev);
    submit_items = items;
    submit_count = count;
    velri_status st = real_vk_vtable->submit_batch(dev, items, count, out_completion);
    submit_items = NULL;
    submit_count = 0U;
    return st;
}

static velri_status vk_submit_wrap(velri_backend_device *dev, const velri_submit_item *item,
                                   velri_completion **out_completion) {
    return vk_submit_batch_wrap(dev, item, 1U, out_completion);
}

static velri_status vk_capture_graph_wrap(velri_backend_device *dev, const velri_submit_item *items,
                                          uint32_t count, const velri_capture_readback *readback,
                                          const void **out_readback,
                                          velri_captured_graph **out_graph) {
    ensure_installed(dev);
    in_capture = true;
    capture_count = count;
    batch_remaining = count;
    num_labels = 0U;
    pending_stages = 0U;
    active_items = NULL;
    group_size = 0U;
    velri_status st =
        real_vk_vtable->capture_graph(dev, items, count, readback, out_readback, out_graph);
    in_capture = false;
    capture_count = 0U;
    batch_remaining = 0U;
    num_labels = 0U;
    pending_stages = 0U;
    active_items = NULL;
    group_size = 0U;
    return st;
}

const velri_backend_vtable *__real_velri_backend_vulkan_vtable(void);
const velri_backend_vtable *__wrap_velri_backend_vulkan_vtable(void) {
    static velri_backend_vtable copy;
    real_vk_vtable = __real_velri_backend_vulkan_vtable();
    copy = *real_vk_vtable;
    copy.submit = vk_submit_wrap;
    if (real_vk_vtable->submit_batch) copy.submit_batch = vk_submit_batch_wrap;
    if (real_vk_vtable->capture_graph) copy.capture_graph = vk_capture_graph_wrap;
    return &copy;
}
