// src/models/qwen4exp/kernels/kv_stream_disk.cu - KV disk streaming kernels and host launchers.
#include "kv_stream_common.cuh"

namespace basalt::kernels {

namespace {

__device__ __forceinline__ unsigned long long disk_gtimer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void copy_vec16(void* dst, const void* src, int bytes, int lane, int stride) {
    uint4* d = reinterpret_cast<uint4*>(dst);
    const uint4* s = reinterpret_cast<const uint4*>(src);
    const int n = bytes >> 4;
    for (int i = lane; i < n; i += stride) d[i] = s[i];
}

__device__ void disk_prepare_part(const KvStreamMap& m, const KvDiskDev& d, int layer) {
    __shared__ int s_placed, s_overflow, s_disk_n, s_ring_n, s_invalid, s_already_failed;
    __shared__ int64_t s_flushed;
    if (threadIdx.x == 0) {
        s_placed = m.ctl[2];
        s_overflow = m.ctl[3];
    }
    __syncthreads();

    if (s_placed == 0 && s_overflow == 0) {
        if (threadIdx.x == 0) {
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 0;
            d.dev_ctl->wait_failed = 0;
        }
        return;
    }

    if (threadIdx.x == 0) {
        s_already_failed = d.doorbell->failed != 0 ? 1 : 0;
        s_flushed = d.flushed_blocks != nullptr ? *d.flushed_blocks : 0;
        s_disk_n = 0;
        s_ring_n = 0;
        s_invalid = 0;
    }
    __syncthreads();

    if (s_already_failed != 0) {
        if (threadIdx.x == 0) {
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 1;
            d.dev_ctl->wait_failed = 0;
        }
        return;
    }

    if (s_overflow != 0 || s_placed < 0 || s_placed > d.staging_blocks) {
        if (threadIdx.x == 0) {
            d.doorbell->active_seq = 0;
            d.doorbell->miss_count = 0;
            d.doorbell->failed = 1;
            __threadfence_system();
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 1;
            d.dev_ctl->wait_failed = 0;
        }
        return;
    }

    for (int i = (int) threadIdx.x; i < s_placed; i += (int) blockDim.x) {
        const int32_t blk = m.miss_block[i];
        const int32_t slot = m.miss_slot[i];
        if (blk < 0 || blk >= d.max_blocks || slot < 0) {
            atomicExch(&s_invalid, 1);
            continue;
        }
        if ((int64_t) blk < s_flushed) {
            const int idx = atomicAdd(&s_disk_n, 1);
            d.miss_blocks[idx] = blk;
            d.miss_slots[idx] = slot;
        } else {
            const int idx = atomicAdd(&s_ring_n, 1);
            d.ring_blocks[idx] = blk;
            d.ring_slots[idx] = slot;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (s_invalid != 0) {
            d.doorbell->active_seq = 0;
            d.doorbell->miss_count = 0;
            d.doorbell->failed = 1;
            __threadfence_system();
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 1;
            d.dev_ctl->wait_failed = 0;
            return;
        }
        uint64_t active_seq = 0;
        if (s_disk_n > 0) {
            const uint64_t seq = d.doorbell->gpu_seq + 1;
            d.doorbell->gpu_seq = seq;
            d.doorbell->active_seq = seq;
            d.doorbell->layer = (uint32_t) layer;
            d.doorbell->miss_count = (uint32_t) s_disk_n;
            __threadfence_system();
            d.doorbell->req_seq = seq;
            __threadfence_system();
            active_seq = seq;
        }
        d.dev_ctl->active_seq = active_seq;
        d.dev_ctl->ring_count = s_ring_n;
        d.dev_ctl->miss_count = s_disk_n;
        d.dev_ctl->prep_failed = 0;
        d.dev_ctl->wait_failed = 0;
    }
}

__global__ void __launch_bounds__(RT) resolve_disk_kernel(KvStreamMap m, KvDiskDev d, int layer,
                                                          const int32_t* __restrict__ ids,
                                                          const int32_t* __restrict__ steps, int cap, int page_size) {
    pdl_launch_dependents();
    pdl_wait();
    if (!resolve_part(m, ids + (long long) blockIdx.y * cap, steps + (long long) blockIdx.y * kStepCount, 1, cap,
                      page_size, (int) blockIdx.x, (int) gridDim.x, (int) (gridDim.x * gridDim.y)))
        return;
    __syncthreads();
    disk_prepare_part(m, d, layer);
}

__global__ void disk_ring_wait_kernel(QsaAttnPools slots, KvHostPools host, KvDiskDev d, unsigned long long* abort_word,
                                      unsigned long long timeout_ns) {
    pdl_launch_dependents();
    pdl_wait();
    // Read only immutable prepare fields; wait failures are written to wait_failed for disk_copy_staging_kernel.
    const int prep_failed = d.dev_ctl->prep_failed;
    const int n_ring = (prep_failed == 0) ? d.dev_ctl->ring_count : 0;
    if (n_ring > 0) {
        const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
        for (int idx = (int) blockIdx.x; idx < n_ring; idx += (int) gridDim.x) {
            const int64_t blk = (int64_t) d.ring_blocks[idx];
            const int64_t rblk = host.ring_blocks > 0 ? (blk % host.ring_blocks) : blk;
            const int64_t dslot = (int64_t) d.ring_slots[idx];
            copy_vec16(const_cast<int8_t*>(slots.k_q) + dslot * d.half_code_bytes,
                       host.k_q + rblk * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
            copy_vec16(const_cast<int8_t*>(slots.v_q) + dslot * d.half_code_bytes,
                       host.v_q + rblk * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
            copy_vec16(const_cast<uint16_t*>(slots.k_scale) + dslot * half_scale_elems,
                       host.k_scale + rblk * half_scale_elems, d.half_scale_bytes, (int) threadIdx.x,
                       (int) blockDim.x);
            copy_vec16(const_cast<uint16_t*>(slots.v_scale) + dslot * half_scale_elems,
                       host.v_scale + rblk * half_scale_elems, d.half_scale_bytes, (int) threadIdx.x,
                       (int) blockDim.x);
        }
        __syncthreads();
    }

    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (prep_failed != 0) {
        if (abort_word != nullptr) {
            *abort_word = wait_abort_code_of(kWaitHostRelease, 1, __LINE__, 0);
            __threadfence_system();
        }
        return;
    }
    const uint64_t target = d.dev_ctl->active_seq;
    if (target == 0) return;

    if (d.doorbell->failed != 0) {
        d.dev_ctl->wait_failed = 1;
        if (abort_word != nullptr) {
            *abort_word = wait_abort_code_of(kWaitHostRelease, 1, __LINE__, 0);
            __threadfence_system();
        }
        return;
    }
    const unsigned long long t0 = disk_gtimer_ns();
    while (d.doorbell->done_seq < target) {
        if (d.doorbell->failed != 0) {
            d.dev_ctl->wait_failed = 1;
            if (abort_word != nullptr) {
                *abort_word = wait_abort_code_of(kWaitHostRelease, 1, __LINE__, 0);
                __threadfence_system();
            }
            return;
        }
        const unsigned long long elapsed = disk_gtimer_ns() - t0;
        if (elapsed >= kWaitPollNs &&
            wait_give_up(abort_word, elapsed, timeout_ns, wait_abort_code_of(kWaitHostRelease, 0, __LINE__, 0))) {
            d.doorbell->failed = 1;
            d.dev_ctl->wait_failed = 1;
            __threadfence_system();
            return;
        }
        __nanosleep(1000);
    }
    __threadfence_system();
    if (d.doorbell->failed != 0) {
        d.dev_ctl->wait_failed = 1;
        if (abort_word != nullptr) {
            *abort_word = wait_abort_code_of(kWaitHostRelease, 2, __LINE__, 0);
            __threadfence_system();
        }
    }
}

__global__ void disk_copy_staging_kernel(QsaAttnPools slots, KvDiskDev d) {
    pdl_launch_dependents();
    pdl_wait();
    const KvDiskDevCtl ctl = *d.dev_ctl;
    const int n_disk = (ctl.prep_failed == 0 && ctl.wait_failed == 0) ? ctl.miss_count : 0;
    if (n_disk <= 0) return;
    const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
    for (int idx = (int) blockIdx.x; idx < n_disk; idx += (int) gridDim.x) {
        const int64_t dslot = (int64_t) d.miss_slots[idx];
        const uint8_t* src_codes = d.stage_codes + (int64_t) idx * kKvDiskPageBytes;
        const uint16_t* src_scales = d.stage_scales + (int64_t) idx * 2 * half_scale_elems;
        copy_vec16(const_cast<int8_t*>(slots.k_q) + dslot * d.half_code_bytes, src_codes, d.half_code_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<int8_t*>(slots.v_q) + dslot * d.half_code_bytes, src_codes + d.half_code_bytes,
                   d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(slots.k_scale) + dslot * half_scale_elems, src_scales, d.half_scale_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(slots.v_scale) + dslot * half_scale_elems, src_scales + half_scale_elems,
                   d.half_scale_bytes, (int) threadIdx.x, (int) blockDim.x);
    }
}

__global__ void disk_pack_stage_kernel(QsaAttnPools stage, int64_t stage_off, int64_t count, KvDiskDev d) {
    const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
    for (int64_t idx = (int64_t) blockIdx.x; idx < count; idx += (int64_t) gridDim.x) {
        const int64_t sslot = stage_off + idx;
        uint8_t* dst_codes = d.stage_codes + idx * kKvDiskPageBytes;
        uint16_t* dst_scales = d.stage_scales + idx * 2 * half_scale_elems;
        copy_vec16(dst_codes, stage.k_q + sslot * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x,
                   (int) blockDim.x);
        copy_vec16(dst_codes + d.half_code_bytes, stage.v_q + sslot * d.half_code_bytes, d.half_code_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(dst_scales, stage.k_scale + sslot * half_scale_elems, d.half_scale_bytes, (int) threadIdx.x,
                   (int) blockDim.x);
        copy_vec16(dst_scales + half_scale_elems, stage.v_scale + sslot * half_scale_elems, d.half_scale_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
    }
}

// Block idx of the staging buffers goes to stage block `stage_off + idx`, or to miss_slots[idx] when stage_off < 0.
__global__ void disk_unpack_stage_kernel(QsaAttnPools stage, int64_t stage_off, int64_t count, KvDiskDev d) {
    const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
    for (int64_t idx = (int64_t) blockIdx.x; idx < count; idx += (int64_t) gridDim.x) {
        const int64_t sslot = stage_off < 0 ? (int64_t) d.miss_slots[idx] : stage_off + idx;
        const uint8_t* src_codes = d.stage_codes + idx * kKvDiskPageBytes;
        const uint16_t* src_scales = d.stage_scales + idx * 2 * half_scale_elems;
        copy_vec16(const_cast<int8_t*>(stage.k_q) + sslot * d.half_code_bytes, src_codes, d.half_code_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<int8_t*>(stage.v_q) + sslot * d.half_code_bytes, src_codes + d.half_code_bytes,
                   d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(stage.k_scale) + sslot * half_scale_elems, src_scales, d.half_scale_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(stage.v_scale) + sslot * half_scale_elems, src_scales + half_scale_elems,
                   d.half_scale_bytes, (int) threadIdx.x, (int) blockDim.x);
    }
}

}  // namespace

void kv_stream_resolve_disk(KvStreamMap m, const QsaAttnPools& slots, const KvHostPools& host, const KvDiskDev& disk,
                            int layer, const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                            const QsaShapes& s, void* stream) {
    if (disk.doorbell == nullptr || disk.dev_ctl == nullptr || m.ctl == nullptr || n_q <= 0 || cap <= 0) return;
    if (m.n_slots < RT) {
        basalt::log::error("basalt", "kv_stream_resolve_disk: %lld slots < %d resolve block", (long long) m.n_slots, RT);
        std::exit(1);
    }
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream_resolve_disk: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    unsigned long long* abort_word = wait_abort_device_word();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    launch_pdl(resolve_disk_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) n_q), dim3(RT), 0, cs, m, disk,
               layer, ids, steps, (int) cap, (int) s.page_size);
    check("resolve disk");
    launch_pdl(disk_ring_wait_kernel, dim3(96), dim3(128), 0, cs, slots, host, disk, abort_word,
               (unsigned long long) kKvDiskWaitTimeoutNs);
    check("disk ring wait");
    launch_pdl(disk_copy_staging_kernel, dim3(96), dim3(128), 0, cs, slots, disk);
    check("disk copy staging");
}

void kv_disk_pack_from_stage(const QsaAttnPools& stage, int64_t stage_off, int64_t count, const KvDiskDev& disk,
                             void* stream) {
    if (count <= 0) return;
    const unsigned blocks = (unsigned) std::min<int64_t>(count, 96);
    disk_pack_stage_kernel<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(stage, stage_off, count, disk);
    check("disk pack stage");
}

void kv_disk_unpack_to_stage(const QsaAttnPools& stage, int64_t stage_off, int64_t count, const KvDiskDev& disk,
                             void* stream) {
    if (count <= 0) return;
    const unsigned blocks = (unsigned) std::min<int64_t>(count, 96);
    disk_unpack_stage_kernel<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(stage, stage_off, count, disk);
    check("disk unpack stage");
}

void kv_disk_unpack_selected(const QsaAttnPools& stage, int64_t count, const KvDiskDev& disk, void* stream) {
    kv_disk_unpack_to_stage(stage, -1, count, disk, stream);
}

bool kv_disk_select_blocks(const QsaAttnPools& stage, const QsaAttnPools& resident, const QsaShapes& s,
                           int64_t n_blocks, int64_t rows, int64_t cap, const int32_t* ids, const int32_t* steps,
                           uint32_t* block_mask, void* stream) {
    const auto cs = (cudaStream_t) stream;
    cudaError_t e = kv_stream_detail::mark_selected_pages(ids, steps, rows, cap, n_blocks * s.page_size, (int) s.page_size, block_mask, cs);
    if (e == cudaSuccess && resident.page_table != nullptr) {
        const Runs planes = runs_of(stage, KvHostPools{}, kKvInt8, s), slots = runs_of(resident, KvHostPools{}, kKvInt8, s);
        kv_stream_detail::ResidentRuns res{};
        for (int a = 0; a < slots.n; ++a) res.src[a] = slots.dst[a];
        res.page_table = resident.page_table;
        kv_stream_detail::take_resident_pages_launch(planes, res, block_mask, (int) n_blocks,
                                                     (int) s.page_size, (int) s.n_head_kv, cs);
        e = cudaPeekAtLastError();
    }
    if (e == cudaSuccess) return true;
    (void) cudaGetLastError();
    basalt::log::error("basalt", "kv_stream: selecting disk blocks: %s", cudaGetErrorString(e));
    return false;
}

}  // namespace basalt::kernels
