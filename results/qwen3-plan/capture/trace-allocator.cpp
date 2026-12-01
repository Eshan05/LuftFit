// Observation shim for the pinned MLX 0.32.5 allocator ABI, loaded in a disposable runner.
#include <mlx/allocator.h>
#include <mlx/memory.h>

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <execinfo.h>
#include <mutex>
#include <time.h>
#include <unistd.h>

namespace {
using mlx::core::allocator::Allocator;
using mlx::core::allocator::Buffer;
using Allocate = Buffer (*)(Allocator*, size_t);
using Import = Buffer (*)(Allocator*, void*, size_t);
using Release = void (*)(Allocator*, Buffer);
using Size = size_t (*)(Allocator*, Buffer);

Allocate original_allocate;
Import original_import;
Release original_free;
Release original_release;
Size original_size;
void* vtable[9];
std::FILE* events;
std::mutex lock;

const void* mlx_base;
uint64_t mlx_offset(void* address) {
  Dl_info info;
  if (dladdr(address, &info) && info.dli_fbase == mlx_base) {
    return (uintptr_t)address - (uintptr_t)mlx_base - 1;
  }
  return 0;
}

struct Event {
  uint64_t time;
  uint64_t type;
  uint64_t pointer;
  uint64_t bytes;
  uint64_t requested;
  uint64_t active;
  uint64_t peak;
  uint64_t callers[3];
};

void record(uint64_t type, const void* pointer, size_t bytes, size_t requested) {
  Event event = {
    clock_gettime_nsec_np(CLOCK_REALTIME), type, (uintptr_t)pointer, bytes, requested,
    mlx::core::get_active_memory(), mlx::core::get_peak_memory(), {}
  };
  if (type == 1 || type == 3) {
    void* stack[12];
    int count = backtrace(stack, 12);
    unsigned frame = 0;
    for (int index = 1; index < count && frame < 3; ++index) {
      if (auto offset = mlx_offset(stack[index])) {
        event.callers[frame++] = offset;
      }
    }
  }
  std::fwrite(&event, sizeof(event), 1, events);
}

Buffer allocate_buffer(Allocator* allocator, size_t size) {
  std::lock_guard guard{lock};
  auto buffer = original_allocate(allocator, size);
  if (buffer.ptr()) record(1, buffer.ptr(), original_size(allocator, buffer), size);
  return buffer;
}

Buffer import_buffer(Allocator* allocator, void* pointer, size_t size) {
  std::lock_guard guard{lock};
  auto buffer = original_import(allocator, pointer, size);
  if (buffer.ptr()) record(3, buffer.ptr(), original_size(allocator, buffer), size);
  return buffer;
}

void free_buffer(Allocator* allocator, Buffer buffer) {
  std::lock_guard guard{lock};
  auto pointer = buffer.ptr();
  auto bytes = original_size(allocator, buffer);
  original_free(allocator, buffer);
  if (pointer) record(2, pointer, bytes, 0);
}

void release_buffer(Allocator* allocator, Buffer buffer) {
  std::lock_guard guard{lock};
  auto pointer = buffer.ptr();
  auto bytes = original_size(allocator, buffer);
  original_release(allocator, buffer);
  if (pointer) record(4, pointer, bytes, 0);
}

__attribute__((constructor)) void install_trace() {
  auto prefix = std::getenv("LUFTFIT_TRACE_PREFIX");
  if (!prefix) return;
  char path[4096];
  auto length = std::snprintf(path, sizeof(path), "%s.%d.allocator", prefix, getpid());
  if (length < 0 || size_t(length) >= sizeof(path)) return;
  events = std::fopen(path, "wbx");
  if (!events) return;
  // Short test runs terminate the disposable server and runner with SIGTERM.
  std::setvbuf(events, nullptr, _IONBF, 0);
  auto& allocator = mlx::core::allocator::allocator();
  Dl_info info;
  if (dladdr((void*)mlx::core::allocator::allocator, &info)) mlx_base = info.dli_fbase;
  auto& slots = *reinterpret_cast<void***>(&allocator);
  original_allocate = reinterpret_cast<Allocate>(slots[0]);
  original_free = reinterpret_cast<Release>(slots[1]);
  original_size = reinterpret_cast<Size>(slots[2]);
  original_import = reinterpret_cast<Import>(slots[3]);
  original_release = reinterpret_cast<Release>(slots[4]);
  // Preserve the RTTI prefix and the unmodified virtual destructor slots.
  std::memcpy(vtable, slots - 2, sizeof(vtable));
  vtable[2] = reinterpret_cast<void*>(allocate_buffer);
  vtable[3] = reinterpret_cast<void*>(free_buffer);
  vtable[5] = reinterpret_cast<void*>(import_buffer);
  vtable[6] = reinterpret_cast<void*>(release_buffer);
  record(0, nullptr, 0, 0);
  slots = vtable + 2;
}
}  // namespace
