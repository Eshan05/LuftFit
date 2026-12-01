// Observation shim for the pinned MLX 0.32.5 allocator ABI, loaded in a disposable runner.
#include <mlx/allocator.h>
#include <mlx/memory.h>

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <execinfo.h>
#include <mach-o/getsect.h>
#include <mutex>
#include <sys/mman.h>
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
size_t mlx_text_size;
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

constexpr size_t event_capacity = 32768;
struct EventBuffer {
  char magic[8];
  uint64_t used;
  uint64_t overflow;
  Event rows[event_capacity];
};
EventBuffer* buffered_events;
bool capture_sites = true;
bool capture_caller;
bool capture_boundary;

void record(uint64_t type, const void* pointer, size_t bytes, size_t requested, void* caller = nullptr) {
  Event event = {
    clock_gettime_nsec_np(CLOCK_REALTIME), type, (uintptr_t)pointer, bytes, requested,
    mlx::core::get_active_memory(), mlx::core::get_peak_memory(), {}
  };
  if (capture_caller && caller) {
    auto offset = reinterpret_cast<uintptr_t>(caller) - reinterpret_cast<uintptr_t>(mlx_base);
    if (offset > 0 && offset < mlx_text_size) event.callers[0] = offset - 1;
  } else if (capture_sites && (type == 1 || type == 3)) {
    void* stack[12];
    int count = backtrace(stack, 12);
    unsigned frame = 0;
    for (int index = 1; index < count && frame < 3; ++index) {
      if (auto offset = mlx_offset(stack[index])) {
        event.callers[frame++] = offset;
      }
    }
  }
  if (!buffered_events) {
    std::fwrite(&event, sizeof(event), 1, events);
  } else if (buffered_events->used < event_capacity) {
    const auto index = buffered_events->used;
    buffered_events->rows[index] = event;
    buffered_events->used = index + 1;
  } else {
    buffered_events->overflow = 1;
  }
}

Buffer allocate_buffer(Allocator* allocator, size_t size) {
  std::lock_guard guard{lock};
  auto buffer = original_allocate(allocator, size);
  if (buffer.ptr()) record(1, buffer.ptr(), original_size(allocator, buffer), size, __builtin_return_address(0));
  return buffer;
}

Buffer import_buffer(Allocator* allocator, void* pointer, size_t size) {
  std::lock_guard guard{lock};
  auto buffer = original_import(allocator, pointer, size);
  if (buffer.ptr()) record(3, buffer.ptr(), original_size(allocator, buffer), size, __builtin_return_address(0));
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

void marked_clear_cache() {
  if (capture_boundary) {
    std::lock_guard guard{lock};
    record(5, nullptr, 0, 0);
  }
  mlx::core::clear_cache();
}

// Ollama clears reusable storage immediately after logging each prefill chunk.
// Mark that call using the same event stream before it can begin decode work.
__attribute__((used, section("__DATA,__interpose")))
const struct {
  void (*replacement)();
  void (*original)();
} prefill_boundary = {marked_clear_cache, mlx::core::clear_cache};

__attribute__((constructor)) void install_trace() {
  auto prefix = std::getenv("LUFTFIT_TRACE_PREFIX");
  if (!prefix) return;
  char path[4096];
  auto length = std::snprintf(path, sizeof(path), "%s.%d.allocator", prefix, getpid());
  if (length < 0 || size_t(length) >= sizeof(path)) return;
  events = std::fopen(path, "w+bx");
  if (!events) return;
  // MAP_SHARED preserves committed records when the disposable runner stops.
  auto mode = std::getenv("LUFTFIT_ALLOCATOR_TRACE_MODE");
  if (mode && std::strncmp(mode, "buffered", 8) == 0) {
    int fd = fileno(events);
    if (ftruncate(fd, sizeof(EventBuffer)) != 0) std::abort();
    void* mapping = mmap(nullptr, sizeof(EventBuffer), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mapping == MAP_FAILED) std::abort();
    buffered_events = static_cast<EventBuffer*>(mapping);
    std::memcpy(buffered_events->magic, "LFALOC01", 8);
    capture_sites = std::strcmp(mode, "buffered-sites") == 0;
    capture_boundary = std::strcmp(mode, "buffered-boundary") == 0;
    capture_caller = capture_boundary || std::strcmp(mode, "buffered-caller") == 0;
    std::fclose(events);
  } else {
    // Short test runs terminate the disposable server and runner with SIGTERM.
    std::setvbuf(events, nullptr, _IONBF, 0);
  }
  auto& allocator = mlx::core::allocator::allocator();
  Dl_info info;
  if (dladdr((void*)mlx::core::allocator::allocator, &info)) mlx_base = info.dli_fbase;
  if (capture_caller && mlx_base) {
    unsigned long size = 0;
    auto segment = getsegmentdata(static_cast<const mach_header_64*>(mlx_base), "__TEXT", &size);
    if (segment == mlx_base) mlx_text_size = size;
  }
  if (capture_caller && !mlx_text_size) std::abort();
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
