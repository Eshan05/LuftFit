#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef int (*MemoryQuery)(size_t *);
typedef struct {
    uint64_t wall_ns, active_bytes, peak_bytes;
    double submit, gpu_start, gpu_end, callback;
    uint64_t offsets[8];
    uint32_t finished, reserved;
} Row;
enum { CAPACITY = 65536 };
typedef struct {
    uint32_t version;
    atomic_uint used;
    Row rows[CAPACITY];
} Trace;

static Trace *trace;
static pthread_once_t initialized = PTHREAD_ONCE_INIT;
static IMP original_commit;
static MemoryQuery get_active, get_peak;

static void open_trace(void) {
    const char *prefix = getenv("LUFTFIT_TRACE_PREFIX");
    if (!prefix) return;
    char path[4096];
    int len = snprintf(path, sizeof(path), "%s.%d.bin", prefix, getpid());
    if (len < 0 || (size_t)len >= sizeof(path)) return;
    int fd = open(path, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd < 0) return;
    if (ftruncate(fd, sizeof(Trace)) == 0) {
        void *mapping = mmap(NULL, sizeof(Trace), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mapping != MAP_FAILED) {
            trace = mapping;
            trace->version = 1;
        }
    }
    close(fd);
    const char *library = getenv("LUFTFIT_MLXC_PATH");
    if (!library) return;
    void *handle = dlopen(library, RTLD_LAZY | RTLD_NOLOAD);
    if (!handle) return;
    get_active = (MemoryQuery)dlsym(handle, "mlx_get_active_memory");
    get_peak = (MemoryQuery)dlsym(handle, "mlx_get_peak_memory");
}

static void traced_commit(id<MTLCommandBuffer> buffer, SEL selector) {
    void *frames[16];
    int count = backtrace(frames, 16);
    uint64_t offsets[8] = {0};
    int mlx_frames = 0;
    for (int i = 1; i < count && mlx_frames < 8; ++i) {
        Dl_info info;
        if (dladdr(frames[i], &info) && strstr(info.dli_fname, "/libmlx.dylib")) {
            offsets[mlx_frames++] = (uintptr_t)frames[i] - (uintptr_t)info.dli_fbase - 1;
        }
    }
    if (mlx_frames) {
        pthread_once(&initialized, open_trace);
        unsigned slot = trace ? atomic_fetch_add_explicit(&trace->used, 1, memory_order_relaxed) : CAPACITY;
        if (slot < CAPACITY) {
            Row *row = &trace->rows[slot];
            memcpy(row->offsets, offsets, sizeof(offsets));
            size_t active = SIZE_MAX, peak = SIZE_MAX;
            if (get_active) get_active(&active);
            if (get_peak) get_peak(&peak);
            row->active_bytes = active;
            row->peak_bytes = peak;
            [buffer addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                row->gpu_start = completed.GPUStartTime;
                row->gpu_end = completed.GPUEndTime;
                row->callback = CACurrentMediaTime();
                __atomic_store_n(&row->finished, 1, __ATOMIC_RELEASE);
            }];
            row->wall_ns = clock_gettime_nsec_np(CLOCK_REALTIME);
            row->submit = CACurrentMediaTime();
        }
    }
    ((void (*)(id, SEL))original_commit)(buffer, selector);
}


typedef struct {
    uint64_t wall_ns, command, buffer, bytes;
} Binding;
enum { BINDING_CAPACITY = 262144 };
typedef struct {
    uint32_t version;
    atomic_uint used;
    Binding rows[BINDING_CAPACITY];
} BindingTrace;
static BindingTrace *bindings;
static pthread_once_t binding_initialized = PTHREAD_ONCE_INIT;
static IMP original_create_encoder;
static IMP original_bind_buffer;
static IMP original_set_pipeline;
static IMP original_dispatch_threads;
static IMP original_dispatch_groups;
static IMP original_function_pipeline;
static IMP original_descriptor_pipeline;
static char pipeline_name_key;
static _Thread_local uintptr_t traced_encoder;
static _Thread_local uintptr_t traced_command;
static _Thread_local char traced_kernel[128];

typedef struct {
    uint64_t time, command, kind, grid[3], group[3], callers[4];
    char kernel[128];
} DispatchRecord;
enum { DISPATCH_CAPACITY = 32768 };
typedef struct {
    uint32_t version;
    atomic_uint used;
    DispatchRecord rows[DISPATCH_CAPACITY];
} DispatchTrace;
static DispatchTrace *dispatches;
static pthread_once_t dispatch_initialized = PTHREAD_ONCE_INIT;

static void open_dispatches(void) {
    const char *prefix = getenv("LUFTFIT_TRACE_PREFIX");
    if (!prefix) return;
    char path[4096];
    int length = snprintf(path, sizeof(path), "%s.%d.dispatch", prefix, getpid());
    if (length < 0 || (size_t)length >= sizeof(path)) return;
    int fd = open(path, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd < 0) return;
    if (ftruncate(fd, sizeof(DispatchTrace)) == 0) {
        void *mapping = mmap(NULL, sizeof(DispatchTrace), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mapping != MAP_FAILED) {
            dispatches = mapping;
            dispatches->version = 1;
        }
    }
    close(fd);
}

static void traced_set_pipeline(id<MTLComputeCommandEncoder> encoder, SEL selector,
                                id<MTLComputePipelineState> state) {
    if ((uintptr_t)(__bridge void *)encoder == traced_encoder) {
        NSString *name = objc_getAssociatedObject(state, &pipeline_name_key) ?: state.label;
        snprintf(traced_kernel, sizeof(traced_kernel), "%s", name.UTF8String ?: "");
    }
    ((void (*)(id, SEL, id))original_set_pipeline)(encoder, selector, state);
}

static id<MTLComputePipelineState> traced_function_pipeline(id<MTLDevice> device, SEL selector,
    id<MTLFunction> function, NSError **error) {
    id<MTLComputePipelineState> state = ((id (*)(id, SEL, id, NSError **))original_function_pipeline)
        (device, selector, function, error);
    if (state && function.name) objc_setAssociatedObject(state, &pipeline_name_key, function.name, OBJC_ASSOCIATION_COPY_NONATOMIC);
    return state;
}

static id<MTLComputePipelineState> traced_descriptor_pipeline(id<MTLDevice> device, SEL selector,
    MTLComputePipelineDescriptor *desc, MTLPipelineOption options,
    MTLComputePipelineReflection **reflection, NSError **error) {
    id<MTLComputePipelineState> state = ((id (*)(id, SEL, id, MTLPipelineOption,
        MTLComputePipelineReflection **, NSError **))original_descriptor_pipeline)
        (device, selector, desc, options, reflection, error);
    NSString *name = desc.computeFunction.name;
    if (state && name) objc_setAssociatedObject(state, &pipeline_name_key, name, OBJC_ASSOCIATION_COPY_NONATOMIC);
    return state;
}

static void trace_dispatch(id<MTLComputeCommandEncoder> encoder, uint64_t kind, MTLSize grid, MTLSize group) {
    if ((uintptr_t)(__bridge void *)encoder != traced_encoder) return;
    pthread_once(&dispatch_initialized, open_dispatches);
    unsigned slot = dispatches ? atomic_fetch_add_explicit(&dispatches->used, 1, memory_order_relaxed)
                              : DISPATCH_CAPACITY;
    if (slot >= DISPATCH_CAPACITY) return;
    DispatchRecord row = {clock_gettime_nsec_np(CLOCK_REALTIME), traced_command, kind,
                          {grid.width, grid.height, grid.depth}, {group.width, group.height, group.depth}, {}, {}};
    void *frames[12];
    int count = backtrace(frames, 12);
    int caller = 0;
    for (int index = 1; index < count && caller < 4; ++index) {
        Dl_info info;
        if (dladdr(frames[index], &info) && strstr(info.dli_fname, "/libmlx.dylib")) {
            row.callers[caller++] = (uintptr_t)frames[index] - (uintptr_t)info.dli_fbase - 1;
        }
    }
    memcpy(row.kernel, traced_kernel, sizeof(row.kernel));
    dispatches->rows[slot] = row;
}

static void traced_dispatch_threads(id<MTLComputeCommandEncoder> encoder, SEL selector, MTLSize grid, MTLSize group) {
    trace_dispatch(encoder, 1, grid, group);
    ((void (*)(id, SEL, MTLSize, MTLSize))original_dispatch_threads)(encoder, selector, grid, group);
}

static void traced_dispatch_groups(id<MTLComputeCommandEncoder> encoder, SEL selector, MTLSize grid, MTLSize group) {
    trace_dispatch(encoder, 2, grid, group);
    ((void (*)(id, SEL, MTLSize, MTLSize))original_dispatch_groups)(encoder, selector, grid, group);
}

static void open_bindings(void) {
    const char *prefix = getenv("LUFTFIT_TRACE_PREFIX");
    if (!prefix) return;
    char path[4096];
    int len = snprintf(path, sizeof(path), "%s.%d.bindings", prefix, getpid());
    if (len < 0 || (size_t)len >= sizeof(path)) return;
    int fd = open(path, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd < 0) return;
    if (ftruncate(fd, sizeof(BindingTrace)) == 0) {
        void *mapping = mmap(NULL, sizeof(BindingTrace), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mapping != MAP_FAILED) {
            bindings = mapping;
            bindings->version = 1;
        }
    }
    close(fd);
}

static id<MTLComputeCommandEncoder> traced_create_encoder(id<MTLCommandBuffer> buffer, SEL selector,
                                                         MTLDispatchType dispatch_type) {
    id<MTLComputeCommandEncoder> encoder =
        ((id (*)(id, SEL, MTLDispatchType))original_create_encoder)(buffer, selector, dispatch_type);
    Dl_info info;
    if (encoder && dladdr(__builtin_return_address(0), &info) && strstr(info.dli_fname, "/libmlx.dylib")) {
        traced_encoder = (uintptr_t)(__bridge void *)encoder;
        traced_command = (uintptr_t)(__bridge void *)buffer;
        traced_kernel[0] = 0;
    } else {
        traced_encoder = 0;
    }
    return encoder;
}

static void traced_bind_buffer(id<MTLComputeCommandEncoder> encoder, SEL selector, id<MTLBuffer> buffer,
                               NSUInteger offset, NSUInteger index) {
    if (buffer && (uintptr_t)(__bridge void *)encoder == traced_encoder) {
        pthread_once(&binding_initialized, open_bindings);
        unsigned slot = bindings ? atomic_fetch_add_explicit(&bindings->used, 1, memory_order_relaxed)
                                 : BINDING_CAPACITY;
        if (slot < BINDING_CAPACITY) {
            bindings->rows[slot] = (Binding){clock_gettime_nsec_np(CLOCK_REALTIME), traced_command,
                                            (uintptr_t)(__bridge void *)buffer, buffer.length};
        }
    }
    ((void (*)(id, SEL, id, NSUInteger, NSUInteger))original_bind_buffer)(encoder, selector, buffer, offset, index);
}

__attribute__((constructor)) static void install_trace(void) {
    if (!getenv("LUFTFIT_TRACE_PREFIX")) return;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> sample = [queue commandBufferWithUnretainedReferences];
        if (!sample) return;
        Class type = object_getClass(sample);
        SEL selector = @selector(commit);
        Method method = class_getInstanceMethod(type, selector);
        if (!method) return;
        original_commit = method_getImplementation(method);
        class_replaceMethod(type, selector, (IMP)traced_commit, method_getTypeEncoding(method));
        if (getenv("LUFTFIT_TRACE_BINDINGS")) {
            Class device_type = object_getClass(device);
            SEL function_pipeline = @selector(newComputePipelineStateWithFunction:error:);
            SEL descriptor_pipeline = @selector(newComputePipelineStateWithDescriptor:options:reflection:error:);
            Method function_method = class_getInstanceMethod(device_type, function_pipeline);
            Method descriptor_method = class_getInstanceMethod(device_type, descriptor_pipeline);
            if (function_method && descriptor_method) {
                original_function_pipeline = method_getImplementation(function_method);
                original_descriptor_pipeline = method_getImplementation(descriptor_method);
                class_replaceMethod(device_type, function_pipeline, (IMP)traced_function_pipeline,
                                    method_getTypeEncoding(function_method));
                class_replaceMethod(device_type, descriptor_pipeline, (IMP)traced_descriptor_pipeline,
                                    method_getTypeEncoding(descriptor_method));
            }
            SEL create = @selector(computeCommandEncoderWithDispatchType:);
            Method create_method = class_getInstanceMethod(type, create);
            id<MTLComputeCommandEncoder> encoder = [sample computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            Class encoder_type = object_getClass(encoder);
            SEL bind = @selector(setBuffer:offset:atIndex:);
            Method bind_method = class_getInstanceMethod(encoder_type, bind);
            [encoder endEncoding];
            if (create_method && bind_method) {
                original_create_encoder = method_getImplementation(create_method);
                original_bind_buffer = method_getImplementation(bind_method);
                class_replaceMethod(type, create, (IMP)traced_create_encoder, method_getTypeEncoding(create_method));
                class_replaceMethod(encoder_type, bind, (IMP)traced_bind_buffer, method_getTypeEncoding(bind_method));
                SEL pipeline = @selector(setComputePipelineState:);
                SEL threads = @selector(dispatchThreads:threadsPerThreadgroup:);
                SEL groups = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
                Method pipeline_method = class_getInstanceMethod(encoder_type, pipeline);
                Method threads_method = class_getInstanceMethod(encoder_type, threads);
                Method groups_method = class_getInstanceMethod(encoder_type, groups);
                if (pipeline_method && threads_method && groups_method) {
                    original_set_pipeline = method_getImplementation(pipeline_method);
                    original_dispatch_threads = method_getImplementation(threads_method);
                    original_dispatch_groups = method_getImplementation(groups_method);
                    class_replaceMethod(encoder_type, pipeline, (IMP)traced_set_pipeline,
                                        method_getTypeEncoding(pipeline_method));
                    class_replaceMethod(encoder_type, threads, (IMP)traced_dispatch_threads,
                                        method_getTypeEncoding(threads_method));
                    class_replaceMethod(encoder_type, groups, (IMP)traced_dispatch_groups,
                                        method_getTypeEncoding(groups_method));
                }
            }
        }

    }
}
