#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <exception>
#include <limits>
#include <new>
#include <vector>

namespace {

using Bytes = long long;
using BufferPair = std::array<Bytes, 2>;

struct Step {
    int decode, clear_before, grows, copy_on_deferred_release;
    Bytes hidden, query, kv_projection, intermediate, mask, scratch, cache, split, padding, logits;
};

struct Peaks {
    Bytes live, managed, reusable;
};

class BufferPool {
public:
    explicit BufferPool(Bytes page_size) : page_size_(page_size) {}

    Bytes allocate(Bytes size) {
        if (size > page_size_) {
            size = ((size + page_size_ - 1) / page_size_) * page_size_;
        }
        auto candidate = std::lower_bound(ready_.begin(), ready_.end(), size);
        if (candidate != ready_.end() && *candidate < std::min(2 * size, size + 2 * page_size_)) {
            size = *candidate;
            ready_.erase(candidate);
            reusable_ -= size;
        }
        live_ += size;
        peak_live_ = std::max(peak_live_, live_);
        peak_managed_ = std::max(peak_managed_, live_ + reusable_);
        return size;
    }

    BufferPair allocate_pair(Bytes size) {
        return {allocate(size), allocate(size)};
    }

    void recycle(Bytes size) {
        if (size == 0) {
            return;
        }
        live_ -= size;
        reusable_ += size;
        ready_.insert(std::lower_bound(ready_.begin(), ready_.end(), size), size);
    }

    void clear() {
        ready_.clear();
        reusable_ = 0;
    }

    void reset_peaks() {
        peak_live_ = live_;
        peak_managed_ = live_ + reusable_;
    }

    Peaks peaks() const {
        return {peak_live_, peak_managed_, reusable_};
    }

private:
    Bytes page_size_;
    Bytes live_ = 0, reusable_ = 0, peak_live_ = 0, peak_managed_ = 0;
    std::vector<Bytes> ready_;
};

std::array<Peaks, 2> run_schedule(Py_ssize_t layers, Bytes page_size, const std::vector<Step>& steps, bool deferred) {
    BufferPool pool(page_size);
    std::vector<BufferPair> cache(layers);
    std::vector<Bytes> retired;
    std::array<Peaks, 2> peaks{};
    bool decode = false;

    auto retire = [&](const BufferPair& source) {
        if (deferred) {
            retired.insert(retired.end(), source.begin(), source.end());
        } else {
            for (Bytes buffer : source) {
                pool.recycle(buffer);
            }
        }
    };

    for (const Step& step : steps) {
        if (step.decode != decode) {
            peaks[decode] = pool.peaks();
        }
        if (step.clear_before) {
            pool.clear();
        }
        if (step.decode != decode) {
            pool.reset_peaks();
            decode = step.decode;
        }

        Bytes mask = step.mask ? pool.allocate(step.mask) : 0;
        Bytes residual = pool.allocate(step.hidden);
        bool replace_cache = step.grows || (deferred && step.copy_on_deferred_release);
        for (Py_ssize_t layer = 0; layer < layers; ++layer) {
            // The last prefill layer stops at its cache write. The seed and decode need logits.
            bool cache_only = !step.logits && layer + 1 == layers;
            std::array<Bytes, 6> projections{
                pool.allocate(step.hidden), pool.allocate(step.kv_projection), pool.allocate(step.kv_projection),
                cache_only ? 0 : pool.allocate(step.query), 0, 0,
            };
            BufferPair previous = cache[layer];
            BufferPair source = step.split ? pool.allocate_pair(step.split) : previous;
            if (replace_cache) {
                BufferPair padding = step.padding ? pool.allocate_pair(step.padding) : BufferPair{};
                cache[layer] = pool.allocate_pair(step.cache);
                for (Bytes buffer : padding) {
                    pool.recycle(buffer);
                }
            } else {
                cache[layer] = source;
            }

            if (!cache_only) {
                projections[4] = pool.allocate(step.scratch);
                projections[5] = residual;
                residual = pool.allocate(step.hidden);
            }
            for (Bytes buffer : projections) {
                pool.recycle(buffer);
            }
            if (!cache_only) {
                const std::array<Bytes, 5> mlp{
                    pool.allocate(step.hidden), pool.allocate(step.intermediate), pool.allocate(step.intermediate),
                    pool.allocate(step.intermediate), pool.allocate(step.hidden),
                };
                for (Bytes buffer : mlp) {
                    pool.recycle(buffer);
                }
            }
            if (step.split) {
                retire(previous);
            }
            if (replace_cache) {
                retire(source);
            }
        }
        if (step.logits) {
            for (Bytes buffer : pool.allocate_pair(step.logits)) {
                pool.recycle(buffer);
            }
        }
        pool.recycle(mask);
        pool.recycle(residual);
        for (Bytes buffer : retired) {
            pool.recycle(buffer);
        }
        retired.clear();
    }
    peaks[decode] = pool.peaks();
    return peaks;
}

PyObject* replay(PyObject*, PyObject* args) {
    Py_ssize_t layers;
    Bytes page_size;
    PyObject* input;
    if (!PyArg_ParseTuple(args, "nLO!:replay", &layers, &page_size, &PyTuple_Type, &input)) {
        return nullptr;
    }
    const Py_ssize_t count = PyTuple_GET_SIZE(input);
    if (layers < 1 || page_size < 1 || count < 1) {
        PyErr_SetString(PyExc_ValueError, "Replay needs positive dimensions and at least one step");
        return nullptr;
    }

    try {
        Bytes largest = 0;
        std::vector<Step> steps;
        steps.reserve(count);
        for (Py_ssize_t i = 0; i < count; ++i) {
            Step step;
            if (!PyArg_ParseTuple(PyTuple_GET_ITEM(input, i), "ppppLLLLLLLLLL:storage_step",
                                  &step.decode, &step.clear_before, &step.grows, &step.copy_on_deferred_release,
                                  &step.hidden, &step.query, &step.kv_projection, &step.intermediate, &step.mask,
                                  &step.scratch, &step.cache, &step.split, &step.padding, &step.logits)) {
                return nullptr;
            }
            if (std::min({step.hidden, step.query, step.kv_projection, step.intermediate, step.scratch, step.cache}) < 1
                || std::min({step.mask, step.split, step.padding, step.logits}) < 0) {
                PyErr_SetString(PyExc_ValueError, "Invalid replay buffer size");
                return nullptr;
            }
            largest = std::max({largest, step.hidden, step.query, step.kv_projection, step.intermediate, step.mask,
                                step.scratch, step.cache, step.split, step.padding, step.logits});
            steps.push_back(step);
        }

        // Bound the sum of every padded allocation, with room for the reuse comparisons.
        // A layer needs at most 17 allocations and each forward has at most 4 outside its layers.
        constexpr Bytes limit = std::numeric_limits<Bytes>::max() / 4;
        if (page_size > limit || largest > limit - page_size || layers > (limit - 4) / 17
            || largest + page_size > limit / (17LL * layers + 4) / count) {
            Py_RETURN_NOTIMPLEMENTED;
        }
        const auto layer = run_schedule(layers, page_size, steps, false);
        const auto forward = run_schedule(layers, page_size, steps, true);
        return Py_BuildValue("(((LLL)(LLL))((LLL)(LLL)))",
                             layer[0].live, layer[0].managed, layer[0].reusable,
                             layer[1].live, layer[1].managed, layer[1].reusable,
                             forward[0].live, forward[0].managed, forward[0].reusable,
                             forward[1].live, forward[1].managed, forward[1].reusable);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

PyMethodDef methods[] = {
    {"replay", replay, METH_VARARGS, "Replay both release schedules for the prepared storage steps."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_mlx_replay", nullptr, -1, methods,
    nullptr, nullptr, nullptr, nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__mlx_replay() {
    return PyModule_Create(&module);
}
