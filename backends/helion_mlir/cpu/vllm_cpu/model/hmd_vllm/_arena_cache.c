/* CPython's arena allocator, keeping a few freed blocks instead of unmapping them
   (see arena_cache.py). Public API: PyObject_{Get,Set}ArenaAllocator.

   Every block comes from the allocator that was set before (`prev`, CPython's
   mmap), so blocks from before the switch, blocks handed out here and blocks
   freed after a switch back all mix freely. Only a block's size decides where it
   is kept.

   CPython may free a thread state's frame chunks without the GIL
   (PyThreadState_Delete), so the table has its own lock. It is only tried: under
   contention a call goes straight to `prev`. Nothing waits, nothing allocates, and
   no Python API is used inside the two callbacks. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdatomic.h>

#define KEEP 4                 /* blocks kept per size */
#define SIZES 4                /* sizes kept: the first ones freed */
#define MAX_SIZE (1024 * 1024) /* pymalloc's arenas; a frame chunk is 16 KiB */

typedef struct {
    size_t size;
    int count;
    void *blocks[KEEP];
} Shelf;

static PyObjectArenaAllocator prev;
static Shelf shelves[SIZES];
static atomic_flag busy = ATOMIC_FLAG_INIT;
static int installed;
static unsigned long long reused, kept; /* under `busy` */

static int try_lock(void) { return !atomic_flag_test_and_set_explicit(&busy, memory_order_acquire); }
static void unlock(void) { atomic_flag_clear_explicit(&busy, memory_order_release); }

static void *cache_alloc(void *ctx, size_t size) {
    void *block = NULL;
    (void)ctx;
    if (size <= MAX_SIZE && try_lock()) {
        for (int i = 0; i < SIZES; i++)
            if (shelves[i].size == size && shelves[i].count) {
                block = shelves[i].blocks[--shelves[i].count];
                reused++;
                break;
            }
        unlock();
    }
    return block ? block : prev.alloc(prev.ctx, size);
}

static void cache_free(void *ctx, void *block, size_t size) {
    (void)ctx;
    if (block && size && size <= MAX_SIZE && try_lock()) {
        for (int i = 0; i < SIZES; i++) {
            Shelf *shelf = &shelves[i];
            if (!shelf->size)
                shelf->size = size;
            if (shelf->size != size)
                continue;
            if (shelf->count < KEEP) {
                shelf->blocks[shelf->count++] = block;
                kept++;
                block = NULL;
            }
            break;
        }
        unlock();
        if (!block)
            return;
    }
    prev.free(prev.ctx, block, size);
}

static PyObject *install(PyObject *self, PyObject *args) {
    (void)self, (void)args;
    if (!installed) {
        PyObjectArenaAllocator ours = {NULL, cache_alloc, cache_free};
        PyObject_GetArenaAllocator(&prev);
        PyObject_SetArenaAllocator(&ours);
        installed = 1;
    }
    Py_RETURN_NONE;
}

static PyObject *uninstall(PyObject *self, PyObject *args) {
    PyObjectArenaAllocator now;
    (void)self, (void)args;
    PyObject_GetArenaAllocator(&now);
    if (!installed)
        Py_RETURN_FALSE;
    if (now.alloc != cache_alloc) /* someone's allocator sits on ours */
        Py_RETURN_FALSE;
    PyObject_SetArenaAllocator(&prev);
    installed = 0;
    while (!try_lock())
        ;
    for (int i = 0; i < SIZES; i++) {
        while (shelves[i].count)
            prev.free(prev.ctx, shelves[i].blocks[--shelves[i].count], shelves[i].size);
        shelves[i].size = 0;
    }
    unlock();
    Py_RETURN_TRUE;
}

static PyObject *stats(PyObject *self, PyObject *args) {
    Shelf now[SIZES];
    unsigned long long r, k;
    (void)self, (void)args;
    while (!try_lock())
        ;
    memcpy(now, shelves, sizeof now);
    r = reused, k = kept;
    unlock();
    PyObject *held = PyDict_New();
    for (int i = 0; held && i < SIZES; i++) {
        if (!now[i].size)
            continue;
        PyObject *size = PyLong_FromSize_t(now[i].size), *count = PyLong_FromLong(now[i].count);
        if (!size || !count || PyDict_SetItem(held, size, count) < 0)
            Py_CLEAR(held);
        Py_XDECREF(size);
        Py_XDECREF(count);
    }
    if (!held)
        return NULL;
    return Py_BuildValue("{s:O,s:K,s:K,s:N}", "installed", installed ? Py_True : Py_False, "reused", r,
                         "kept", k, "held", held);
}

/* For the tests: one block through whatever arena allocator is set. */
static PyObject *raw_alloc(PyObject *self, PyObject *arg) {
    PyObjectArenaAllocator a;
    size_t size = PyLong_AsSize_t(arg);
    (void)self;
    if (PyErr_Occurred())
        return NULL;
    PyObject_GetArenaAllocator(&a);
    void *block = a.alloc(a.ctx, size);
    return block ? PyLong_FromVoidPtr(block) : PyErr_NoMemory();
}

static PyObject *raw_free(PyObject *self, PyObject *args) {
    PyObjectArenaAllocator a;
    Py_ssize_t address, size;
    (void)self;
    if (!PyArg_ParseTuple(args, "nn", &address, &size))
        return NULL;
    PyObject_GetArenaAllocator(&a);
    a.free(a.ctx, (void *)address, (size_t)size);
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"install", install, METH_NOARGS, "Keep freed arenas and frame chunks from now on."},
    {"uninstall", uninstall, METH_NOARGS, "Restore the previous allocator, unmap what is kept; whether it did."},
    {"stats", stats, METH_NOARGS, "installed, reused and kept (blocks so far), held (size -> blocks now)."},
    {"_alloc", raw_alloc, METH_O, "Tests: a block of this size from the arena allocator."},
    {"_free", raw_free, METH_VARARGS, "Tests: frees (address, size) with the arena allocator."},
    {NULL, NULL, 0, NULL},
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_arena_cache", NULL, -1, methods, NULL, NULL, NULL, NULL};

PyMODINIT_FUNC PyInit__arena_cache(void) { return PyModule_Create(&module); }
