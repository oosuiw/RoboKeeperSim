"""C++ 핫패스(lib/libairy_core.so) ctypes 바인딩. 빌드: cmake -S cpp -B build && cmake --build build"""
import ctypes as C
import os
import numpy as np

_LIB = os.environ.get('AIRY_CORE_LIB', os.path.join(os.path.dirname(__file__), '..', 'lib', 'libairy_core.so'))
_lib = None


def available():
    return os.path.exists(_LIB)


def _load():
    global _lib
    if _lib is None:
        from . import rgl  # noqa: F401  RGL .so 를 먼저 로드(심볼 공유)
        _lib = C.CDLL(os.path.abspath(_LIB), mode=C.RTLD_GLOBAL)
        if not hasattr(_lib, 'airy_create_with_origins'):
            _lib = None
            raise RuntimeError('libairy_core.so needs optical origins: rebuild with cmake -S cpp -B build && cmake --build build')
        _lib.airy_create_with_origins.restype = C.c_void_p
        _lib.airy_create_with_origins.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int32, C.c_char_p, C.c_int32]
        _lib.airy_capture.restype = C.c_int32
        _lib.airy_capture.argtypes = [C.c_void_p, C.c_void_p, C.c_double, SCENE_CB, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
        _lib.airy_destroy.argtypes = [C.c_void_p]
        _lib.airy_n_chunks.restype = C.c_int32
        _lib.airy_n_chunks.argtypes = [C.c_void_p]
        _lib.airy_last_error.restype = C.c_char_p
        _lib.airy_last_error.argtypes = [C.c_void_p]
    return _lib


SCENE_CB = C.CFUNCTYPE(None, C.c_double, C.c_void_p)


class AiryParams(C.Structure):
    _fields_ = [('n_blocks', C.c_int32), ('n_rings', C.c_int32), ('chunk_blocks', C.c_int32),
                ('min_range', C.c_float), ('max_range', C.c_float), ('beam_div', C.c_float), ('n_sub', C.c_int32),
                ('sensor_id', C.c_int32), ('return_mode', C.c_int32), ('range_noise_sd', C.c_float), ('seed', C.c_uint32),
                ('dropout_cos', C.c_float), ('group_gap', C.c_float), ('center_weight', C.c_float)]


RETURN_MODES = {'strongest': 0, 'first': 1, 'last': 2}


class AiryCore:
    def __init__(self, dirs, origins, valid, block_times, *, chunk_blocks, range_m, beam_div_rad, n_sub, sensor_id, return_mode,
                 range_noise_sd, seed, dropout_cos, refl_lut, group_gap=0.10, center_weight=2.0):
        lib = _load()
        self.dirs = np.ascontiguousarray(dirs, dtype=np.float32)
        self.origins = np.ascontiguousarray(origins, dtype=np.float32)
        self.valid = np.ascontiguousarray(valid, dtype=np.uint8)
        self.block_t = np.ascontiguousarray(block_times, dtype=np.float64)
        self.refl = np.ascontiguousarray(refl_lut, dtype=np.float32)
        if (self.valid.ndim != 2 or self.dirs.shape != self.valid.shape + (3,)
                or self.origins.shape != self.dirs.shape or self.block_t.shape != (self.valid.shape[0],)
                or not np.isfinite(self.dirs).all() or not np.isfinite(self.origins).all()
                or not np.isfinite(self.block_t).all() or not 1 <= int(n_sub) <= 15 or int(chunk_blocks) <= 0):
            raise ValueError('Invalid Airy ray/origin/time layout, chunk size or subray count')
        B, R = self.valid.shape
        self.shape = (B, R)
        p = AiryParams(B, R, int(chunk_blocks), float(range_m[0]), float(range_m[1]), float(beam_div_rad), int(n_sub),
                       int(sensor_id), RETURN_MODES[return_mode], float(range_noise_sd), int(seed) & 0xFFFFFFFF,
                       float(dropout_cos), float(group_gap), float(center_weight))
        err = C.create_string_buffer(512)
        self.h = lib.airy_create_with_origins(self.dirs.ctypes.data, self.origins.ctypes.data, self.valid.ctypes.data, self.block_t.ctypes.data, C.byref(p),
                                 self.refl.ctypes.data, len(self.refl), err, 512)
        if not self.h:
            raise RuntimeError('airy_create_with_origins failed: ' + err.value.decode())
        self.n_chunks = lib.airy_n_chunks(self.h)
        self.dist = np.empty(self.shape, dtype=np.float32)
        self.ent = np.empty(self.shape, dtype=np.int32)
        self.inc = np.empty(self.shape, dtype=np.float32)
        self.wgt = np.empty(self.shape, dtype=np.float32)

    def capture(self, T_world_sensor, t_start, scene_update=None):
        lib = _load()
        T = np.ascontiguousarray(np.asarray(T_world_sensor, dtype=np.float32)[:3, :4])
        exc = []

        def _cb(t_abs, _user):
            if scene_update is None:
                return
            try:
                scene_update(float(t_abs))
            except Exception as e:  # 콜백 안 예외는 C 경계를 넘지 못하므로 저장
                exc.append(e)
        cb = SCENE_CB(_cb)
        rc = lib.airy_capture(self.h, T.ctypes.data, float(t_start), cb, None,
                              self.dist.ctypes.data, self.ent.ctypes.data, self.inc.ctypes.data, self.wgt.ctypes.data)
        if exc:
            raise exc[0]
        if rc != 0:
            raise RuntimeError(f'airy_capture rc={rc}: {lib.airy_last_error(self.h).decode()}')
        return self.dist, self.ent, self.inc, self.wgt

    def destroy(self):
        if self.h:
            _load().airy_destroy(self.h)
            self.h = None
