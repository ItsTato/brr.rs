//! Runtime-loaded OpenCL helper for offloading part of the vision encoder's
//! f32 GEMMs to an available GPU (e.g. Intel UHD / Gen9 iGPU).
//!
//! Design constraints:
//! * no build-time dependency on OpenCL headers or libraries: `libOpenCL.so.1`
//!   is opened with `dlopen` and every entry point is resolved lazily;
//! * no effect when OpenCL or a GPU device is unavailable, when the problem is
//!   too small for offload to pay off, or when `BRR_NO_GPU=1` is set;
//! * weights are uploaded lazily once per matrix, shared with CPU by copying
//!   only the small activation/output slices around a GEMM;
//! * GPU computes the trailing `BRR_GPU_FRAC` percent (default 30) of output
//!   columns (panel-aligned to 16) while the CPU computes the leading columns
//!   concurrently. The packed weight layout `[panel][k][16]` is consumed
//!   directly by the OpenCL kernel.

#[cfg(target_os = "linux")]
mod imp {
    use std::collections::HashMap;
    use std::ffi::CString;
    use std::os::raw::{c_char, c_int, c_void};
    use std::sync::Mutex;

    const CL_DEVICE_TYPE_GPU: u64 = 4;
    const CL_MEM_READ_WRITE: u64 = 1 << 0;
    const CL_MEM_READ_ONLY: u64 = 1 << 2;
    const CL_SUCCESS: i32 = 0;

    type ClInt = i32;
    type ClUint = u32;
    type ClPlatformId = *mut c_void;
    type ClDeviceId = *mut c_void;
    type ClContext = *mut c_void;
    type ClCommandQueue = *mut c_void;
    type ClProgram = *mut c_void;
    type ClKernel = *mut c_void;
    type ClMem = *mut c_void;

    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    macro_rules! load_sym {
        ($lib:expr, $name:expr, $ty:ty) => {{
            let s = CString::new($name).unwrap();
            let p = unsafe { dlsym($lib, s.as_ptr()) };
            if p.is_null() {
                return None;
            }
            unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
        }};
    }

    type FnGetPlatformIDs = unsafe extern "C" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt;
    type FnGetDeviceIDs =
        unsafe extern "C" fn(ClPlatformId, u64, ClUint, *mut ClDeviceId, *mut ClUint) -> ClInt;
    type FnCreateContext = unsafe extern "C" fn(
        *const isize,
        ClUint,
        *const ClDeviceId,
        *mut c_void,
        *mut c_void,
        *mut ClInt,
    ) -> ClContext;
    type FnCreateCommandQueue =
        unsafe extern "C" fn(ClContext, ClDeviceId, u64, *mut ClInt) -> ClCommandQueue;
    type FnCreateProgramWithSource = unsafe extern "C" fn(
        ClContext,
        ClUint,
        *const *const c_char,
        *const usize,
        *mut ClInt,
    ) -> ClProgram;
    type FnBuildProgram = unsafe extern "C" fn(
        ClProgram,
        ClUint,
        *const ClDeviceId,
        *const c_char,
        *mut c_void,
        *mut c_void,
    ) -> ClInt;
    type FnGetProgramBuildInfo = unsafe extern "C" fn(
        ClProgram,
        ClDeviceId,
        ClUint,
        usize,
        *mut c_void,
        *mut usize,
    ) -> ClInt;
    type FnCreateKernel =
        unsafe extern "C" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel;
    type FnSetKernelArg =
        unsafe extern "C" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt;
    type FnCreateBuffer =
        unsafe extern "C" fn(ClContext, u64, usize, *mut c_void, *mut ClInt) -> ClMem;
    type FnEnqueueWriteBuffer = unsafe extern "C" fn(
        ClCommandQueue,
        ClMem,
        ClUint,
        usize,
        usize,
        *const c_void,
        ClUint,
        *const c_void,
        *mut c_void,
    ) -> ClInt;
    type FnEnqueueReadBuffer = unsafe extern "C" fn(
        ClCommandQueue,
        ClMem,
        ClUint,
        usize,
        usize,
        *mut c_void,
        ClUint,
        *const c_void,
        *mut c_void,
    ) -> ClInt;
    type FnEnqueueNDRangeKernel = unsafe extern "C" fn(
        ClCommandQueue,
        ClKernel,
        ClUint,
        *const usize,
        *const usize,
        *const usize,
        ClUint,
        *const c_void,
        *mut c_void,
    ) -> ClInt;
    type FnFinish = unsafe extern "C" fn(ClCommandQueue) -> ClInt;
    type FnRelease = unsafe extern "C" fn(*mut c_void) -> ClInt;

    struct Lib {
        _handle: *mut c_void,
        get_platform_ids: FnGetPlatformIDs,
        get_device_ids: FnGetDeviceIDs,
        create_context: FnCreateContext,
        create_command_queue: FnCreateCommandQueue,
        create_program_with_source: FnCreateProgramWithSource,
        build_program: FnBuildProgram,
        get_program_build_info: FnGetProgramBuildInfo,
        create_kernel: FnCreateKernel,
        set_kernel_arg: FnSetKernelArg,
        create_buffer: FnCreateBuffer,
        enqueue_write_buffer: FnEnqueueWriteBuffer,
        enqueue_read_buffer: FnEnqueueReadBuffer,
        enqueue_nd_range_kernel: FnEnqueueNDRangeKernel,
        finish: FnFinish,
        release_mem_object: FnRelease,
        release_kernel: FnRelease,
        release_program: FnRelease,
        release_command_queue: FnRelease,
        release_context: FnRelease,
    }

    impl Lib {
        fn load() -> Option<Self> {
            let name = CString::new("libOpenCL.so.1").unwrap();
            let handle = unsafe { dlopen(name.as_ptr(), 1 /* RTLD_LAZY */) };
            if handle.is_null() {
                return None;
            }
            Some(Self {
                _handle: handle,
                get_platform_ids: load_sym!(handle, "clGetPlatformIDs", FnGetPlatformIDs),
                get_device_ids: load_sym!(handle, "clGetDeviceIDs", FnGetDeviceIDs),
                create_context: load_sym!(handle, "clCreateContext", FnCreateContext),
                create_command_queue: load_sym!(
                    handle,
                    "clCreateCommandQueue",
                    FnCreateCommandQueue
                ),
                create_program_with_source: load_sym!(
                    handle,
                    "clCreateProgramWithSource",
                    FnCreateProgramWithSource
                ),
                build_program: load_sym!(handle, "clBuildProgram", FnBuildProgram),
                get_program_build_info: load_sym!(
                    handle,
                    "clGetProgramBuildInfo",
                    FnGetProgramBuildInfo
                ),
                create_kernel: load_sym!(handle, "clCreateKernel", FnCreateKernel),
                set_kernel_arg: load_sym!(handle, "clSetKernelArg", FnSetKernelArg),
                create_buffer: load_sym!(handle, "clCreateBuffer", FnCreateBuffer),
                enqueue_write_buffer: load_sym!(
                    handle,
                    "clEnqueueWriteBuffer",
                    FnEnqueueWriteBuffer
                ),
                enqueue_read_buffer: load_sym!(
                    handle,
                    "clEnqueueReadBuffer",
                    FnEnqueueReadBuffer
                ),
                enqueue_nd_range_kernel: load_sym!(
                    handle,
                    "clEnqueueNDRangeKernel",
                    FnEnqueueNDRangeKernel
                ),
                finish: load_sym!(handle, "clFinish", FnFinish),
                release_mem_object: load_sym!(handle, "clReleaseMemObject", FnRelease),
                release_kernel: load_sym!(handle, "clReleaseKernel", FnRelease),
                release_program: load_sym!(handle, "clReleaseProgram", FnRelease),
                release_command_queue: load_sym!(handle, "clReleaseCommandQueue", FnRelease),
                release_context: load_sym!(handle, "clReleaseContext", FnRelease),
            })
        }
    }

    const KERNEL_SRC: &str = r#"
__kernel void pgemm_hybrid(
    __global const float* X,
    __global const float* Wp,
    __global float* Y,
    const int M, const int Ng, const int K, const int panel0)
{
    __local float xs[64][17];
    __local float ws[128][17];
    const int tid = get_local_id(1) * 16 + get_local_id(0);
    const int bm = get_group_id(0) * 64;
    const int bn = get_group_id(1) * 128;
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    float acc[4][8];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 8; j++)
            acc[i][j] = 0.0f;
    for (int kb = 0; kb < K; kb += 16) {
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const int idx = tid + r * 256;
            const int row = idx >> 4;
            const int col = idx & 15;
            xs[row][col] = (bm + row < M && kb + col < K)
                ? X[(size_t)(bm + row) * K + kb + col] : 0.0f;
        }
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            const int idx = tid + r * 256;
            const int row = idx >> 4;
            const int col = idx & 15;
            const int nrow = bn + row;
            if (nrow < Ng && kb + col < K) {
                const int p = panel0 + (nrow >> 4);
                const int lane = nrow & 15;
                ws[row][col] = Wp[((size_t)p * K + kb + col) * 16 + lane];
            } else {
                ws[row][col] = 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            float av[4], bv[8];
            #pragma unroll
            for (int i = 0; i < 4; i++) av[i] = xs[lx * 4 + i][k];
            #pragma unroll
            for (int j = 0; j < 8; j++) bv[j] = ws[ly * 8 + j][k];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    acc[i][j] = fma(av[i], bv[j], acc[i][j]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int m = bm + lx * 4 + i;
        if (m < M) {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                const int n = bn + ly * 8 + j;
                if (n < Ng) Y[(size_t)m * Ng + n] = acc[i][j];
            }
        }
    }
}
"#;

    struct State {
        weights: HashMap<(usize, usize), ClMem>,
        x_buf: Option<(usize, ClMem)>,
        y_buf: Option<(usize, ClMem)>,
    }

    pub struct GpuGemm {
        lib: Lib,
        context: ClContext,
        queue: ClCommandQueue,
        program: ClProgram,
        kernel: ClKernel,
        state: Mutex<State>,
    }

    unsafe impl Send for GpuGemm {}
    unsafe impl Sync for GpuGemm {}

    impl GpuGemm {
        pub fn new() -> Option<Self> {
            if std::env::var_os("BRR_NO_GPU").is_some() {
                return None;
            }
            let lib = Lib::load()?;
            // Find a GPU device on any platform. Skip CPU implementations
            // (e.g. pocl / llvmpipe).
            let mut np: ClUint = 0;
            unsafe {
                if (lib.get_platform_ids)(0, std::ptr::null_mut(), &mut np) != CL_SUCCESS || np == 0
                {
                    return None;
                }
            }
            let mut platforms = vec![std::ptr::null_mut(); np as usize];
            unsafe {
                if (lib.get_platform_ids)(np, platforms.as_mut_ptr(), &mut np) != CL_SUCCESS {
                    return None;
                }
            }
            let mut device: ClDeviceId = std::ptr::null_mut();
            for p in platforms {
                let mut nd: ClUint = 0;
                let r = unsafe {
                    (lib.get_device_ids)(p, CL_DEVICE_TYPE_GPU, 0, std::ptr::null_mut(), &mut nd)
                };
                if r != CL_SUCCESS || nd == 0 {
                    continue;
                }
                let mut devs = vec![std::ptr::null_mut(); nd as usize];
                if unsafe {
                    (lib.get_device_ids)(p, CL_DEVICE_TYPE_GPU, nd, devs.as_mut_ptr(), &mut nd)
                } == CL_SUCCESS
                    && nd > 0
                {
                    device = devs[0];
                    break;
                }
            }
            if device.is_null() {
                return None;
            }
            let mut err: ClInt = 0;
            let context = unsafe {
                (lib.create_context)(
                    std::ptr::null(),
                    1,
                    &device,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut err,
                )
            };
            if context.is_null() || err != CL_SUCCESS {
                return None;
            }
            let queue = unsafe { (lib.create_command_queue)(context, device, 0, &mut err) };
            if queue.is_null() || err != CL_SUCCESS {
                unsafe { (lib.release_context)(context) };
                return None;
            }
            let src = KERNEL_SRC.as_ptr() as *const c_char;
            let len = KERNEL_SRC.len();
            let program = unsafe {
                (lib.create_program_with_source)(context, 1, &src, &len, &mut err)
            };
            if program.is_null() || err != CL_SUCCESS {
                unsafe {
                    (lib.release_command_queue)(queue);
                    (lib.release_context)(context);
                }
                return None;
            }
            // No fast-math build flags: -cl-fast-relaxed-math (and the
            // implied MAD contraction) breaks CPU bit-parity.
            let opts = CString::new("").unwrap();
            let br = unsafe {
                (lib.build_program)(
                    program,
                    1,
                    &device,
                    opts.as_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            if br != CL_SUCCESS {
                // Keep failures silent unless diagnostics are requested.
                if crate::kernels::env_on("BRR_GPU_DEBUG") {
                    let mut n: usize = 0;
                    unsafe {
                        (lib.get_program_build_info)(
                            program,
                            device,
                            0x1183, // CL_PROGRAM_BUILD_LOG
                            0,
                            std::ptr::null_mut(),
                            &mut n,
                        );
                    }
                    let mut buf = vec![0u8; n.max(1)];
                    unsafe {
                        (lib.get_program_build_info)(
                            program,
                            device,
                            0x1183,
                            buf.len(),
                            buf.as_mut_ptr() as *mut c_void,
                            &mut n,
                        );
                    }
                    eprintln!(
                        "[opencl] build failed: {}",
                        String::from_utf8_lossy(&buf[..n.min(buf.len())])
                    );
                }
                unsafe {
                    (lib.release_program)(program);
                    (lib.release_command_queue)(queue);
                    (lib.release_context)(context);
                }
                return None;
            }
            let kname = CString::new("pgemm_hybrid").unwrap();
            let kernel = unsafe { (lib.create_kernel)(program, kname.as_ptr(), &mut err) };
            if kernel.is_null() || err != CL_SUCCESS {
                unsafe {
                    (lib.release_program)(program);
                    (lib.release_command_queue)(queue);
                    (lib.release_context)(context);
                }
                return None;
            }
            Some(Self {
                lib,
                context,
                queue,
                program,
                kernel,
                state: Mutex::new(State {
                    weights: HashMap::new(),
                    x_buf: None,
                    y_buf: None,
                }),
            })
        }

        fn ensure_buf(
            &self,
            slot: &mut Option<(usize, ClMem)>,
            bytes: usize,
            flags: u64,
        ) -> Option<ClMem> {
            if let Some((cap, mem)) = slot {
                if *cap >= bytes {
                    return Some(*mem);
                }
                unsafe { (self.lib.release_mem_object)(*mem) };
                *slot = None;
            }
            let mut err: ClInt = 0;
            let mem = unsafe {
                (self.lib.create_buffer)(
                    self.context,
                    flags,
                    bytes.max(1),
                    std::ptr::null_mut(),
                    &mut err,
                )
            };
            if mem.is_null() || err != CL_SUCCESS {
                return None;
            }
            *slot = Some((bytes, mem));
            Some(mem)
        }

        /// Execute a hybrid CPU+GPU GEMM `y[m,n] = x[m,k] * W[n,k]^T`
        /// (`wp` is panel-packed). Returns `false` to request the normal CPU
        /// path. Handles env toggles and size heuristics internally.
        pub unsafe fn hybrid_gemm(
            &self,
            x: &[f32],
            m: usize,
            k: usize,
            wp: &[f32],
            n: usize,
            y: *mut f32,
            cpu_gemm: impl FnOnce(usize),
            threads: usize,
        ) -> bool {
            if m < 64 || k < 64 || n < 128 || n % 16 != 0 {
                return false;
            }
            let flops = 2u64 * m as u64 * n as u64 * k as u64;
            let force = crate::kernels::env_on("BRR_GPU_FORCE");
            if !force && flops < 800_000_000 {
                return false;
            }
            let frac_pct: usize = std::env::var("BRR_GPU_FRAC")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(match threads {
                    0 | 1 => 60,
                    2 => 50,
                    3 => 35,
                    _ => 20,
                })
                .min(80);
            let mut gpu_n = (n * frac_pct / 100) / 16 * 16;
            if gpu_n < 64 || gpu_n > n - 16 {
                return false;
            }
            if gpu_n > n - 16 {
                gpu_n = n - 16;
            }
            let n_cpu = n - gpu_n;
            let panel0 = (n_cpu / 16) as i32;

            // Resolve/upload buffers under the state lock.
            let (w_mem, x_mem, y_mem) = {
                let mut st = match self.state.lock() {
                    Ok(g) => g,
                    Err(_) => return false,
                };
                let w_mem = if let Some(&mem) = st.weights.get(&(wp.as_ptr() as usize, wp.len()))
                {
                    mem
                } else {
                    let mut err: ClInt = 0;
                    let mem = (self.lib.create_buffer)(
                        self.context,
                        CL_MEM_READ_ONLY,
                        wp.len() * 4,
                        std::ptr::null_mut(),
                        &mut err,
                    );
                    if mem.is_null() || err != CL_SUCCESS {
                        return false;
                    }
                    let r = (self.lib.enqueue_write_buffer)(
                        self.queue,
                        mem,
                        1,
                        0,
                        wp.len() * 4,
                        wp.as_ptr() as *const c_void,
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                    );
                    if r != CL_SUCCESS {
                        (self.lib.release_mem_object)(mem);
                        return false;
                    }
                    st.weights.insert((wp.as_ptr() as usize, wp.len()), mem);
                    mem
                };
                let Some(x_mem) = self.ensure_buf(&mut st.x_buf, m * k * 4, CL_MEM_READ_WRITE)
                else {
                    return false;
                };
                let Some(y_mem) = self.ensure_buf(&mut st.y_buf, m * gpu_n * 4, CL_MEM_READ_WRITE)
                else {
                    return false;
                };
                (w_mem, x_mem, y_mem)
            };

            // Make sure no previous GPU work still uses x/y buffers.
            (self.lib.finish)(self.queue);
            let r = (self.lib.enqueue_write_buffer)(
                self.queue,
                x_mem,
                1,
                0,
                m * k * 4,
                x.as_ptr() as *const c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            if r != CL_SUCCESS {
                return false;
            }
            let m_i = m as i32;
            let ng_i = gpu_n as i32;
            let k_i = k as i32;
            let p0_i = panel0;
            let args = [
                (&x_mem as *const ClMem) as *const c_void,
                (&w_mem as *const ClMem) as *const c_void,
                (&y_mem as *const ClMem) as *const c_void,
                (&m_i as *const i32) as *const c_void,
                (&ng_i as *const i32) as *const c_void,
                (&k_i as *const i32) as *const c_void,
                (&p0_i as *const i32) as *const c_void,
            ];
            // Exact per-argument sizes: passing 8 for the i32 scalars
            // makes clSetKernelArg fail (or read garbage) on strict drivers.
            let arg_sizes = [
                std::mem::size_of::<ClMem>(),
                std::mem::size_of::<ClMem>(),
                std::mem::size_of::<ClMem>(),
                std::mem::size_of::<i32>(),
                std::mem::size_of::<i32>(),
                std::mem::size_of::<i32>(),
                std::mem::size_of::<i32>(),
            ];
            for (i, a) in args.iter().enumerate() {
                if (self.lib.set_kernel_arg)(self.kernel, i as u32, arg_sizes[i], *a) != CL_SUCCESS {
                    return false;
                }
            }
            let global = [
                ((m + 63) / 64) * 16,
                ((gpu_n + 127) / 128) * 16,
                1usize,
            ];
            let local = [16usize, 16usize, 1usize];
            let r = (self.lib.enqueue_nd_range_kernel)(
                self.queue,
                self.kernel,
                3,
                std::ptr::null(),
                global.as_ptr(),
                local.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            if r != CL_SUCCESS {
                return false;
            }

            // CPU runs the leading columns while the GPU kernel is in flight.
            // The callback calls the normal CPU GEMM restricted to `n_cpu`.
            cpu_gemm(n_cpu);

            let mut gout = vec![0f32; m * gpu_n];
            let r = (self.lib.enqueue_read_buffer)(
                self.queue,
                y_mem,
                1,
                0,
                m * gpu_n * 4,
                gout.as_mut_ptr() as *mut c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            if r != CL_SUCCESS {
                (self.lib.finish)(self.queue);
                return false;
            }
            (self.lib.finish)(self.queue);
            let yslice = unsafe { std::slice::from_raw_parts_mut(y, m * n) };
            for rrow in 0..m {
                yslice[rrow * n + n_cpu..(rrow + 1) * n]
                    .copy_from_slice(&gout[rrow * gpu_n..(rrow + 1) * gpu_n]);
            }
            let _ = threads;
            true
        }
    }

    impl Drop for GpuGemm {
        fn drop(&mut self) {
            if let Ok(mut st) = self.state.lock() {
                for (_, mem) in st.weights.drain() {
                    unsafe { (self.lib.release_mem_object)(mem) };
                }
                if let Some((_, mem)) = st.x_buf.take() {
                    unsafe { (self.lib.release_mem_object)(mem) };
                }
                if let Some((_, mem)) = st.y_buf.take() {
                    unsafe { (self.lib.release_mem_object)(mem) };
                }
            }
            unsafe {
                (self.lib.release_kernel)(self.kernel);
                (self.lib.release_program)(self.program);
                (self.lib.release_command_queue)(self.queue);
                (self.lib.release_context)(self.context);
            }
        }
    }

}

#[cfg(not(target_os = "linux"))]
mod imp {
    pub struct GpuGemm;
    impl GpuGemm {
        pub fn new() -> Option<Self> {
            None
        }
        pub unsafe fn hybrid_gemm(
            &self,
            _x: &[f32],
            _m: usize,
            _k: usize,
            _wp: &[f32],
            _n: usize,
            _y: *mut f32,
            _cpu_gemm: impl FnOnce(usize),
            _threads: usize,
        ) -> bool {
            false
        }
    }
}

pub use imp::GpuGemm;
