//! Tiny persistent fork-join thread pool (std only).
//!
//! `Pool::run(&f)` calls `f(worker_index)` on `n` threads in parallel: the
//! calling thread is worker 0, helper threads are 1..n. The closure may borrow
//! from the caller's stack, and `run` does not return until every worker has
//! finished. Spawning happens once at pool construction, so repeated small
//! parallel regions (one per matvec) cost only a wakeup round trip.
//!
//! Wakeup uses a generation counter: helpers spin briefly (`spin_loop`) on
//! the atomic generation so back-to-back parallel regions (the inference
//! loop issues ~150 per token) avoid futex sleep/wake latency, then fall
//! back to a condvar sleep. The caller likewise spins briefly for the done
//! counter before condvar-waiting. The spin budgets are bounded (~tens of
//! microseconds) so idle helpers never busy-wait indefinitely.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// PAUSE iterations before sleeping/waiting (~1000 pauses ≈ 50µs on Comet
/// Lake at ~2.8GHz; the exact budget is not critical, only boundedness).
const SPIN: usize = 2000;

/// Cache-line padding for atomics touched by different participants in the
/// barrier (workers spin on `generation` while finishing workers update
/// `done`, and `start_waiters` is shared between sleeping helpers and the
/// caller).
#[repr(align(64))]
struct Padded<T>(T);

struct State {
    waiting_done: bool,
}

struct Inner {
    n_helpers: usize,
    spin: usize,
    generation: Padded<AtomicU64>,
    done: Padded<AtomicUsize>,
    func_data: AtomicUsize,
    func_vtable: AtomicUsize,
    start_waiters: Padded<AtomicUsize>,
    shutdown: AtomicBool,
    state: Mutex<State>,
    start_cv: Condvar,
    done_cv: Condvar,
}

pub struct Pool {
    n: usize,
    inner: Arc<Inner>,
    handles: Vec<JoinHandle<()>>,
    enabled: AtomicBool,
}

// The raw function pointer stored in `State` is only ever invoked while the
// caller of `run` is blocked (spinning or waiting) for all helpers, so
// Send/Sync are sound.
unsafe impl Send for Pool {}
unsafe impl Sync for Pool {}

#[inline]
fn split_fat<T: ?Sized>(p: *const T) -> (usize, usize) {
    debug_assert_eq!(std::mem::size_of::<*const T>(), 2 * std::mem::size_of::<usize>());
    unsafe { std::mem::transmute_copy(&p) }
}

#[inline]
fn join_fat<T: ?Sized>(data: usize, vtable: usize) -> *const T {
    let p = (data, vtable);
    debug_assert_eq!(std::mem::size_of::<*const T>(), 2 * std::mem::size_of::<usize>());
    unsafe { std::mem::transmute_copy(&p) }
}

impl Pool {
    pub fn new(n: usize) -> Self {
        Self::new_with_spin(n, SPIN)
    }

    /// Like [`Pool::new`] with an explicit worker spin budget (PAUSE
    /// iterations before sleeping), useful for tests or auxiliary pools whose
    /// helpers should go to sleep immediately.
    pub fn new_with_spin(n: usize, spin: usize) -> Self {
        let n = n.max(1);
        let n_helpers = n - 1;
        let inner = Arc::new(Inner {
            n_helpers,
            spin,
            generation: Padded(AtomicU64::new(0)),
            done: Padded(AtomicUsize::new(0)),
            func_data: AtomicUsize::new(0),
            func_vtable: AtomicUsize::new(0),
            start_waiters: Padded(AtomicUsize::new(0)),
            shutdown: AtomicBool::new(false),
            state: Mutex::new(State { waiting_done: false }),
            start_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(n_helpers);
        for idx in 0..n_helpers {
            let inner = Arc::clone(&inner);
            handles.push(
                thread::Builder::new()
                    .name(format!("brr-worker-{}", idx + 1))
                    .spawn(move || worker_loop(inner, idx + 1))
                    .expect("spawn worker"),
            );
        }
        Self { n, inner, handles, enabled: AtomicBool::new(true) }
    }

    #[inline]
    pub fn threads(&self) -> usize {
        self.n
    }

    /// Run `f` on all pool threads. `f` must not block waiting on another
    /// `Pool::run` (no nested parallelism).
    pub fn run<F: Fn(usize) + Sync>(&self, f: F) {
        if self.n <= 1 || !self.enabled.load(Ordering::Relaxed) {
            // Serial fallback must still invoke every worker index:
            // partitioned closures assume 0..n coverage.
            for idx in 0..self.n {
                f(idx);
            }
            return;
        }
        let notify_start = {
            let _st = self.inner.state.lock().unwrap();
            let fp: *const (dyn Fn(usize) + Sync) = &f;
            let (data, vtable) = split_fat(fp);
            self.inner.func_data.store(data, Ordering::Relaxed);
            self.inner.func_vtable.store(vtable, Ordering::Relaxed);
            self.inner.done.0.store(0, Ordering::Relaxed);
            // Release-publish the generation after the func words; helpers
            // that are spinning acquire the generation and read the words
            // without taking the mutex. Sleeping helpers synchronize through
            // the mutex + condvar handshake below.
            self.inner.generation.0.fetch_add(1, Ordering::Release);
            self.inner.start_waiters.0.load(Ordering::Relaxed) > 0
        };
        if notify_start {
            self.inner.start_cv.notify_all();
        }
        f(0);
        // Spin briefly for helpers to finish, then condvar-wait. Helpers
        // waiting for the next start on the spin path never take the mutex,
        // and start/done condvar notifications are issued only when the other
        // side is actually parked (no futex wake on the normal active path).
        for _ in 0..SPIN {
            if self.inner.done.0.load(Ordering::Acquire) >= self.inner.n_helpers {
                return;
            }
            std::hint::spin_loop();
        }
        let mut st = self.inner.state.lock().unwrap();
        while self.inner.done.0.load(Ordering::Acquire) < self.inner.n_helpers {
            st.waiting_done = true;
            st = self.inner.done_cv.wait(st).unwrap();
        }
        st.waiting_done = false;
    }

    /// Disable parallelism for debugging (all work runs on the caller thread).
    pub fn set_enabled(&self, on: bool) {
        self.enabled.store(on, Ordering::Relaxed);
    }
}

/// Wait until the generation differs from `my_gen`. Returns true on shutdown.
fn wait_new_gen(inner: &Inner, my_gen: u64) -> bool {
    // Spin phase: catch back-to-back runs without taking the mutex.
    for _ in 0..inner.spin {
        if inner.generation.0.load(Ordering::Acquire) != my_gen {
            return false;
        }
        std::hint::spin_loop();
    }
    // Sleep phase: condvar, rechecking the atomic generation under the lock
    // (the caller bumps the generation while holding the lock, then notifies
    // if `start_waiters` is non-zero, so no wakeup can be missed).
    let mut st = inner.state.lock().unwrap();
    loop {
        if inner.shutdown.load(Ordering::Acquire) {
            return true;
        }
        if inner.generation.0.load(Ordering::Acquire) != my_gen {
            return false;
        }
        inner.start_waiters.0.fetch_add(1, Ordering::Relaxed);
        st = inner.start_cv.wait(st).unwrap();
        inner.start_waiters.0.fetch_sub(1, Ordering::Relaxed);
    }
}

fn worker_loop(inner: Arc<Inner>, worker_idx: usize) {
    let mut my_gen: u64 = 0;
    loop {
        if wait_new_gen(&inner, my_gen) {
            return;
        }
        if inner.shutdown.load(Ordering::Acquire) {
            return;
        }
        my_gen = inner.generation.0.load(Ordering::Acquire);
        let data = inner.func_data.load(Ordering::Relaxed);
        let vtable = inner.func_vtable.load(Ordering::Relaxed);
        let fp = join_fat::<dyn Fn(usize) + Sync>(data, vtable);
        unsafe { (*fp)(worker_idx) };
        let done = inner.done.0.fetch_add(1, Ordering::AcqRel) + 1;
        if done == inner.n_helpers {
            let mut st = inner.state.lock().unwrap();
            if st.waiting_done {
                inner.done_cv.notify_all();
                st.waiting_done = false;
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        {
            let _st = self.inner.state.lock().unwrap();
            self.inner.shutdown.store(true, Ordering::Release);
            self.inner.generation.0.fetch_add(1, Ordering::Release);
            self.inner.start_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}


/// Number of physical CPU cores when detectable (Linux `/proc/cpuinfo`
/// `physical id` + `core id` pairs), falling back to `available_parallelism`.
/// Used to keep SMT siblings from oversubscribing compute/memory-bound work
/// while still allowing targeted phases (e.g. head requantization) to use all
/// logical threads.
pub fn physical_cores() -> usize {
    // Cached: lazy W8/panel builds call this once per weight matrix.
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CORES.get_or_init(|| {
        #[cfg(target_os = "linux")]
        {
            if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
                let mut seen = std::collections::HashSet::new();
                let (mut phys, mut core) = (0u32, 0u32);
                let mut have = false;
                for line in info.lines() {
                    if line.is_empty() {
                        if have {
                            seen.insert((phys, core));
                        }
                        have = false;
                    } else if let Some(v) = line.strip_prefix("physical id") {
                        phys = v.split(':').nth(1).and_then(|x| x.trim().parse().ok()).unwrap_or(0);
                        have = true;
                    } else if let Some(v) = line.strip_prefix("core id") {
                        core = v.split(':').nth(1).and_then(|x| x.trim().parse().ok()).unwrap_or(0);
                        have = true;
                    }
                }
                if have {
                    seen.insert((phys, core));
                }
                if !seen.is_empty() {
                    return seen.len();
                }
            }
        }
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
    })
}

/// Split `[0, total)` into `n` contiguous ranges.
#[inline]
pub fn split_range(total: usize, n: usize, idx: usize) -> (usize, usize) {
    if n == 0 {
        return (0, 0);
    }
    let base = total / n;
    let rem = total % n;
    let start = idx * base + idx.min(rem);
    let len = base + if idx < rem { 1 } else { 0 };
    (start, start + len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn run_invokes_every_worker() {
        for n in [1usize, 2, 4, 8] {
            let pool = Pool::new(n);
            for _ in 0..200 {
                let count = AtomicUsize::new(0);
                let seen = std::sync::Mutex::new([false; 8]);
                pool.run(|idx| {
                    count.fetch_add(1, Ordering::SeqCst);
                    seen.lock().unwrap()[idx] = true;
                });
                assert_eq!(count.load(Ordering::SeqCst), n, "n={n}");
                let seen = seen.lock().unwrap();
                for i in 0..n {
                    assert!(seen[i], "n={n} worker {i} not invoked");
                }
            }
        }
    }

    #[test]
    fn run_disabled_is_sequential() {
        let pool = Pool::new(4);
        pool.set_enabled(false);
        let seen = std::sync::Mutex::new([false; 4]);
        pool.run(|idx| {
            seen.lock().unwrap()[idx] = true;
        });
        let seen = seen.lock().unwrap();
        for i in 0..4 {
            assert!(seen[i], "disabled run must invoke worker {i}");
        }
    }

    #[test]
    fn run_sleeping_workers_wake() {
        // spin=0 forces every helper through the condvar sleep/wake path.
        let pool = Pool::new_with_spin(4, 0);
        for i in 0..50 {
            let count = AtomicUsize::new(0);
            pool.run(|_| {
                count.fetch_add(1, Ordering::SeqCst);
            });
            assert_eq!(count.load(Ordering::SeqCst), 4, "iter {i}");
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }

    #[test]
    fn caller_waits_for_slow_helper() {
        let pool = Pool::new(2);
        for i in 0..5 {
            let count = AtomicUsize::new(0);
            pool.run(|idx| {
                if idx == 1 {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                count.fetch_add(1, Ordering::SeqCst);
            });
            assert_eq!(count.load(Ordering::SeqCst), 2, "iter {i}");
        }
    }
}
