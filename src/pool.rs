//! Tiny persistent fork-join thread pool (std only).
//!
//! `Pool::run(&f)` calls `f(worker_index)` on `n` threads in parallel: the
//! calling thread is worker 0, helper threads are 1..n. The closure may borrow
//! from the caller's stack, and `run` does not return until every worker has
//! finished. Spawning happens once at pool construction, so repeated small
//! parallel regions (one per matvec) cost only a condvar round trip.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

struct State {
    generation: u64,
    done: usize,
    func: (usize, usize), // fat pointer to dyn Fn(usize) + Sync, split into words
    shutdown: bool,
}

struct Inner {
    n_helpers: usize,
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
// caller of `run` is blocked waiting for all helpers, so Send/Sync are sound.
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
        let n = n.max(1);
        let n_helpers = n - 1;
        let inner = Arc::new(Inner {
            n_helpers,
            state: Mutex::new(State { generation: 0, done: 0, func: (0, 0), shutdown: false }),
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
            f(0);
            return;
        }
        {
            let mut st = self.inner.state.lock().unwrap();
            let fp: *const (dyn Fn(usize) + Sync) = &f;
            st.func = split_fat(fp);
            st.done = 0;
            st.generation = st.generation.wrapping_add(1);
            self.inner.start_cv.notify_all();
        }
        f(0);
        let mut st = self.inner.state.lock().unwrap();
        while st.done < self.inner.n_helpers {
            st = self.inner.done_cv.wait(st).unwrap();
        }
    }

    /// Disable parallelism for debugging (all work runs on the caller thread).
    pub fn set_enabled(&self, on: bool) {
        self.enabled.store(on, Ordering::Relaxed);
    }
}

fn worker_loop(inner: Arc<Inner>, worker_idx: usize) {
    let mut my_gen: u64 = 0;
    loop {
        let (data, vtable, func_gen);
        {
            let mut st = inner.state.lock().unwrap();
            loop {
                if st.shutdown {
                    return;
                }
                if st.generation != my_gen {
                    break;
                }
                st = inner.start_cv.wait(st).unwrap();
            }
            my_gen = st.generation;
            func_gen = st.generation;
            data = st.func.0;
            vtable = st.func.1;
        }
        let _ = func_gen;
        let fp = join_fat::<dyn Fn(usize) + Sync>(data, vtable);
        unsafe { (*fp)(worker_idx) };
        let mut st = inner.state.lock().unwrap();
        st.done += 1;
        if st.done == inner.n_helpers {
            inner.done_cv.notify_all();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        {
            let mut st = self.inner.state.lock().unwrap();
            st.shutdown = true;
            st.generation = st.generation.wrapping_add(1);
            self.inner.start_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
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
