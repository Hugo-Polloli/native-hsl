//! Panic-safe, fork-safe, zero-UB lock-free work-stealing task-DAG thread pool with
//! deadlock-free idle-aware depth-1 nested parallelism for multifrontal sparse factorization.
//!
//! Architecture (fused B13 + B02):
//! - **Single-thread zero-overhead fast path**: `num_threads == 1` spawns 0 background threads
//!   and runs all work inline with zero synchronization overhead.
//! - **Direct inline parent continuation**: when a worker finishes a child task and decrements
//!   `remaining_deps[parent]` from 1 to 0 (`AcqRel`), it continues directly into `parent` on the
//!   same core with zero queue/lock traffic and warm L1/L2 cache for contribution blocks.
//! - **100%-safe lock-free per-worker Chase-Lev deques + work-stealing**: cache-line-padded
//!   fixed-capacity `Box<[AtomicU32]>` deques (zero `unsafe`, zero ABA/reclamation hazards)
//!   paired with a critical-path-sorted initial task slice and Dekker-ordered hybrid
//!   spin/yield/park.
//! - **2D subtree coarsening (vertical + horizontal sibling batching)**: collapses small subtrees
//!   and sibling batches (`<= 50k` FLOPs) into contiguous `TaskKind::Range` / `RangeList` /
//!   `NodeList` batches using a single `O(N)` `Vec<u32>` (`COARSE_BIT` packing), plus `O(T)`
//!   top-down critical-path priority (`cp_to_root`).
//! - **Deadlock-free idle-aware depth-1 nested parallelism**:
//!   - `has_idle_workers(&self) -> bool`: lock-free atomic hint telling callers whether workers
//!     are currently free to help with intra-front parallelism.
//!   - `parallel_for_nested(&self, count, f)`: safe to call from inside `execute_dag` workers
//!     without deadlocking. Idle/available DAG workers help execute open leaf sub-jobs before
//!     taking new DAG work; nested calls from inside a leaf sub-job fall back inline (depth-1
//!     strictly acyclic wait graph).
//! - **Panic safety & fork safety**: panics in DAG tasks, `parallel_for`, or `parallel_for_nested`
//!   are caught on workers, cancel cleanly without deadlocking or poisoning the pool, and unwind
//!   on the calling thread; post-`fork()` child processes fall back inline and never join parent
//!   thread handles.
//! - **Strict scoped lifetime barrier**: `PublishGuard` / `InFlightGuard` and `SubSlotGuard` /
//!   `HelperGuard` guarantee all workers have exited before any stack-allocated job drops.

use std::any::Any;
use std::cell::Cell;
use std::cmp::Ordering as CmpOrdering;
use std::collections::BinaryHeap;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{
    AtomicBool, AtomicIsize, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence,
};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

// ============================================================================
// Pool Constants & Scheduling Configuration
// ============================================================================

/// Active hybrid spin duration (ns) for a background worker that just completed a job,
/// eliminating Windows `Condvar` wakeup jitter during back-to-back `parallel_for` /
/// `execute_dag` / IPM `refactor_values` calls without burning CPU when idle.
const WORKER_SPIN_NS: u64 = 150_000;

/// Short spin iterations before parking when a worker has not just run a job (cold startup
/// or skipped due to an active worker cap).
const WORKER_COLD_SPIN_ITERS: usize = 64;

/// Active hybrid spin duration (ns) on the calling thread in `PublishGuard::drop` while
/// waiting for the last background worker to exit `run_worker`.
const CALLER_JOIN_SPIN_NS: u64 = 100_000;

/// Active hybrid spin duration (ns) for an idle worker inside a live `DagJob` before
/// yielding/parking on `park_cvar`, enabling sub-microsecond reaction to `parallel_for_nested`
/// sub-jobs and newly unlocked DAG parents.
const DAG_IDLE_SPIN_NS: u64 = 80_000;

/// Spin iterations between `Instant::now()` checks (amortizes QPC cost to < 1%).
const SPIN_TIME_CHECK_STRIDE: usize = 64;

/// Yield iterations inside `DagJob` before parking on `park_cvar`.
const DAG_IDLE_YIELD_ITERS: usize = 4;

/// Packed `PoolInner::job_state` layout:
/// - Bit 63: `PUBLISHED_BIT` (`1` while a job is open for workers to enter)
/// - Bit 62: `SHUTDOWN_BIT` (`1` when pool is shutting down)
/// - Bits 24..61 (38 bits): monotonic job generation (`1..=GEN_MASK`)
/// - Bits 0..23 (24 bits): `in_flight_workers` currently inside `run_worker`
const PUBLISHED_BIT: u64 = 1u64 << 63;
const SHUTDOWN_BIT: u64 = 1u64 << 62;
const COUNT_BITS: u32 = 24;
const COUNT_MASK: u64 = (1u64 << COUNT_BITS) - 1;
const GEN_SHIFT: u32 = COUNT_BITS;
const GEN_MASK: u64 = (1u64 << 38) - 1;

/// Sentinel parent task index indicating a root task.
const NO_PARENT: u32 = u32::MAX;

/// High bit used to pack `is_coarse` into `meta: Vec<u32>` (zero extra `O(N)` allocation).
const COARSE_BIT: u32 = 1u32 << 31;
const SIZE_MASK: u32 = !COARSE_BIT;

/// Default subtree coarsening threshold in FLOPs.
pub const DEFAULT_COARSEN_THRESHOLD: f64 = 250_000.0;

/// Tunable scheduling policy for `DagThreadPool::execute_dag_with_config`.
#[derive(Clone, Copy, Debug)]
pub struct DagScheduleConfig {
    /// Subtrees / sibling batches with cumulative work <= this threshold are bundled.
    /// Set to `0.0` to disable coarsening completely.
    pub coarsen_threshold: f64,
    /// Bundle coarse sibling subtrees sharing the same parent (or roots) into coarse batches.
    pub sibling_batching: bool,
    /// Execute a newly unlocked parent (`remaining_deps.fetch_sub(1) == 1`) immediately inline.
    pub inline_continuation: bool,
    /// Rank initial tasks by top-down critical-path distance to root (`cp_to_root`) instead
    /// of bottom-up `subtree_flops`.
    pub critical_path_priority: bool,
    /// If finite and the next unclaimed initial task has priority `> parent.weight * ratio`,
    /// defer `parent` to the worker's local Chase-Lev deque instead of continuing inline.
    /// Set to `f64::INFINITY` to always continue inline.
    pub inline_preempt_ratio: f64,
}

impl Default for DagScheduleConfig {
    fn default() -> Self {
        Self {
            coarsen_threshold: DEFAULT_COARSEN_THRESHOLD,
            sibling_batching: true,
            inline_continuation: true,
            critical_path_priority: true,
            inline_preempt_ratio: 2.0,
        }
    }
}

/// Execution telemetry collected during `execute_dag_with_stats`.
#[derive(Clone, Copy, Debug, Default)]
pub struct DagExecStats {
    pub num_nodes: usize,
    pub num_tasks: usize,
    pub num_initial_tasks: usize,
    pub dfs_contiguous: bool,
    pub inline_continuations: usize,
    pub deque_pushes: usize,
    pub deque_pops: usize,
    pub steals: usize,
    pub init_claims: usize,
    pub parks: usize,
}

// ============================================================================
// Thread-Local Re-entrancy & Active Nested-Host Guards
// ============================================================================

#[derive(Clone, Copy)]
struct ActiveHost {
    pool_id: usize,
    worker_id: usize,
    host: *const NestedHost,
}

thread_local! {
    /// True while the current thread is executing a task dispatched by any `DagThreadPool`.
    /// Prevents deadlock on re-entrant `execute_dag` / `parallel_for` calls.
    static IN_WORKER: Cell<bool> = const { Cell::new(false) };

    /// True while the current thread is executing inside a depth-1 `parallel_for_nested`
    /// leaf sub-job. Any deeper `parallel_for_nested` call falls back inline, keeping the
    /// wait graph strictly acyclic (depth 1).
    static IN_NESTED_SUBJOB: Cell<bool> = const { Cell::new(false) };

    /// Points to the active `DagJob`'s `NestedHost` for the current worker thread.
    /// Guaranteed valid while inside `DagJob::run_worker` (strictly nested inside
    /// `InFlightGuard` / `PublishGuard`).
    static ACTIVE_HOST: Cell<Option<ActiveHost>> = const { Cell::new(None) };

    /// Active worker index in `0..num_threads` (`0` for the caller thread, `1..num_threads`
    /// for background workers) while executing inside `DagThreadPool::parallel_for` (`ParallelForJob`).
    static CURRENT_WORKER_ID: Cell<usize> = const { Cell::new(0) };
}

/// Returns the active worker index (`0..pool.num_threads()`) for the calling thread while
/// executing inside `DagThreadPool::parallel_for` (`ParallelForJob`), enabling lock-free
/// thread-private scratch indexing without thread-local mutexes. Returns `0` outside
/// `parallel_for` (including inside `execute_dag`).
#[inline]
pub fn current_worker_id() -> usize {
    CURRENT_WORKER_ID.with(Cell::get)
}

struct WorkerIdGuard {
    prev: usize,
}

impl WorkerIdGuard {
    #[inline]
    fn enter(worker_id: usize) -> Self {
        let prev = CURRENT_WORKER_ID.with(|cell| {
            let old = cell.get();
            cell.set(worker_id);
            old
        });
        Self { prev }
    }
}

impl Drop for WorkerIdGuard {
    #[inline]
    fn drop(&mut self) {
        CURRENT_WORKER_ID.with(|cell| cell.set(self.prev));
    }
}

struct InWorkerGuard {
    prev: bool,
}

impl InWorkerGuard {
    #[inline]
    fn enter() -> Self {
        let prev = IN_WORKER.with(|flag| {
            let old = flag.get();
            flag.set(true);
            old
        });
        Self { prev }
    }
}

impl Drop for InWorkerGuard {
    #[inline]
    fn drop(&mut self) {
        IN_WORKER.with(|flag| flag.set(self.prev));
    }
}

struct InNestedSubjobGuard {
    prev: bool,
}

impl InNestedSubjobGuard {
    #[inline]
    fn enter() -> Self {
        let prev = IN_NESTED_SUBJOB.with(|flag| {
            let old = flag.get();
            flag.set(true);
            old
        });
        Self { prev }
    }
}

impl Drop for InNestedSubjobGuard {
    #[inline]
    fn drop(&mut self) {
        IN_NESTED_SUBJOB.with(|flag| flag.set(self.prev));
    }
}

struct ActiveHostGuard {
    prev: Option<ActiveHost>,
}

impl ActiveHostGuard {
    #[inline]
    fn enter(pool_id: usize, worker_id: usize, host: &NestedHost) -> Self {
        let cur = Some(ActiveHost {
            pool_id,
            worker_id,
            host: host as *const NestedHost,
        });
        let prev = ACTIVE_HOST.with(|slot| {
            let old = slot.get();
            slot.set(cur);
            old
        });
        Self { prev }
    }
}

impl Drop for ActiveHostGuard {
    #[inline]
    fn drop(&mut self) {
        ACTIVE_HOST.with(|slot| slot.set(self.prev));
    }
}

// ============================================================================
// Cache-Line Padded 100%-Safe Lock-Free Chase-Lev Work-Stealing Deque
// ============================================================================

#[repr(align(64))]
struct CachePadded<T>(T);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Steal {
    Success(u32),
    Empty,
    Retry,
}

/// Fixed-capacity lock-free Chase-Lev work-stealing deque storing `u32` task indices.
///
/// # Zero-UB Guarantee
/// Uses `Box<[AtomicU32]>` allocated once per job and dropped only after `PublishGuard`
/// proves all workers have exited `run_worker`. Every slot access is atomic, so even a
/// thief's speculative load racing with an owner wrap-around before a failed CAS on `top`
/// is 100% data-race-free under the Rust/C++20 memory model (zero `unsafe`).
struct WorkStealingDeque {
    top: CachePadded<AtomicIsize>,
    bottom: CachePadded<AtomicIsize>,
    buf: Box<[AtomicU32]>,
    mask: usize,
}

impl WorkStealingDeque {
    fn new(min_capacity: usize) -> Self {
        let cap = min_capacity.max(16).next_power_of_two();
        let buf: Vec<AtomicU32> = (0..cap).map(|_| AtomicU32::new(0)).collect();
        Self {
            top: CachePadded(AtomicIsize::new(0)),
            bottom: CachePadded(AtomicIsize::new(0)),
            buf: buf.into_boxed_slice(),
            mask: cap - 1,
        }
    }

    /// Push a task index onto the bottom of the deque. Called ONLY by the owning worker.
    /// Returns `false` if the ring buffer is full (caller falls back to cold overflow queue).
    #[inline]
    fn push(&self, task_id: u32) -> bool {
        let b = self.bottom.0.load(Ordering::Relaxed);
        let t = self.top.0.load(Ordering::Acquire);
        if b.wrapping_sub(t) >= self.buf.len() as isize {
            return false;
        }
        self.buf[(b as usize) & self.mask].store(task_id, Ordering::Relaxed);
        self.bottom.0.store(b.wrapping_add(1), Ordering::Release);
        true
    }

    /// Pop a task index from the bottom of the deque (LIFO). Called ONLY by the owning worker.
    #[inline]
    fn pop(&self) -> Option<u32> {
        let b = self.bottom.0.load(Ordering::Relaxed).wrapping_sub(1);
        self.bottom.0.store(b, Ordering::Relaxed);
        fence(Ordering::SeqCst);
        let t = self.top.0.load(Ordering::Relaxed);
        let size = b.wrapping_sub(t);
        if size < 0 {
            self.bottom.0.store(b.wrapping_add(1), Ordering::Relaxed);
            return None;
        }
        let task_id = self.buf[(b as usize) & self.mask].load(Ordering::Relaxed);
        if size > 0 {
            return Some(task_id);
        }
        let won = self
            .top
            .0
            .compare_exchange(t, t.wrapping_add(1), Ordering::SeqCst, Ordering::Relaxed)
            .is_ok();
        self.bottom.0.store(b.wrapping_add(1), Ordering::Relaxed);
        if won { Some(task_id) } else { None }
    }

    /// Steal a task index from the top of the deque (FIFO). Safe to call from any thief thread.
    #[inline]
    fn steal(&self) -> Steal {
        let t = self.top.0.load(Ordering::Acquire);
        fence(Ordering::SeqCst);
        let b = self.bottom.0.load(Ordering::Acquire);
        if t.wrapping_sub(b) < 0 {
            let task_id = self.buf[(t as usize) & self.mask].load(Ordering::Relaxed);
            if self
                .top
                .0
                .compare_exchange(t, t.wrapping_add(1), Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            {
                Steal::Success(task_id)
            } else {
                Steal::Retry
            }
        } else {
            Steal::Empty
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        let t = self.top.0.load(Ordering::Acquire);
        let b = self.bottom.0.load(Ordering::Acquire);
        t.wrapping_sub(b) >= 0
    }
}

// ============================================================================
// Depth-1 Acyclic Nested Leaf Sub-Job Hub (Deadlock-Free, Panic-Safe, Zero-UB)
// ============================================================================

struct LeafSubJob<'a> {
    count: usize,
    chunk: usize,
    next: CachePadded<AtomicUsize>,
    aborted: AtomicBool,
    panic_payload: Mutex<Option<Box<dyn Any + Send + 'static>>>,
    f: &'a (dyn Fn(usize) + Sync),
}

impl LeafSubJob<'_> {
    #[inline]
    fn has_unclaimed(&self) -> bool {
        !self.aborted.load(Ordering::Acquire) && self.next.0.load(Ordering::Relaxed) < self.count
    }

    fn run_loop(&self) {
        loop {
            if self.aborted.load(Ordering::Acquire) {
                return;
            }
            let start = self.next.0.fetch_add(self.chunk, Ordering::Relaxed);
            if start >= self.count {
                return;
            }
            let end = start.saturating_add(self.chunk).min(self.count);
            for idx in start..end {
                if self.aborted.load(Ordering::Relaxed) {
                    return;
                }
                let res = catch_unwind(AssertUnwindSafe(|| {
                    (self.f)(idx);
                }));
                if let Err(payload) = res {
                    self.aborted.store(true, Ordering::Release);
                    let mut slot = self.panic_payload.lock().unwrap_or_else(|e| e.into_inner());
                    if slot.is_none() {
                        *slot = Some(payload);
                    }
                    return;
                }
            }
        }
    }
}

/// Lifetime-erased pointer to a stack-allocated `LeafSubJob`.
///
/// # Safety invariant
/// Dereferencing this pointer is valid ONLY while either:
/// - `slots_lock` is held and `slots[idx].open == true`, OR
/// - `slots[idx].active_helpers > 0` after the helper incremented `active_helpers` under
///   `slots_lock` while `slots[idx].open` was `true`.
/// The publishing worker's `SubSlotGuard::drop` sets `slots[idx].open = false` and blocks
/// on `slot_done_cvar` until `slots[idx].active_helpers == 0`, then clears `ptr = None`,
/// strictly before the stack-allocated `LeafSubJob` can be dropped.
#[derive(Clone, Copy)]
struct SubJobPtr(*const LeafSubJob<'static>);

// SAFETY: `LeafSubJob: Sync`, and dereferencing is strictly bounded by `SubSlotGuard`.
unsafe impl Send for SubJobPtr {}
unsafe impl Sync for SubJobPtr {}

struct SubSlot {
    ptr: Option<SubJobPtr>,
    open: bool,
    active_helpers: usize,
}

impl SubSlot {
    const fn empty() -> Self {
        Self {
            ptr: None,
            open: false,
            active_helpers: 0,
        }
    }
}

/// Shared coordination state embedded in `DagJob` for:
/// - Lock-free `has_idle_workers()` via `active_dag_workers`
/// - Dekker-ordered hybrid spin/yield/park (`sleeping_workers`, `park_lock`, `park_cvar`)
/// - Depth-1 nested `parallel_for_nested` sub-job slots (`open_subjobs`, `slots_lock`, `slot_done_cvar`)
///
/// Lock ordering invariant (strictly acyclic): `park_lock` -> `slots_lock`.
/// `park_lock` is NEVER acquired while holding `slots_lock`.
struct NestedHost {
    num_threads: usize,
    active_dag_workers: CachePadded<AtomicUsize>,
    done: AtomicBool,
    aborted: AtomicBool,

    sleeping_workers: AtomicUsize,
    park_lock: Mutex<()>,
    park_cvar: Condvar,

    open_subjobs: CachePadded<AtomicUsize>,
    slots_lock: Mutex<Vec<SubSlot>>,
    slot_done_cvar: Condvar,
}

struct SubSlotGuard<'a> {
    host: &'a NestedHost,
    slot_idx: usize,
    sub: &'a LeafSubJob<'a>,
}

impl Drop for SubSlotGuard<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.sub.aborted.store(true, Ordering::Release);
        }
        let mut slots = self
            .host
            .slots_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if slots[self.slot_idx].open {
            slots[self.slot_idx].open = false;
            self.host.open_subjobs.0.fetch_sub(1, Ordering::AcqRel);
        }
        while slots[self.slot_idx].active_helpers > 0 {
            slots = self
                .host
                .slot_done_cvar
                .wait(slots)
                .unwrap_or_else(|e| e.into_inner());
        }
        slots[self.slot_idx].ptr = None;
    }
}

struct HelperGuard<'a> {
    host: &'a NestedHost,
    slot_idx: usize,
}

impl Drop for HelperGuard<'_> {
    fn drop(&mut self) {
        let mut slots = self
            .host
            .slots_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        debug_assert!(slots[self.slot_idx].active_helpers > 0);
        slots[self.slot_idx].active_helpers -= 1;
        if slots[self.slot_idx].active_helpers == 0 && !slots[self.slot_idx].open {
            self.host.slot_done_cvar.notify_all();
        }
    }
}

struct BusyDagGuard<'a> {
    counter: &'a AtomicUsize,
    is_busy: bool,
}

impl<'a> BusyDagGuard<'a> {
    #[inline]
    fn new(counter: &'a AtomicUsize) -> Self {
        Self {
            counter,
            is_busy: false,
        }
    }

    #[inline]
    fn set_busy(&mut self) {
        if !self.is_busy {
            self.counter.fetch_add(1, Ordering::Relaxed);
            self.is_busy = true;
        }
    }

    #[inline]
    fn set_idle(&mut self) {
        if self.is_busy {
            self.counter.fetch_sub(1, Ordering::Relaxed);
            self.is_busy = false;
        }
    }
}

impl Drop for BusyDagGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.set_idle();
    }
}

impl NestedHost {
    fn new(num_threads: usize) -> Self {
        let mut slots = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            slots.push(SubSlot::empty());
        }
        Self {
            num_threads,
            active_dag_workers: CachePadded(AtomicUsize::new(0)),
            done: AtomicBool::new(false),
            aborted: AtomicBool::new(false),
            sleeping_workers: AtomicUsize::new(0),
            park_lock: Mutex::new(()),
            park_cvar: Condvar::new(),
            open_subjobs: CachePadded(AtomicUsize::new(0)),
            slots_lock: Mutex::new(slots),
            slot_done_cvar: Condvar::new(),
        }
    }

    #[inline]
    fn is_done_or_aborted(&self) -> bool {
        self.done.load(Ordering::Acquire) || self.aborted.load(Ordering::Acquire)
    }

    #[inline]
    fn has_idle_workers(&self) -> bool {
        self.active_dag_workers.0.load(Ordering::Relaxed) < self.num_threads
    }

    #[inline]
    fn has_open_subjobs(&self) -> bool {
        self.open_subjobs.0.load(Ordering::Acquire) > 0
    }

    #[inline]
    fn wake_one_if_sleeping(&self) {
        fence(Ordering::SeqCst);
        if self.sleeping_workers.load(Ordering::Relaxed) > 0 {
            let _g = self.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.park_cvar.notify_one();
        }
    }

    #[inline]
    fn wake_all_if_sleeping(&self) {
        fence(Ordering::SeqCst);
        if self.sleeping_workers.load(Ordering::Relaxed) > 0 {
            let _g = self.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.park_cvar.notify_all();
        }
    }

    #[inline]
    fn mark_done(&self) {
        self.done.store(true, Ordering::Release);
        self.wake_all_if_sleeping();
    }

    /// Returns true if any open leaf sub-job currently has unclaimed iterations.
    /// Safe to call while holding `park_lock` (respects `park_lock` -> `slots_lock` order).
    #[inline]
    fn has_claimable_subjob(&self) -> bool {
        if !self.has_open_subjobs() {
            return false;
        }
        let slots = self.slots_lock.lock().unwrap_or_else(|e| e.into_inner());
        for slot in slots.iter() {
            if slot.open
                && let Some(ptr) = slot.ptr
            {
                // SAFETY: `slots_lock` is held and `slot.open == true`, so `SubSlotGuard`
                // cannot complete until `slots_lock` is released.
                let sub_ref: &LeafSubJob<'static> = unsafe { &*ptr.0 };
                if sub_ref.has_unclaimed() {
                    return true;
                }
            }
        }
        false
    }

    /// Attempt to help execute one open depth-1 leaf sub-job. Returns `true` if this worker
    /// joined a sub-job and executed work (or attempted to claim tiles from it).
    fn try_help_subjob(&self, worker_id: usize) -> bool {
        if !self.has_open_subjobs() {
            return false;
        }

        let claimed = {
            let mut slots = self.slots_lock.lock().unwrap_or_else(|e| e.into_inner());
            let n = slots.len();
            let mut found = None;
            for offset in 0..n {
                let idx = (worker_id + offset) % n;
                if slots[idx].open
                    && let Some(ptr) = slots[idx].ptr
                {
                    // SAFETY: `slots_lock` is held and `slots[idx].open == true`.
                    let sub_ref: &LeafSubJob<'static> = unsafe { &*ptr.0 };
                    if sub_ref.has_unclaimed() {
                        slots[idx].active_helpers += 1;
                        found = Some((idx, ptr));
                        break;
                    }
                }
            }
            found
        };

        let Some((slot_idx, ptr)) = claimed else {
            return false;
        };

        // Guard ordering: `_in_nested` drops BEFORE `_helper_guard`, and `sub_ref` is never
        // accessed after `run_loop` returns.
        let _helper_guard = HelperGuard {
            host: self,
            slot_idx,
        };
        let _in_nested = InNestedSubjobGuard::enter();

        // SAFETY: `active_helpers` was incremented under `slots_lock` while `open == true`,
        // so `SubSlotGuard::drop` blocks until `_helper_guard` drops.
        let sub_ref: &LeafSubJob<'static> = unsafe { &*ptr.0 };
        sub_ref.run_loop();

        true
    }

    /// Publish and cooperatively execute a depth-1 leaf `parallel_for_nested` sub-job from
    /// inside an active `execute_dag` worker (`worker_id`).
    fn execute_nested_parallel_for(
        &self,
        worker_id: usize,
        count: usize,
        f: &(dyn Fn(usize) + Sync),
    ) {
        // Keep `chunk == 1` for intra-front tile/slab counts (< 2 * 16 * num_threads) so
        // uneven triangular Schur slabs stay load-balanced; chunk up for large fine-grained loops.
        let chunk = (count / (self.num_threads * 16)).clamp(1, 256);

        let sub = LeafSubJob {
            count,
            chunk,
            next: CachePadded(AtomicUsize::new(0)),
            aborted: AtomicBool::new(false),
            panic_payload: Mutex::new(None),
            f,
        };

        // If the outer DAG is already aborting, skip publishing to helpers (who are exiting)
        // and finish inline so the caller never observes partially initialized buffers.
        let published = if self.aborted.load(Ordering::Acquire) {
            false
        } else {
            // Erase only the lifetime parameter of `&LeafSubJob<'_>` to `'static`.
            // SAFETY: `SubSlotGuard::drop` closes the slot and waits for `active_helpers == 0`
            // strictly before `sub` is dropped.
            let sub_ptr: *const LeafSubJob<'static> = unsafe {
                std::mem::transmute::<*const LeafSubJob<'_>, *const LeafSubJob<'static>>(&sub)
            };

            {
                let mut slots = self.slots_lock.lock().unwrap_or_else(|e| e.into_inner());
                debug_assert!(
                    slots[worker_id].ptr.is_none()
                        && !slots[worker_id].open
                        && slots[worker_id].active_helpers == 0,
                    "depth-1 slot {worker_id} must be empty on entry"
                );
                slots[worker_id] = SubSlot {
                    ptr: Some(SubJobPtr(sub_ptr)),
                    open: true,
                    active_helpers: 0,
                };
                self.open_subjobs.0.fetch_add(1, Ordering::Release);
            }
            // Release `slots_lock` BEFORE waking sleeping workers (preserves lock order).
            self.wake_all_if_sleeping();
            true
        };

        {
            let _slot_guard = if published {
                Some(SubSlotGuard {
                    host: self,
                    slot_idx: worker_id,
                    sub: &sub,
                })
            } else {
                None
            };
            let _in_nested = InNestedSubjobGuard::enter();

            sub.run_loop();
        }
        // `_slot_guard` has dropped: all helpers have exited `sub.run_loop()`.

        if let Some(payload) = sub
            .panic_payload
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
        {
            resume_unwind(payload);
        }
    }
}

// ============================================================================
// Scoped Top-Level Job Dispatch Infrastructure (Zero-UB Lifetime Barrier)
// ============================================================================

/// Internal type-erased job interface executed concurrently by workers via shared `&self` only.
trait Job: Sync {
    fn run_worker(&self, worker_id: usize);
    fn cancel(&self);
}

/// Thin lifetime-erased dispatch descriptor stored on the caller's stack while a job is published.
///
/// # Safety invariant
/// Dereferencing `PoolInner::active_job` is valid ONLY after a worker atomically increments
/// `in_flight` in `PoolInner::job_state` while `PUBLISHED_BIT == 1`. The calling thread's
/// `PublishGuard::drop` clears `PUBLISHED_BIT` and waits until `in_flight == 0` (with
/// `Acquire`/`AcqRel` synchronization), strictly before the stack-allocated `ErasedJob` and
/// underlying `Job` can be dropped.
struct ErasedJob {
    run_fn: unsafe fn(*const (), usize),
    cancel_fn: unsafe fn(*const ()),
    data: *const (),
}

impl ErasedJob {
    #[inline]
    fn new<J: Job>(job: &J) -> Self {
        unsafe fn run_impl<J: Job>(data: *const (), worker_id: usize) {
            let j = unsafe { &*(data as *const J) };
            j.run_worker(worker_id);
        }
        unsafe fn cancel_impl<J: Job>(data: *const ()) {
            let j = unsafe { &*(data as *const J) };
            j.cancel();
        }
        Self {
            run_fn: run_impl::<J>,
            cancel_fn: cancel_impl::<J>,
            data: (job as *const J) as *const (),
        }
    }
}

struct PoolInner {
    /// Packed `[PUBLISHED_BIT | SHUTDOWN_BIT | gen (38b) | in_flight (24b)]`.
    job_state: CachePadded<AtomicU64>,
    /// Pointer to the caller's stack-allocated `ErasedJob` while `PUBLISHED_BIT == 1` or
    /// `in_flight > 0`.
    active_job: AtomicPtr<ErasedJob>,
    /// Maximum `worker_id` (`1..=bg_count`) permitted to join the currently published job.
    active_worker_limit: AtomicUsize,
    /// Monotonic generation counter updated exclusively under `DagThreadPool::exec_lock`.
    published_gen: AtomicU64,
    /// Lock-free hint indicating a top-level dispatch is currently active on this pool.
    top_level_busy: AtomicBool,

    /// Dekker-ordered parking state for idle background workers.
    parked_workers: CachePadded<AtomicUsize>,
    wake_lock: Mutex<()>,
    work_cvar: Condvar,

    /// Dekker-ordered completion wakeup state for the calling thread in `PublishGuard::drop`.
    caller_waiting: AtomicBool,
    done_lock: Mutex<()>,
    done_cvar: Condvar,
}

// SAFETY: `active_job` only points to a `Sync` `Job`'s `ErasedJob` while guarded by
// `job_state`'s `PUBLISHED_BIT` / `in_flight` protocol and `PublishGuard`.
unsafe impl Sync for PoolInner {}

struct TopLevelBusyGuard<'a> {
    flag: &'a AtomicBool,
}

impl<'a> TopLevelBusyGuard<'a> {
    #[inline]
    fn enter(flag: &'a AtomicBool) -> Self {
        flag.store(true, Ordering::Release);
        Self { flag }
    }
}

impl Drop for TopLevelBusyGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

/// RAII guard on each background worker that decrements `in_flight` in `job_state` and wakes
/// `done_cvar` only if the calling thread actually parked after clearing `PUBLISHED_BIT`.
struct InFlightGuard<'a> {
    inner: &'a PoolInner,
}

impl Drop for InFlightGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        let prev = self.inner.job_state.0.fetch_sub(1, Ordering::AcqRel);
        let prev_in_flight = prev & COUNT_MASK;
        debug_assert!(prev_in_flight >= 1);
        if prev_in_flight == 1 && (prev & PUBLISHED_BIT) == 0 {
            // Dekker fence matching `PublishGuard::drop`'s `caller_waiting` store + `SeqCst` fence.
            fence(Ordering::SeqCst);
            if self.inner.caller_waiting.load(Ordering::Relaxed) {
                let _g = self
                    .inner
                    .done_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                self.inner.done_cvar.notify_all();
            }
        }
    }
}

/// RAII guard on the calling thread ensuring `PUBLISHED_BIT` is cleared and ALL background
/// workers have completely exited `Job::run_worker` before the stack-allocated `ErasedJob`
/// and `Job` drop.
struct PublishGuard<'a, J: Job> {
    inner: &'a PoolInner,
    job: &'a J,
}

impl<J: Job> Drop for PublishGuard<'_, J> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.job.cancel();
        }

        // Clear `PUBLISHED_BIT` so no new worker can enter; Acquire synchronizes with workers
        // that already decremented `in_flight` to 0.
        let prev = self
            .inner
            .job_state
            .0
            .fetch_and(!PUBLISHED_BIT, Ordering::AcqRel);
        if (prev & COUNT_MASK) != 0 {
            let start = Instant::now();
            let mut iters = 0usize;
            let mut drained = false;
            while (self.inner.job_state.0.load(Ordering::Acquire) & COUNT_MASK) != 0 {
                std::hint::spin_loop();
                iters += 1;
                if iters >= SPIN_TIME_CHECK_STRIDE {
                    iters = 0;
                    if start.elapsed().as_nanos() >= CALLER_JOIN_SPIN_NS as u128 {
                        break;
                    }
                }
            }
            if (self.inner.job_state.0.load(Ordering::Acquire) & COUNT_MASK) == 0 {
                drained = true;
            }
            if !drained {
                for _ in 0..8 {
                    if (self.inner.job_state.0.load(Ordering::Acquire) & COUNT_MASK) == 0 {
                        drained = true;
                        break;
                    }
                    thread::yield_now();
                }
            }
            if !drained {
                let mut g = self
                    .inner
                    .done_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                self.inner.caller_waiting.store(true, Ordering::Relaxed);
                fence(Ordering::SeqCst);
                while (self.inner.job_state.0.load(Ordering::Acquire) & COUNT_MASK) != 0 {
                    g = self
                        .inner
                        .done_cvar
                        .wait(g)
                        .unwrap_or_else(|e| e.into_inner());
                }
                self.inner.caller_waiting.store(false, Ordering::Relaxed);
            }
        }

        self.inner
            .active_job
            .store(std::ptr::null_mut(), Ordering::Relaxed);
    }
}

// ============================================================================
// Weight Helpers & Inline Priority Queue
// ============================================================================

#[inline]
fn sanitize_weight(w: f64) -> f64 {
    if w.is_nan() {
        f64::NEG_INFINITY
    } else if w == 0.0 {
        0.0
    } else {
        w
    }
}

#[inline]
fn sanitize_nonneg(w: f64) -> f64 {
    if w.is_finite() && w > 0.0 { w } else { 0.0 }
}

/// Priority queue entry ordering ready DAG nodes by descending weight, breaking ties by
/// ascending node index (left-to-right postorder locality).
#[derive(Clone, Copy, Debug)]
struct WeightedNode {
    weight: f64,
    node: usize,
}

impl WeightedNode {
    #[inline]
    fn new(weight: f64, node: usize) -> Self {
        Self {
            weight: sanitize_weight(weight),
            node,
        }
    }
}

impl PartialEq for WeightedNode {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.weight.total_cmp(&other.weight) == CmpOrdering::Equal && self.node == other.node
    }
}

impl Eq for WeightedNode {}

impl PartialOrd for WeightedNode {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for WeightedNode {
    #[inline]
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.weight
            .total_cmp(&other.weight)
            .then_with(|| other.node.cmp(&self.node))
    }
}

// ============================================================================
// Ultra-Lean 2D Subtree Coarsening & Critical-Path Task Graph Builder (B13)
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum TaskKind {
    /// Single non-coarse node `u`.
    Single(u32),
    /// Contiguous DFS-postordered range `start..end` (valid bottom-up order).
    Range { start: u32, end: u32 },
    /// Multiple disjoint DFS-postordered ranges in `range_pool[pool_start..pool_end]`.
    RangeList { pool_start: u32, pool_end: u32 },
    /// Explicit bottom-up node sequence in `node_pool[pool_start..pool_end]`.
    NodeList { pool_start: u32, pool_end: u32 },
}

#[derive(Clone, Copy, Debug)]
struct TaskDesc {
    kind: TaskKind,
    parent_task: u32,
    weight: f64,
    own_work: f64,
}

struct TaskPlan {
    tasks: Vec<TaskDesc>,
    remaining_deps: Vec<AtomicU32>,
    initial_tasks: Vec<u32>,
    range_pool: Vec<(u32, u32)>,
    node_pool: Vec<u32>,
    root_tasks: usize,
    dfs_contiguous: bool,
}

/// Append all nodes of subtree `root` in bottom-up postorder to `out` (iterative, no recursion).
fn collect_subtree_postorder(
    root: usize,
    children_ptr: &[usize],
    children: &[usize],
    out: &mut Vec<u32>,
    stack: &mut Vec<(usize, bool)>,
) {
    stack.clear();
    stack.push((root, false));
    while let Some((u, expanded)) = stack.pop() {
        if expanded {
            out.push(u as u32);
        } else {
            stack.push((u, true));
            let ch = &children[children_ptr[u]..children_ptr[u + 1]];
            for &c in ch.iter().rev() {
                stack.push((c, false));
            }
        }
    }
}

fn build_task_plan(
    num_nodes: usize,
    parents: &[isize],
    children_ptr: &[usize],
    children: &[usize],
    weights: &[f64],
    num_threads: usize,
    cfg: DagScheduleConfig,
) -> TaskPlan {
    assert!(
        num_nodes < (COARSE_BIT as usize),
        "execute_dag: num_nodes ({num_nodes}) exceeds 2^31 - 1"
    );

    // 1. Single-pass validation + postorder check + DFS-contiguity + weight-regime detection.
    //    Supports three caller weight conventions seamlessly:
    //    (a) Bottom-up cumulative (`subtree_flops`: `weights[p] >= sum(weights[c])`)
    //    (b) Top-down cumulative (`cp_weight`: `weights[c] = front_flops[c] + weights[p]`)
    //    (c) Per-node own work (`front_flops`: neither cumulative regime)
    let mut meta = vec![1u32; num_nodes]; // lower 31 bits = sub_size (later overwritten by task_id for non-coarse)
    let mut is_postorder = true;
    let mut dfs_contiguous = true;
    let mut weights_all_valid = true;
    let mut weights_bottom_up = true;
    let mut weights_top_down = true;
    let mut top_down_strict = false;
    let mut total_work = 0.0f64;
    let mut non_root_work = 0.0f64;
    let mut total_root_nodes = 0usize;

    for u in 0..num_nodes {
        let p = parents[u];
        assert!(
            p < 0 || (p as usize) < num_nodes,
            "parent index {p} out of bounds for num_nodes {num_nodes}"
        );
        let start = children_ptr[u];
        let end = children_ptr[u + 1];
        assert!(
            start <= end,
            "children_ptr is not monotonic at node {u}: {start} > {end}"
        );
        if p >= 0 && (p as usize) <= u {
            is_postorder = false;
            dfs_contiguous = false;
            break;
        }
        let w_u = weights[u];
        if !w_u.is_finite() || w_u < 0.0 {
            weights_all_valid = false;
            weights_bottom_up = false;
            weights_top_down = false;
        }
        if weights_top_down && p >= 0 {
            let w_p = weights[p as usize];
            if !w_p.is_finite() || w_p < 0.0 || w_u + 1e-12 * w_p < w_p {
                weights_top_down = false;
            } else if w_u > w_p + 1e-12 * w_p {
                top_down_strict = true;
            }
        }
        if start == end {
            // Fast leaf path (~90%+ of nodes on boyd1 / c-64 / c-71).
            if p < 0 {
                total_work += sanitize_nonneg(w_u);
                total_root_nodes += 1;
            }
            continue;
        }
        let ch = &children[start..end];
        let mut cursor = u;
        let mut child_sum = 0.0f64;
        let mut sz = 1u32;
        for &c in ch.iter().rev() {
            assert!(
                c < num_nodes,
                "child index {c} out of bounds for num_nodes {num_nodes}"
            );
            if c >= u || c + 1 != cursor {
                dfs_contiguous = false;
            }
            let c_sz = meta[c];
            cursor = cursor.saturating_sub(c_sz as usize);
            sz += c_sz;
            if weights_bottom_up {
                child_sum += weights[c];
            }
        }
        meta[u] = sz;
        if weights_bottom_up && w_u + 1e-12 * child_sum < child_sum {
            weights_bottom_up = false;
        }
        if p < 0 {
            total_work += sanitize_nonneg(w_u);
            non_root_work += child_sum;
            total_root_nodes += sz as usize;
        }
    }

    // Fallback arrays populated ONLY if `!is_postorder` or `!weights_bottom_up`.
    let mut topo_owned: Vec<usize> = Vec::new();
    let mut sub_work_owned: Vec<f64> = Vec::new();

    if is_postorder {
        assert_eq!(
            total_root_nodes, num_nodes,
            "execute_dag: visited {total_root_nodes} of {num_nodes} nodes (possible cycle or inconsistent children_ptr)"
        );
        if !weights_bottom_up {
            sub_work_owned.resize(num_nodes, 0.0);
            total_work = 0.0;
            non_root_work = 0.0;
            let is_top_down = weights_all_valid && weights_top_down && top_down_strict;
            for u in 0..num_nodes {
                let p = parents[u];
                let ch = &children[children_ptr[u]..children_ptr[u + 1]];
                let mut child_sum = 0.0f64;
                for &c in ch {
                    child_sum += sub_work_owned[c];
                }
                let sw = if is_top_down {
                    let own_u = if p < 0 {
                        weights[u]
                    } else {
                        (weights[u] - weights[p as usize]).max(0.0)
                    };
                    own_u + child_sum
                } else {
                    let w_u = sanitize_nonneg(weights[u]);
                    if w_u >= child_sum {
                        w_u
                    } else {
                        w_u + child_sum
                    }
                };
                sub_work_owned[u] = sw;
                if p < 0 {
                    total_work += sw;
                    non_root_work += child_sum;
                }
            }
        }
    } else {
        // Validate remaining bounds after early break, then run Kahn's algorithm.
        weights_all_valid = true;
        weights_top_down = true;
        top_down_strict = false;
        for u in 0..num_nodes {
            let p = parents[u];
            assert!(
                p < 0 || (p as usize) < num_nodes,
                "parent index {p} out of bounds for num_nodes {num_nodes}"
            );
            assert!(
                children_ptr[u] <= children_ptr[u + 1],
                "children_ptr is not monotonic at node {u}"
            );
            let w_u = weights[u];
            if !w_u.is_finite() || w_u < 0.0 {
                weights_all_valid = false;
                weights_top_down = false;
            }
            if weights_top_down && p >= 0 {
                let w_p = weights[p as usize];
                if !w_p.is_finite() || w_p < 0.0 || w_u + 1e-12 * w_p < w_p {
                    weights_top_down = false;
                } else if w_u > w_p + 1e-12 * w_p {
                    top_down_strict = true;
                }
            }
        }
        let mut rem = vec![0usize; num_nodes];
        topo_owned.reserve(num_nodes);
        for u in 0..num_nodes {
            let deg = children_ptr[u + 1] - children_ptr[u];
            rem[u] = deg;
            if deg == 0 {
                topo_owned.push(u);
            }
        }
        assert!(
            !topo_owned.is_empty(),
            "execute_dag: no leaf nodes found in graph of {num_nodes} nodes (possible cycle)"
        );
        let mut head = 0usize;
        while head < topo_owned.len() {
            let u = topo_owned[head];
            head += 1;
            let p = parents[u];
            if p >= 0 {
                let p_idx = p as usize;
                assert!(
                    rem[p_idx] > 0,
                    "remaining children underflow at node {p_idx}"
                );
                rem[p_idx] -= 1;
                if rem[p_idx] == 0 {
                    topo_owned.push(p_idx);
                }
            }
        }
        assert_eq!(
            topo_owned.len(),
            num_nodes,
            "execute_dag: visited {} of {num_nodes} nodes (possible cycle or inconsistent children_ptr)",
            topo_owned.len()
        );
        sub_work_owned.resize(num_nodes, 0.0);
        total_work = 0.0;
        non_root_work = 0.0;
        let is_top_down = weights_all_valid && weights_top_down && top_down_strict;
        for &u in &topo_owned {
            let p = parents[u];
            let ch = &children[children_ptr[u]..children_ptr[u + 1]];
            let mut child_sum = 0.0f64;
            let mut sz = 1u32;
            for &c in ch {
                assert!(c < num_nodes, "child index {c} out of bounds");
                sz += meta[c];
                child_sum += sub_work_owned[c];
            }
            meta[u] = sz;
            let sw = if is_top_down {
                let own_u = if p < 0 {
                    weights[u]
                } else {
                    (weights[u] - weights[p as usize]).max(0.0)
                };
                own_u + child_sum
            } else {
                let w_u = sanitize_nonneg(weights[u]);
                if w_u >= child_sum {
                    w_u
                } else {
                    w_u + child_sum
                }
            };
            sub_work_owned[u] = sw;
            if p < 0 {
                total_work += sw;
                non_root_work += child_sum;
            }
        }
    }

    let sw_slice: &[f64] = if sub_work_owned.is_empty() {
        weights
    } else {
        &sub_work_owned
    };

    // 2. Uncoarsened fast path when coarsening is disabled, graph is small, or total_work == 0.
    let use_coarsening = cfg.coarsen_threshold > 0.0
        && num_nodes > num_threads * 4
        && total_work > 0.0
        && total_work.is_finite();

    if !use_coarsening {
        let mut tasks = Vec::with_capacity(num_nodes);
        let mut remaining_deps = Vec::with_capacity(num_nodes);
        let mut initial_tasks = Vec::new();
        let mut root_tasks = 0usize;
        for u in 0..num_nodes {
            let p = parents[u];
            let parent_task = if p < 0 {
                root_tasks += 1;
                NO_PARENT
            } else {
                p as u32
            };
            let start = children_ptr[u];
            let end = children_ptr[u + 1];
            let deg = (end - start) as u32;
            let mut child_sum = 0.0f64;
            for &c in &children[start..end] {
                child_sum += sw_slice[c];
            }
            let own_w = (sw_slice[u] - child_sum).max(0.0);
            tasks.push(TaskDesc {
                kind: TaskKind::Single(u as u32),
                parent_task,
                weight: sanitize_weight(weights[u]),
                own_work: own_w,
            });
            remaining_deps.push(AtomicU32::new(deg));
            if deg == 0 {
                initial_tasks.push(u as u32);
            }
        }
        assert!(
            !initial_tasks.is_empty(),
            "execute_dag: no leaf nodes found in graph of {num_nodes} nodes (possible cycle)"
        );
        if cfg.critical_path_priority && total_work > 0.0 && total_work.is_finite() {
            if is_postorder {
                for u in (0..num_nodes).rev() {
                    let pt = tasks[u].parent_task;
                    let p_cp = if pt != NO_PARENT {
                        tasks[pt as usize].weight
                    } else {
                        0.0
                    };
                    tasks[u].weight = tasks[u].own_work + p_cp;
                }
            } else {
                for &u in topo_owned.iter().rev() {
                    let pt = tasks[u].parent_task;
                    let p_cp = if pt != NO_PARENT {
                        tasks[pt as usize].weight
                    } else {
                        0.0
                    };
                    tasks[u].weight = tasks[u].own_work + p_cp;
                }
            }
        }
        initial_tasks.sort_unstable_by(|&a, &b| {
            tasks[b as usize]
                .weight
                .total_cmp(&tasks[a as usize].weight)
                .then_with(|| a.cmp(&b))
        });
        return TaskPlan {
            tasks,
            remaining_deps,
            initial_tasks,
            range_pool: Vec::new(),
            node_pool: Vec::new(),
            root_tasks,
            dfs_contiguous,
        };
    }

    // 3. Mark coarse subtrees in-place via `COARSE_BIT` (bit 31 of `meta[u]`).
    //    Size leaf-subtree coarsening against `non_root_work` when present so a giant
    //    (or deferred) root front never over-coarsens the parallel subtrees beneath it.
    let parallel_work = if non_root_work > 0.0 {
        non_root_work
    } else {
        total_work
    };
    let target_tasks = (num_threads * 25).max(32) as f64; // <= 0.5% of parallel work at 8T
    let eff_threshold = (parallel_work / target_tasks).min(cfg.coarsen_threshold);
    let max_coarse_nodes = (num_nodes / (num_threads * 4)).clamp(64, 512) as u32;

    if is_postorder {
        for u in 0..num_nodes {
            let sz = meta[u];
            if sz <= max_coarse_nodes && sw_slice[u] <= eff_threshold {
                let start = children_ptr[u];
                let end = children_ptr[u + 1];
                if start == end
                    || children[start..end]
                        .iter()
                        .all(|&c| (meta[c] & COARSE_BIT) != 0)
                {
                    meta[u] = sz | COARSE_BIT;
                }
            }
        }
    } else {
        for &u in &topo_owned {
            let sz = meta[u];
            if sz <= max_coarse_nodes && sw_slice[u] <= eff_threshold {
                let start = children_ptr[u];
                let end = children_ptr[u + 1];
                if start == end
                    || children[start..end]
                        .iter()
                        .all(|&c| (meta[c] & COARSE_BIT) != 0)
                {
                    meta[u] = sz | COARSE_BIT;
                }
            }
        }
    }

    // 4. Emit coarsened task graph via zero-copy streaming sibling batching.
    let mut tasks: Vec<TaskDesc> = Vec::with_capacity((num_nodes / 8).clamp(64, 4096));
    let mut remaining_deps: Vec<AtomicU32> = Vec::with_capacity(tasks.capacity());
    let mut initial_tasks: Vec<u32> = Vec::new();
    let mut range_pool: Vec<(u32, u32)> = Vec::new();
    let mut node_pool: Vec<u32> = Vec::new();
    let mut coarse_roots: Vec<usize> = Vec::new();
    let mut root_tasks = 0usize;

    let mut tmp_ranges: Vec<(u32, u32)> = Vec::new();
    let mut tmp_nodes: Vec<u32> = Vec::new();
    let mut dfs_stack: Vec<(usize, bool)> = Vec::new();

    let flush_batch = |batch_weight: f64,
                       parent_task: u32,
                       tasks: &mut Vec<TaskDesc>,
                       remaining_deps: &mut Vec<AtomicU32>,
                       initial_tasks: &mut Vec<u32>,
                       range_pool: &mut Vec<(u32, u32)>,
                       node_pool: &mut Vec<u32>,
                       tmp_ranges: &mut Vec<(u32, u32)>,
                       tmp_nodes: &mut Vec<u32>| {
        let kind = if dfs_contiguous {
            if tmp_ranges.len() == 1 {
                let (s, e) = tmp_ranges[0];
                tmp_ranges.clear();
                TaskKind::Range { start: s, end: e }
            } else {
                let ps = range_pool.len() as u32;
                range_pool.extend_from_slice(tmp_ranges);
                let pe = range_pool.len() as u32;
                tmp_ranges.clear();
                TaskKind::RangeList {
                    pool_start: ps,
                    pool_end: pe,
                }
            }
        } else {
            let ps = node_pool.len() as u32;
            node_pool.extend_from_slice(tmp_nodes);
            let pe = node_pool.len() as u32;
            tmp_nodes.clear();
            TaskKind::NodeList {
                pool_start: ps,
                pool_end: pe,
            }
        };
        let tid = tasks.len() as u32;
        let w = sanitize_weight(batch_weight);
        tasks.push(TaskDesc {
            kind,
            parent_task,
            weight: w,
            own_work: sanitize_nonneg(batch_weight),
        });
        remaining_deps.push(AtomicU32::new(0));
        initial_tasks.push(tid);
    };

    let append_coarse_root = |c: usize,
                              c_sz: u32,
                              tmp_ranges: &mut Vec<(u32, u32)>,
                              tmp_nodes: &mut Vec<u32>,
                              dfs_stack: &mut Vec<(usize, bool)>| {
        if dfs_contiguous {
            let end = (c + 1) as u32;
            let start = end - c_sz;
            if let Some(last) = tmp_ranges.last_mut()
                && last.1 == start
            {
                last.1 = end;
            } else {
                tmp_ranges.push((start, end));
            }
        } else {
            collect_subtree_postorder(c, children_ptr, children, tmp_nodes, dfs_stack);
        }
    };

    let stream_coarse_siblings = |ch: &[usize],
                                  coarse_cnt: usize,
                                  total_w: f64,
                                  total_n: u32,
                                  parent_task: u32,
                                  meta: &[u32],
                                  tasks: &mut Vec<TaskDesc>,
                                  remaining_deps: &mut Vec<AtomicU32>,
                                  initial_tasks: &mut Vec<u32>,
                                  range_pool: &mut Vec<(u32, u32)>,
                                  node_pool: &mut Vec<u32>,
                                  tmp_ranges: &mut Vec<(u32, u32)>,
                                  tmp_nodes: &mut Vec<u32>,
                                  dfs_stack: &mut Vec<(usize, bool)>|
     -> u32 {
        if coarse_cnt == 0 {
            return 0;
        }
        if !cfg.sibling_batching {
            let mut emitted = 0u32;
            for &c in ch {
                let m = meta[c];
                if (m & COARSE_BIT) != 0 {
                    append_coarse_root(c, m & SIZE_MASK, tmp_ranges, tmp_nodes, dfs_stack);
                    flush_batch(
                        sw_slice[c],
                        parent_task,
                        tasks,
                        remaining_deps,
                        initial_tasks,
                        range_pool,
                        node_pool,
                        tmp_ranges,
                        tmp_nodes,
                    );
                    emitted += 1;
                }
            }
            return emitted;
        }

        if total_w <= eff_threshold && total_n <= max_coarse_nodes {
            for &c in ch {
                let m = meta[c];
                if (m & COARSE_BIT) != 0 {
                    append_coarse_root(c, m & SIZE_MASK, tmp_ranges, tmp_nodes, dfs_stack);
                }
            }
            flush_batch(
                total_w,
                parent_task,
                tasks,
                remaining_deps,
                initial_tasks,
                range_pool,
                node_pool,
                tmp_ranges,
                tmp_nodes,
            );
            return 1;
        }

        let batch_w_limit =
            eff_threshold.min((total_w / (num_threads * 8) as f64).max(eff_threshold * 0.25));
        let batch_n_limit = ((total_n as usize) / (num_threads * 4)).max(64) as u32;

        let mut emitted = 0u32;
        let mut cur_w = 0.0f64;
        let mut cur_n = 0u32;
        let mut has_any = false;
        for &c in ch {
            let m = meta[c];
            if (m & COARSE_BIT) == 0 {
                continue;
            }
            let cw = sw_slice[c];
            let cn = m & SIZE_MASK;
            if has_any && (cur_w + cw > batch_w_limit || cur_n.saturating_add(cn) > batch_n_limit) {
                flush_batch(
                    cur_w,
                    parent_task,
                    tasks,
                    remaining_deps,
                    initial_tasks,
                    range_pool,
                    node_pool,
                    tmp_ranges,
                    tmp_nodes,
                );
                emitted += 1;
                cur_w = 0.0;
                cur_n = 0;
            }
            append_coarse_root(c, cn, tmp_ranges, tmp_nodes, dfs_stack);
            cur_w += cw;
            cur_n = cur_n.saturating_add(cn);
            has_any = true;
        }
        if has_any {
            flush_batch(
                cur_w,
                parent_task,
                tasks,
                remaining_deps,
                initial_tasks,
                range_pool,
                node_pool,
                tmp_ranges,
                tmp_nodes,
            );
            emitted += 1;
        }
        emitted
    };

    let process_node = |u: usize,
                        meta: &mut [u32],
                        tasks: &mut Vec<TaskDesc>,
                        remaining_deps: &mut Vec<AtomicU32>,
                        initial_tasks: &mut Vec<u32>,
                        range_pool: &mut Vec<(u32, u32)>,
                        node_pool: &mut Vec<u32>,
                        coarse_roots: &mut Vec<usize>,
                        root_tasks: &mut usize,
                        tmp_ranges: &mut Vec<(u32, u32)>,
                        tmp_nodes: &mut Vec<u32>,
                        dfs_stack: &mut Vec<(usize, bool)>| {
        if (meta[u] & COARSE_BIT) != 0 {
            if parents[u] < 0 {
                coarse_roots.push(u);
            }
            return;
        }

        let u_tid = tasks.len() as u32;
        // Overwrite `meta[u]` (non-coarse, bit 31 == 0) with `u_tid` (zero extra `node_to_task` Vec).
        meta[u] = u_tid;
        if parents[u] < 0 {
            *root_tasks += 1;
        }

        let ch = &children[children_ptr[u]..children_ptr[u + 1]];
        let mut dep_count = 0u32;
        let mut coarse_cnt = 0usize;
        let mut coarse_w = 0.0f64;
        let mut coarse_n = 0u32;
        let mut all_child_w = 0.0f64;

        for &c in ch {
            let m = meta[c];
            all_child_w += sw_slice[c];
            if (m & COARSE_BIT) != 0 {
                coarse_cnt += 1;
                coarse_w += sw_slice[c];
                coarse_n = coarse_n.saturating_add(m & SIZE_MASK);
            } else {
                // `c` is non-coarse and already processed, so `m` IS `c_tid`.
                tasks[m as usize].parent_task = u_tid;
                dep_count += 1;
            }
        }

        let own_w = (sw_slice[u] - all_child_w).max(0.0);
        tasks.push(TaskDesc {
            kind: TaskKind::Single(u as u32),
            parent_task: NO_PARENT,
            weight: sanitize_weight(weights[u]),
            own_work: own_w,
        });
        remaining_deps.push(AtomicU32::new(0));

        if coarse_cnt > 0 {
            dep_count += stream_coarse_siblings(
                ch,
                coarse_cnt,
                coarse_w,
                coarse_n,
                u_tid,
                meta,
                tasks,
                remaining_deps,
                initial_tasks,
                range_pool,
                node_pool,
                tmp_ranges,
                tmp_nodes,
                dfs_stack,
            );
        }

        *remaining_deps[u_tid as usize].get_mut() = dep_count;
        if dep_count == 0 {
            initial_tasks.push(u_tid);
        }
    };

    if is_postorder {
        for u in 0..num_nodes {
            process_node(
                u,
                &mut meta,
                &mut tasks,
                &mut remaining_deps,
                &mut initial_tasks,
                &mut range_pool,
                &mut node_pool,
                &mut coarse_roots,
                &mut root_tasks,
                &mut tmp_ranges,
                &mut tmp_nodes,
                &mut dfs_stack,
            );
        }
    } else {
        for &u in &topo_owned {
            process_node(
                u,
                &mut meta,
                &mut tasks,
                &mut remaining_deps,
                &mut initial_tasks,
                &mut range_pool,
                &mut node_pool,
                &mut coarse_roots,
                &mut root_tasks,
                &mut tmp_ranges,
                &mut tmp_nodes,
                &mut dfs_stack,
            );
        }
    }

    if !coarse_roots.is_empty() {
        let mut cr_w = 0.0f64;
        let mut cr_n = 0u32;
        for &r in &coarse_roots {
            cr_w += sw_slice[r];
            cr_n = cr_n.saturating_add(meta[r] & SIZE_MASK);
        }
        let emitted = stream_coarse_siblings(
            &coarse_roots,
            coarse_roots.len(),
            cr_w,
            cr_n,
            NO_PARENT,
            &meta,
            &mut tasks,
            &mut remaining_deps,
            &mut initial_tasks,
            &mut range_pool,
            &mut node_pool,
            &mut tmp_ranges,
            &mut tmp_nodes,
            &mut dfs_stack,
        );
        root_tasks += emitted as usize;
    }

    assert!(root_tasks > 0, "execute_dag: no root tasks constructed");
    assert!(
        !initial_tasks.is_empty(),
        "execute_dag: no initial ready tasks constructed"
    );

    // 5. O(num_tasks) Top-Down Critical-Path Priority (`cp_to_root`):
    //    Single tasks were emitted in topological order (`child_tid < parent_tid`), so a reverse
    //    pass computes exact `cp_to_root` for every `Single` task, then one pass over
    //    `initial_tasks` assigns `cp_to_root` to every coarse batch.
    if cfg.critical_path_priority {
        for tid in (0..tasks.len()).rev() {
            if matches!(tasks[tid].kind, TaskKind::Single(_)) {
                let pt = tasks[tid].parent_task;
                let p_cp = if pt != NO_PARENT {
                    tasks[pt as usize].weight
                } else {
                    0.0
                };
                tasks[tid].weight = tasks[tid].own_work + p_cp;
            }
        }
        for &tid in &initial_tasks {
            let t = tasks[tid as usize];
            if !matches!(t.kind, TaskKind::Single(_)) {
                let p_cp = if t.parent_task != NO_PARENT {
                    tasks[t.parent_task as usize].weight
                } else {
                    0.0
                };
                tasks[tid as usize].weight = t.own_work + p_cp;
            }
        }
    }

    // Sort initial tasks by descending priority weight (heaviest critical-path work first).
    initial_tasks.sort_unstable_by(|&a, &b| {
        tasks[b as usize]
            .weight
            .total_cmp(&tasks[a as usize].weight)
            .then_with(|| a.cmp(&b))
    });

    TaskPlan {
        tasks,
        remaining_deps,
        initial_tasks,
        range_pool,
        node_pool,
        root_tasks,
        dfs_contiguous,
    }
}

// ============================================================================
// Lock-Free Work-Stealing + Nested-Parallel DAG Job
// ============================================================================

#[repr(align(64))]
struct WorkerCounters {
    inline_continuations: AtomicUsize,
    deque_pushes: AtomicUsize,
    deque_pops: AtomicUsize,
    steals: AtomicUsize,
    init_claims: AtomicUsize,
    parks: AtomicUsize,
}

impl WorkerCounters {
    fn new() -> Self {
        Self {
            inline_continuations: AtomicUsize::new(0),
            deque_pushes: AtomicUsize::new(0),
            deque_pops: AtomicUsize::new(0),
            steals: AtomicUsize::new(0),
            init_claims: AtomicUsize::new(0),
            parks: AtomicUsize::new(0),
        }
    }
}

struct DagJob<'a, F: Fn(usize) + Sync> {
    pool_id: usize,
    num_nodes: usize,
    num_threads: usize,
    cfg: DagScheduleConfig,
    tasks: Vec<TaskDesc>,
    remaining_deps: Vec<AtomicU32>,
    initial_tasks: Vec<u32>,
    range_pool: Vec<(u32, u32)>,
    node_pool: Vec<u32>,
    dfs_contiguous: bool,

    next_init: CachePadded<AtomicUsize>,
    push_epoch: CachePadded<AtomicU64>,
    deques: Vec<WorkStealingDeque>,
    overflow: Mutex<Vec<u32>>,
    overflow_len: AtomicUsize,

    remaining_roots: CachePadded<AtomicUsize>,
    host: NestedHost,

    panic_payload: Mutex<Option<Box<dyn Any + Send + 'static>>>,
    collect_stats: bool,
    counters: Vec<WorkerCounters>,
    f: &'a F,
}

impl<'a, F: Fn(usize) + Sync> DagJob<'a, F> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        pool_id: usize,
        num_nodes: usize,
        parents: &[isize],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        num_threads: usize,
        cfg: DagScheduleConfig,
        collect_stats: bool,
        f: &'a F,
    ) -> Self {
        let plan = build_task_plan(
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            num_threads,
            cfg,
        );

        let deque_cap = (plan.tasks.len() / num_threads.max(1))
            .clamp(64, 4096)
            .next_power_of_two();
        let deques: Vec<WorkStealingDeque> = (0..num_threads)
            .map(|_| WorkStealingDeque::new(deque_cap))
            .collect();
        let counters: Vec<WorkerCounters> = if collect_stats {
            (0..num_threads).map(|_| WorkerCounters::new()).collect()
        } else {
            Vec::new()
        };

        Self {
            pool_id,
            num_nodes,
            num_threads,
            cfg,
            tasks: plan.tasks,
            remaining_deps: plan.remaining_deps,
            initial_tasks: plan.initial_tasks,
            range_pool: plan.range_pool,
            node_pool: plan.node_pool,
            dfs_contiguous: plan.dfs_contiguous,
            next_init: CachePadded(AtomicUsize::new(0)),
            push_epoch: CachePadded(AtomicU64::new(0)),
            deques,
            overflow: Mutex::new(Vec::new()),
            overflow_len: AtomicUsize::new(0),
            remaining_roots: CachePadded(AtomicUsize::new(plan.root_tasks)),
            host: NestedHost::new(num_threads),
            panic_payload: Mutex::new(None),
            collect_stats,
            counters,
            f,
        }
    }

    fn record_panic(&self, payload: Box<dyn Any + Send + 'static>) {
        self.host.aborted.store(true, Ordering::Release);
        {
            let mut slot = self.panic_payload.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(payload);
            }
        }
        self.host.wake_all_if_sleeping();
    }

    #[inline]
    fn push_local(&self, worker_id: usize, task_id: u32) {
        if !self.deques[worker_id].push(task_id) {
            let mut ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
            ov.push(task_id);
            self.overflow_len.store(ov.len(), Ordering::Release);
        }
        self.push_epoch.0.fetch_add(1, Ordering::Release);
        if self.collect_stats {
            self.counters[worker_id]
                .deque_pushes
                .fetch_add(1, Ordering::Relaxed);
        }
        self.host.wake_one_if_sleeping();
    }

    #[inline]
    fn try_claim_initial(&self, worker_id: usize) -> Option<u32> {
        let idx = self.next_init.0.load(Ordering::Relaxed);
        if idx >= self.initial_tasks.len() {
            return None;
        }
        let claimed = self.next_init.0.fetch_add(1, Ordering::Relaxed);
        if claimed < self.initial_tasks.len() {
            if self.collect_stats {
                self.counters[worker_id]
                    .init_claims
                    .fetch_add(1, Ordering::Relaxed);
            }
            Some(self.initial_tasks[claimed])
        } else {
            None
        }
    }

    #[inline]
    fn try_pop_overflow(&self) -> Option<u32> {
        if self.overflow_len.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
        let item = ov.pop();
        self.overflow_len.store(ov.len(), Ordering::Release);
        item
    }

    #[inline]
    fn try_steal(&self, worker_id: usize, rng_state: &mut u64) -> Option<u32> {
        let n = self.num_threads;
        if n <= 1 {
            return None;
        }
        let mut x = *rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *rng_state = x;
        let start = (x as usize) % n;

        for offset in 0..n {
            let victim = (start + offset) % n;
            if victim == worker_id {
                continue;
            }
            loop {
                match self.deques[victim].steal() {
                    Steal::Success(tid) => {
                        if self.collect_stats {
                            self.counters[worker_id]
                                .steals
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        return Some(tid);
                    }
                    Steal::Empty => break,
                    Steal::Retry => {
                        if self.host.is_done_or_aborted() {
                            return None;
                        }
                        std::hint::spin_loop();
                    }
                }
            }
        }
        None
    }

    #[inline]
    fn try_get_work(&self, worker_id: usize, rng_state: &mut u64) -> Option<u32> {
        // 1. Prefer high-priority unclaimed initial critical-path tasks.
        if let Some(tid) = self.try_claim_initial(worker_id) {
            return Some(tid);
        }
        // 2. Own Chase-Lev deque (hot local LIFO).
        if let Some(tid) = self.deques[worker_id].pop() {
            if self.collect_stats {
                self.counters[worker_id]
                    .deque_pops
                    .fetch_add(1, Ordering::Relaxed);
            }
            return Some(tid);
        }
        // 3. Cold overflow fallback.
        if let Some(tid) = self.try_pop_overflow() {
            return Some(tid);
        }
        // 4. Lock-free work-stealing from another worker's Chase-Lev deque.
        self.try_steal(worker_id, rng_state)
    }

    #[inline]
    fn has_any_work_hint(&self) -> bool {
        if self.host.has_claimable_subjob() {
            return true;
        }
        if self.next_init.0.load(Ordering::Acquire) < self.initial_tasks.len() {
            return true;
        }
        if self.overflow_len.load(Ordering::Acquire) > 0 {
            return true;
        }
        self.deques.iter().any(|d| !d.is_empty())
    }

    fn acquire_next_task(
        &self,
        worker_id: usize,
        rng_state: &mut u64,
        busy: &mut BusyDagGuard<'_>,
    ) -> Option<u32> {
        'outer: loop {
            if self.host.is_done_or_aborted() {
                busy.set_idle();
                return None;
            }
            // Priority 1: help an open nested leaf sub-job if one has unclaimed tiles.
            if self.host.has_open_subjobs() {
                busy.set_idle();
                if self.host.try_help_subjob(worker_id) {
                    continue 'outer;
                }
            }
            // Priority 2: immediate DAG task.
            if let Some(tid) = self.try_get_work(worker_id, rng_state) {
                busy.set_busy();
                return Some(tid);
            }

            // No immediate DAG task: mark this worker idle so `has_idle_workers()` sees it.
            busy.set_idle();

            // Adaptive short hybrid spin-wait (~80 us) using `push_epoch` to avoid
            // hammering active workers' deques while reacting in <100 ns to new work
            // or `parallel_for_nested` sub-jobs.
            let mut last_epoch = self.push_epoch.0.load(Ordering::Acquire);
            let spin_start = Instant::now();
            let mut iters = 0usize;
            loop {
                std::hint::spin_loop();
                if self.host.is_done_or_aborted() {
                    return None;
                }
                if self.host.try_help_subjob(worker_id) {
                    continue 'outer;
                }
                if self.next_init.0.load(Ordering::Relaxed) < self.initial_tasks.len()
                    && let Some(tid) = self.try_claim_initial(worker_id)
                {
                    busy.set_busy();
                    return Some(tid);
                }
                let cur_epoch = self.push_epoch.0.load(Ordering::Acquire);
                if cur_epoch != last_epoch {
                    last_epoch = cur_epoch;
                    if let Some(tid) = self.try_get_work(worker_id, rng_state) {
                        busy.set_busy();
                        return Some(tid);
                    }
                }
                iters += 1;
                if iters >= SPIN_TIME_CHECK_STRIDE {
                    iters = 0;
                    if spin_start.elapsed().as_nanos() >= DAG_IDLE_SPIN_NS as u128 {
                        break;
                    }
                }
            }

            for _ in 0..DAG_IDLE_YIELD_ITERS {
                thread::yield_now();
                if self.host.is_done_or_aborted() {
                    return None;
                }
                if self.host.try_help_subjob(worker_id) {
                    continue 'outer;
                }
                if let Some(tid) = self.try_get_work(worker_id, rng_state) {
                    busy.set_busy();
                    return Some(tid);
                }
            }

            {
                let mut guard = self
                    .host
                    .park_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                self.host.sleeping_workers.fetch_add(1, Ordering::SeqCst);
                fence(Ordering::SeqCst);
                if !self.host.is_done_or_aborted() && !self.has_any_work_hint() {
                    if self.collect_stats {
                        self.counters[worker_id]
                            .parks
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    guard = self
                        .host
                        .park_cvar
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
                self.host.sleeping_workers.fetch_sub(1, Ordering::Relaxed);
                drop(guard);
            }
        }
    }

    #[inline]
    fn execute_task(&self, task_id: u32) -> Result<(), ()> {
        if self.host.aborted.load(Ordering::Acquire) {
            return Err(());
        }
        let kind = self.tasks[task_id as usize].kind;
        let res = catch_unwind(AssertUnwindSafe(|| match kind {
            TaskKind::Single(u) => {
                (self.f)(u as usize);
            }
            TaskKind::Range { start, end } => {
                for u in start..end {
                    if self.host.aborted.load(Ordering::Relaxed) {
                        return;
                    }
                    (self.f)(u as usize);
                }
            }
            TaskKind::RangeList {
                pool_start,
                pool_end,
            } => {
                for &(start, end) in &self.range_pool[pool_start as usize..pool_end as usize] {
                    for u in start..end {
                        if self.host.aborted.load(Ordering::Relaxed) {
                            return;
                        }
                        (self.f)(u as usize);
                    }
                }
            }
            TaskKind::NodeList {
                pool_start,
                pool_end,
            } => {
                for &u in &self.node_pool[pool_start as usize..pool_end as usize] {
                    if self.host.aborted.load(Ordering::Relaxed) {
                        return;
                    }
                    (self.f)(u as usize);
                }
            }
        }));

        match res {
            Ok(()) => {
                if self.host.aborted.load(Ordering::Acquire) {
                    Err(())
                } else {
                    Ok(())
                }
            }
            Err(payload) => {
                self.record_panic(payload);
                Err(())
            }
        }
    }

    #[inline]
    fn should_continue_inline(&self, parent_tid: u32) -> bool {
        if !self.cfg.inline_continuation {
            return false;
        }
        // If a nested intra-front sub-job is open, defer `parent_tid` to the local deque
        // so this worker can immediately help finish the critical-path front.
        if self.host.open_subjobs.0.load(Ordering::Relaxed) > 0 {
            return false;
        }
        if self.cfg.inline_preempt_ratio.is_infinite() {
            return true;
        }
        let ni = self.next_init.0.load(Ordering::Relaxed);
        if ni >= self.initial_tasks.len() {
            return true;
        }
        let next_w = self.tasks[self.initial_tasks[ni] as usize].weight;
        let parent_w = self.tasks[parent_tid as usize].weight;
        !(next_w > parent_w * self.cfg.inline_preempt_ratio && next_w.is_finite())
    }

    fn snapshot_stats(&self) -> DagExecStats {
        let mut st = DagExecStats {
            num_nodes: self.num_nodes,
            num_tasks: self.tasks.len(),
            num_initial_tasks: self.initial_tasks.len(),
            dfs_contiguous: self.dfs_contiguous,
            ..Default::default()
        };
        for c in &self.counters {
            st.inline_continuations += c.inline_continuations.load(Ordering::Relaxed);
            st.deque_pushes += c.deque_pushes.load(Ordering::Relaxed);
            st.deque_pops += c.deque_pops.load(Ordering::Relaxed);
            st.steals += c.steals.load(Ordering::Relaxed);
            st.init_claims += c.init_claims.load(Ordering::Relaxed);
            st.parks += c.parks.load(Ordering::Relaxed);
        }
        st
    }
}

impl<F: Fn(usize) + Sync> Job for DagJob<'_, F> {
    fn run_worker(&self, worker_id: usize) {
        // Guard drop order: `busy` drops first, then `_host_guard` restores TLS before
        // `run_worker` exits and before `InFlightGuard` drops.
        let _host_guard = ActiveHostGuard::enter(self.pool_id, worker_id, &self.host);
        let mut busy = BusyDagGuard::new(&self.host.active_dag_workers.0);

        let mut rng_state = ((worker_id as u64).wrapping_add(1))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ 0xBF58_476D_1CE4_E5B9;

        let mut current = match self.acquire_next_task(worker_id, &mut rng_state, &mut busy) {
            Some(tid) => tid,
            None => return,
        };

        loop {
            if self.execute_task(current).is_err() {
                return;
            }

            // Release all writes from `current` and synchronize with sibling children via
            // AcqRel RMW on `remaining_deps[parent]`. The worker observing `prev == 1` has
            // a happens-before edge from every child of `parent`.
            let parent = self.tasks[current as usize].parent_task;
            if parent != NO_PARENT {
                let prev = self.remaining_deps[parent as usize].fetch_sub(1, Ordering::AcqRel);
                debug_assert!(
                    prev >= 1,
                    "remaining_deps underflow at parent task {parent}"
                );
                if prev == 1 {
                    if self.should_continue_inline(parent) {
                        if self.collect_stats {
                            self.counters[worker_id]
                                .inline_continuations
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        current = parent;
                        continue;
                    } else {
                        self.push_local(worker_id, parent);
                    }
                }
            } else {
                let prev_roots = self.remaining_roots.0.fetch_sub(1, Ordering::AcqRel);
                debug_assert!(prev_roots >= 1, "remaining_roots underflow");
                if prev_roots == 1 {
                    self.host.mark_done();
                    return;
                }
            }

            match self.acquire_next_task(worker_id, &mut rng_state, &mut busy) {
                Some(next) => current = next,
                None => return,
            }
        }
    }

    fn cancel(&self) {
        self.host.aborted.store(true, Ordering::Release);
        self.host.wake_all_if_sleeping();
    }
}

// ============================================================================
// Top-Level ParallelForJob
// ============================================================================

struct ParallelForJob<'a, F: Fn(usize) + Sync> {
    count: usize,
    chunk: usize,
    next: CachePadded<AtomicUsize>,
    aborted: AtomicBool,
    panic_payload: Mutex<Option<Box<dyn Any + Send + 'static>>>,
    f: &'a F,
}

impl<F: Fn(usize) + Sync> Job for ParallelForJob<'_, F> {
    fn run_worker(&self, worker_id: usize) {
        let _wid_guard = WorkerIdGuard::enter(worker_id);
        loop {
            if self.aborted.load(Ordering::Acquire) {
                return;
            }
            let start = self.next.0.fetch_add(self.chunk, Ordering::Relaxed);
            if start >= self.count {
                return;
            }
            let end = start.saturating_add(self.chunk).min(self.count);
            for idx in start..end {
                if self.aborted.load(Ordering::Relaxed) {
                    return;
                }
                let res = catch_unwind(AssertUnwindSafe(|| {
                    (self.f)(idx);
                }));
                if let Err(payload) = res {
                    self.aborted.store(true, Ordering::Release);
                    let mut slot = self.panic_payload.lock().unwrap_or_else(|e| e.into_inner());
                    if slot.is_none() {
                        *slot = Some(payload);
                    }
                    return;
                }
            }
        }
    }

    fn cancel(&self) {
        self.aborted.store(true, Ordering::Release);
    }
}

// ============================================================================
// Worker Thread Main & Single-Thread Inline Fast Path
// ============================================================================

/// Detect the default worker count when `num_threads == 0`.
///
/// Honors `NATIVE_HSL_THREADS` if set to a positive integer; otherwise uses
/// `std::thread::available_parallelism()`, halving on x86/x86_64 when `>= 8` to target
/// physical cores rather than SMT siblings (better L1/L2 and AVX-512 utilization).
fn detect_default_threads() -> usize {
    if let Ok(val) = std::env::var("NATIVE_HSL_THREADS")
        && let Ok(parsed) = val.trim().parse::<usize>()
        && parsed > 0
    {
        return parsed;
    }

    let logical = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        if logical >= 8 {
            return (logical / 2).max(1);
        }
    }

    logical.max(1)
}

#[derive(Clone, Copy)]
enum EnterResult {
    Job(*const ErasedJob),
    None,
    Skipped,
    Shutdown,
}

/// Lock-free attempt by a background worker to enter the currently published job.
///
/// Atomically increments `in_flight` in `job_state` ONLY if `PUBLISHED_BIT == 1`, `gen != seen_gen`,
/// and `worker_id <= active_worker_limit`.
#[inline]
fn try_enter_job(inner: &PoolInner, worker_id: usize, seen_gen: &mut u64) -> EnterResult {
    loop {
        let st = inner.job_state.0.load(Ordering::Acquire);
        if (st & SHUTDOWN_BIT) != 0 {
            return EnterResult::Shutdown;
        }
        if (st & PUBLISHED_BIT) == 0 {
            return EnterResult::None;
        }
        let job_gen = (st >> GEN_SHIFT) & GEN_MASK;
        if job_gen == *seen_gen {
            return EnterResult::None;
        }
        // `active_worker_limit` was stored before the Release store to `job_state`.
        if worker_id > inner.active_worker_limit.load(Ordering::Relaxed) {
            *seen_gen = job_gen;
            return EnterResult::Skipped;
        }
        match inner.job_state.0.compare_exchange_weak(
            st,
            st + 1,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => {
                *seen_gen = job_gen;
                let ptr = inner.active_job.load(Ordering::Relaxed);
                debug_assert!(!ptr.is_null());
                return EnterResult::Job(ptr);
            }
            Err(_) => continue,
        }
    }
}

/// Background worker thread entry point with lock-free job entry and adaptive short
/// hybrid spin-wait before parking on `work_cvar`.
fn worker_main(inner: Arc<PoolInner>, worker_id: usize) {
    let mut seen_gen: u64 = 0;
    let mut warm = false;

    loop {
        let job_ptr = 'acquire: loop {
            match try_enter_job(&inner, worker_id, &mut seen_gen) {
                EnterResult::Job(ptr) => break 'acquire ptr,
                EnterResult::Shutdown => return,
                EnterResult::Skipped => {
                    warm = false;
                }
                EnterResult::None => {}
            }

            if warm {
                // Short time-bounded spin (~150 us) right after completing a real job so
                // back-to-back `parallel_for` / `execute_dag` / IPM `refactor_values` calls
                // never pay Windows `Condvar` wakeup jitter, yet idle workers still park promptly.
                let start = Instant::now();
                let mut iters = 0usize;
                loop {
                    std::hint::spin_loop();
                    match try_enter_job(&inner, worker_id, &mut seen_gen) {
                        EnterResult::Job(ptr) => break 'acquire ptr,
                        EnterResult::Shutdown => return,
                        EnterResult::Skipped => {
                            warm = false;
                            break;
                        }
                        EnterResult::None => {}
                    }
                    iters += 1;
                    if iters >= SPIN_TIME_CHECK_STRIDE {
                        iters = 0;
                        if start.elapsed().as_nanos() >= WORKER_SPIN_NS as u128 {
                            break;
                        }
                    }
                }
            } else {
                for _ in 0..WORKER_COLD_SPIN_ITERS {
                    std::hint::spin_loop();
                    match try_enter_job(&inner, worker_id, &mut seen_gen) {
                        EnterResult::Job(ptr) => break 'acquire ptr,
                        EnterResult::Shutdown => return,
                        EnterResult::Skipped => break,
                        EnterResult::None => {}
                    }
                }
            }

            // Dekker-ordered park on `work_cvar` (0% CPU usage when idle).
            let mut g = inner.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            inner.parked_workers.0.fetch_add(1, Ordering::Relaxed);
            fence(Ordering::SeqCst);
            let entered = loop {
                match try_enter_job(&inner, worker_id, &mut seen_gen) {
                    EnterResult::Job(ptr) => break Some(ptr),
                    EnterResult::Shutdown => {
                        inner.parked_workers.0.fetch_sub(1, Ordering::Relaxed);
                        return;
                    }
                    EnterResult::Skipped | EnterResult::None => {
                        g = inner.work_cvar.wait(g).unwrap_or_else(|e| e.into_inner());
                    }
                }
            };
            inner.parked_workers.0.fetch_sub(1, Ordering::Relaxed);
            drop(g);
            if let Some(ptr) = entered {
                break 'acquire ptr;
            }
        };

        warm = true;

        // Guard ordering: `_in_worker` drops BEFORE `_in_flight`, and `job_ptr` is never
        // dereferenced after `run_worker` / `cancel` return.
        let _in_flight = InFlightGuard { inner: &inner };
        let _in_worker = InWorkerGuard::enter();

        let res = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `in_flight` was incremented while `PUBLISHED_BIT == 1`, so
            // `PublishGuard::drop` cannot complete until `_in_flight` drops.
            let erased = unsafe { &*job_ptr };
            unsafe { (erased.run_fn)(erased.data, worker_id) };
        }));
        if res.is_err() {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                let erased = unsafe { &*job_ptr };
                unsafe { (erased.cancel_fn)(erased.data) };
            }));
        }
    }
}

/// Single-thread inline DAG execution.
///
/// Uses a zero-allocation sequential loop when `parents` is already postordered (`p > c` for all
/// non-root nodes), and falls back to a local max-weight priority queue for non-postordered
/// forests so dependency ordering is always strictly respected.
fn execute_dag_inline<F>(
    num_nodes: usize,
    parents: &[isize],
    children_ptr: &[usize],
    weights: &[f64],
    f: &F,
) where
    F: Fn(usize) + Sync,
{
    if num_nodes == 0 {
        return;
    }
    if num_nodes == 1 {
        f(0);
        return;
    }

    let is_postorder = (0..num_nodes).all(|c| {
        let p = parents[c];
        p < 0 || (p as usize) > c
    });

    if is_postorder {
        for node in 0..num_nodes {
            f(node);
        }
        return;
    }

    let mut remaining = vec![0usize; num_nodes];
    let mut ready = BinaryHeap::new();
    for u in 0..num_nodes {
        let start = children_ptr[u];
        let end = children_ptr[u + 1];
        assert!(
            start <= end,
            "children_ptr is not monotonic at node {u}: {start} > {end}"
        );
        let deg = end - start;
        remaining[u] = deg;
        if deg == 0 {
            ready.push(WeightedNode::new(weights[u], u));
        }
    }

    let mut completed = 0usize;
    while let Some(wn) = ready.pop() {
        let node = wn.node;
        f(node);
        completed += 1;
        let p = parents[node];
        if p >= 0 {
            let p_idx = p as usize;
            assert!(
                p_idx < num_nodes,
                "parent index {p_idx} out of bounds for num_nodes {num_nodes}"
            );
            remaining[p_idx] -= 1;
            if remaining[p_idx] == 0 {
                ready.push(WeightedNode::new(weights[p_idx], p_idx));
            }
        }
    }

    assert_eq!(
        completed, num_nodes,
        "execute_dag: visited {completed} of {num_nodes} nodes (possible cycle or inconsistent children_ptr)"
    );
}

// ============================================================================
// Public `DagThreadPool`
// ============================================================================

/// Persistent, panic-safe, fork-safe, lock-free work-stealing task-DAG thread pool with
/// deadlock-free idle-aware depth-1 nested parallelism.
///
/// When configured with 1 thread, no background OS threads are spawned and all work executes
/// inline with zero synchronization overhead. When configured with `N > 1` threads, `N - 1`
/// persistent background workers cooperate with the calling thread (worker 0) for `N` total
/// active threads.
pub struct DagThreadPool {
    num_threads: usize,
    creator_pid: u32,
    exec_lock: Mutex<()>,
    inner: Option<Arc<PoolInner>>,
    workers: Vec<JoinHandle<()>>,
}

impl fmt::Debug for DagThreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DagThreadPool")
            .field("num_threads", &self.num_threads)
            .field("bg_workers", &self.workers.len())
            .finish()
    }
}

impl DagThreadPool {
    /// Creates a new `DagThreadPool`.
    ///
    /// - `num_threads == 0`: auto-detects physical cores (honoring `NATIVE_HSL_THREADS` if set).
    /// - `num_threads == 1`: spawns 0 background threads and executes all work inline.
    /// - `num_threads > 1`: spawns `num_threads - 1` background workers; the calling thread
    ///   participates as worker 0 for `num_threads` total concurrent executors.
    pub fn new(num_threads: usize) -> Self {
        let target = if num_threads == 0 {
            detect_default_threads()
        } else {
            num_threads
        };

        let creator_pid = std::process::id();

        if target <= 1 {
            return Self {
                num_threads: 1,
                creator_pid,
                exec_lock: Mutex::new(()),
                inner: None,
                workers: Vec::new(),
            };
        }

        let bg_count = target - 1;
        let inner = Arc::new(PoolInner {
            job_state: CachePadded(AtomicU64::new(0)),
            active_job: AtomicPtr::new(std::ptr::null_mut()),
            active_worker_limit: AtomicUsize::new(bg_count),
            published_gen: AtomicU64::new(0),
            top_level_busy: AtomicBool::new(false),
            parked_workers: CachePadded(AtomicUsize::new(0)),
            wake_lock: Mutex::new(()),
            work_cvar: Condvar::new(),
            caller_waiting: AtomicBool::new(false),
            done_lock: Mutex::new(()),
            done_cvar: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(bg_count);
        for worker_id in 1..=bg_count {
            let inner_clone = Arc::clone(&inner);
            match thread::Builder::new()
                .name(format!("native-hsl-w{worker_id}"))
                .spawn(move || worker_main(inner_clone, worker_id))
            {
                Ok(handle) => workers.push(handle),
                Err(_) => break,
            }
        }

        let actual_threads = 1 + workers.len();
        let inner_opt = if workers.is_empty() {
            None
        } else {
            Some(inner)
        };

        Self {
            num_threads: actual_threads,
            creator_pid,
            exec_lock: Mutex::new(()),
            inner: inner_opt,
            workers,
        }
    }

    /// Returns the total number of execution threads (including the calling thread).
    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    #[inline]
    fn pool_id(&self) -> usize {
        self.inner
            .as_ref()
            .map_or(0, |arc| Arc::as_ptr(arc) as usize)
    }

    /// Returns true if we can dispatch a top-level job across background workers
    /// (multi-threaded, not nested inside an active worker, and not in a post-`fork()` child).
    #[inline]
    fn can_use_workers(&self) -> bool {
        self.num_threads > 1
            && self.inner.is_some()
            && !IN_WORKER.with(Cell::get)
            && std::process::id() == self.creator_pid
    }

    /// Lock-free atomic hint indicating whether workers in this pool are currently idle and
    /// available to assist with intra-front parallelism (for idle-aware nested dispatch).
    ///
    /// - Returns `false` on single-threaded pools, post-`fork()` children, or when already
    ///   inside a depth-1 `parallel_for_nested` sub-job.
    /// - Inside `execute_dag` on this pool: returns `true` whenever fewer than `num_threads`
    ///   workers are actively executing independent DAG tasks.
    /// - Outside any worker (top-level): returns `true` when background workers are idle.
    #[inline]
    pub fn has_idle_workers(&self) -> bool {
        if self.num_threads <= 1 || std::process::id() != self.creator_pid {
            return false;
        }
        let Some(inner) = &self.inner else {
            return false;
        };
        if IN_NESTED_SUBJOB.with(Cell::get) {
            return false;
        }
        let pid = Arc::as_ptr(inner) as usize;
        if let Some(ah) = ACTIVE_HOST.with(Cell::get)
            && ah.pool_id == pid
        {
            // SAFETY: `ACTIVE_HOST` is set exclusively inside `DagJob::run_worker` for this
            // pool and restored on drop before `InFlightGuard` / `PublishGuard` complete.
            let host = unsafe { &*ah.host };
            return host.has_idle_workers();
        }
        if IN_WORKER.with(Cell::get) {
            return false;
        }
        !inner.top_level_busy.load(Ordering::Relaxed)
    }

    /// Dispatches a stack-allocated `Job` across the calling thread and up to
    /// `active_threads - 1` background workers, blocking until every participating worker has
    /// completely exited `Job::run_worker`.
    fn dispatch_job_with_threads<J: Job>(&self, job: &J, active_threads: usize) {
        let inner = self
            .inner
            .as_ref()
            .expect("dispatch_job called without worker pool");

        let _exec_guard = self.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        let _top_busy = TopLevelBusyGuard::enter(&inner.top_level_busy);

        let bg_limit = active_threads.saturating_sub(1).min(self.workers.len());

        // Stack-allocated thin dispatch descriptor; strictly outlives `_publish_guard`.
        let erased = ErasedJob::new(job);

        let prev_gen = inner.published_gen.load(Ordering::Relaxed);
        let mut next_gen = prev_gen.wrapping_add(1) & GEN_MASK;
        if next_gen == 0 {
            next_gen = 1;
        }
        inner.published_gen.store(next_gen, Ordering::Relaxed);

        inner.active_job.store(
            &erased as *const ErasedJob as *mut ErasedJob,
            Ordering::Relaxed,
        );
        inner.active_worker_limit.store(bg_limit, Ordering::Relaxed);

        debug_assert_eq!(
            inner.job_state.0.load(Ordering::Relaxed) & (PUBLISHED_BIT | COUNT_MASK),
            0
        );
        // Publish with Release so `active_job`, `active_worker_limit`, and `job` are visible
        // to any worker observing `PUBLISHED_BIT | (next_gen << GEN_SHIFT)` with Acquire.
        inner
            .job_state
            .0
            .store(PUBLISHED_BIT | (next_gen << GEN_SHIFT), Ordering::Release);

        // Dekker wakeup: zero mutex/syscall traffic when workers are in their active spin window.
        fence(Ordering::SeqCst);
        if inner.parked_workers.0.load(Ordering::Relaxed) > 0 {
            let _g = inner.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            inner.work_cvar.notify_all();
        }

        // Guard drop order: `_in_worker` drops first, then `_publish_guard` drains all
        // participating workers before `erased` and `job` drop, then `_top_busy`, then `_exec_guard`.
        let _publish_guard = PublishGuard { inner, job };
        let _in_worker = InWorkerGuard::enter();

        job.run_worker(0);
    }

    /// Executes `f(node)` for every `node in 0..num_nodes` in bottom-up dependency order.
    ///
    /// Guarantees:
    /// - Every child `c` of parent `p` completely finishes (with Release/Acquire memory
    ///   synchronization) before `f(p)` begins.
    /// - Uses 2D subtree coarsening, critical-path priority (`cp_to_root`), direct inline
    ///   parent continuation, and lock-free Chase-Lev work-stealing.
    /// - Workers inside `f(node)` may call `has_idle_workers()` and `parallel_for_nested()`
    ///   to harvest idle threads for intra-front parallelism without deadlocking.
    /// - If any invocation of `f(node)` panics, remaining work is cancelled cleanly, all
    ///   in-flight workers exit without deadlocking, and the panic is propagated on the
    ///   calling thread.
    pub fn execute_dag<F>(
        &self,
        num_nodes: usize,
        parents: &[isize],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        f: F,
    ) where
        F: Fn(usize) + Sync,
    {
        self.execute_dag_with_config(
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            DagScheduleConfig::default(),
            f,
        );
    }

    /// Executes `f(node)` in bottom-up dependency order using at most `max_threads` active
    /// threads (clamped to `1..=self.num_threads()`) without recreating the pool.
    ///
    /// Useful for capping worker participation (e.g., 2T/4T) on small-to-medium matrices.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_dag_with_threads<F>(
        &self,
        max_threads: usize,
        num_nodes: usize,
        parents: &[isize],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        f: F,
    ) where
        F: Fn(usize) + Sync,
    {
        let _ = self.execute_dag_internal(
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            DagScheduleConfig::default(),
            max_threads.clamp(1, self.num_threads),
            false,
            &f,
        );
    }

    /// Execute DAG with explicit scheduling configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_dag_with_config<F>(
        &self,
        num_nodes: usize,
        parents: &[isize],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        cfg: DagScheduleConfig,
        f: F,
    ) where
        F: Fn(usize) + Sync,
    {
        let _ = self.execute_dag_internal(
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            cfg,
            self.num_threads,
            false,
            &f,
        );
    }

    /// Execute DAG and return scheduler telemetry (`DagExecStats`).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_dag_with_stats<F>(
        &self,
        num_nodes: usize,
        parents: &[isize],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        cfg: DagScheduleConfig,
        f: F,
    ) -> DagExecStats
    where
        F: Fn(usize) + Sync,
    {
        self.execute_dag_internal(
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            cfg,
            self.num_threads,
            true,
            &f,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_dag_internal<F>(
        &self,
        num_nodes: usize,
        parents: &[isize],
        children_ptr: &[usize],
        children: &[usize],
        weights: &[f64],
        cfg: DagScheduleConfig,
        active_threads: usize,
        collect_stats: bool,
        f: &F,
    ) -> DagExecStats
    where
        F: Fn(usize) + Sync,
    {
        if num_nodes == 0 {
            return DagExecStats::default();
        }

        assert!(
            parents.len() >= num_nodes,
            "parents.len() ({}) < num_nodes ({})",
            parents.len(),
            num_nodes
        );
        assert!(
            children_ptr.len() >= num_nodes + 1,
            "children_ptr.len() ({}) < num_nodes + 1 ({})",
            children_ptr.len(),
            num_nodes + 1
        );
        assert!(
            weights.len() >= num_nodes,
            "weights.len() ({}) < num_nodes ({})",
            weights.len(),
            num_nodes
        );
        assert!(
            children_ptr[num_nodes] <= children.len(),
            "children_ptr[num_nodes] ({}) > children.len() ({})",
            children_ptr[num_nodes],
            children.len()
        );

        #[cfg(debug_assertions)]
        {
            for p in 0..num_nodes {
                for &c in &children[children_ptr[p]..children_ptr[p + 1]] {
                    debug_assert!(
                        c < num_nodes,
                        "child index {c} out of bounds for num_nodes {num_nodes}"
                    );
                    debug_assert_eq!(
                        parents[c], p as isize,
                        "inconsistent tree: children[{p}] contains {c} but parents[{c}] == {}",
                        parents[c]
                    );
                }
            }
        }

        let eff_threads = active_threads.clamp(1, self.num_threads);

        if num_nodes <= 1 || eff_threads <= 1 || !self.can_use_workers() {
            execute_dag_inline(num_nodes, parents, children_ptr, weights, f);
            return DagExecStats {
                num_nodes,
                num_tasks: num_nodes,
                num_initial_tasks: 1,
                ..Default::default()
            };
        }

        let job = DagJob::new(
            self.pool_id(),
            num_nodes,
            parents,
            children_ptr,
            children,
            weights,
            eff_threads,
            cfg,
            collect_stats,
            f,
        );
        self.dispatch_job_with_threads(&job, eff_threads);

        let stats = if collect_stats {
            job.snapshot_stats()
        } else {
            DagExecStats::default()
        };

        if let Some(payload) = job
            .panic_payload
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
        {
            resume_unwind(payload);
        }

        stats
    }

    /// Executes `f(i)` for every `i in 0..count` using dynamic atomic chunk scheduling.
    ///
    /// Re-entrancy safe: if called from inside an active worker (for example during
    /// `execute_dag`), runs inline on the current thread without deadlocking.
    pub fn parallel_for<F>(&self, count: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        if count == 0 {
            return;
        }

        if count <= 1 || !self.can_use_workers() {
            for i in 0..count {
                f(i);
            }
            return;
        }

        let eff_threads = count.min(self.num_threads);

        // Aim for ~16 dynamic chunks per thread for load balance on uneven triangular tiles,
        // keeping `chunk == 1` when `count` is small and capping chunk size at 1024.
        let chunk = (count / (eff_threads * 16)).clamp(1, 1024);

        let job = ParallelForJob {
            count,
            chunk,
            next: CachePadded(AtomicUsize::new(0)),
            aborted: AtomicBool::new(false),
            panic_payload: Mutex::new(None),
            f: &f,
        };

        self.dispatch_job_with_threads(&job, eff_threads);

        if let Some(payload) = job
            .panic_payload
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
        {
            resume_unwind(payload);
        }
    }

    /// Executes `f(i)` for every `i in 0..count` with depth-1 deadlock-free nested parallelism.
    ///
    /// - When called from **inside** an `execute_dag` worker on this pool: publishes a depth-1
    ///   leaf sub-job so idle/available DAG workers help execute iterations concurrently before
    ///   the calling worker returns.
    /// - When called from **inside** an already-running `parallel_for_nested` sub-job (depth >= 2):
    ///   falls back inline on the current thread, keeping the wait graph strictly acyclic.
    /// - When called from **outside** any worker (top-level): delegates to `self.parallel_for`.
    /// - On single-threaded pools, `count <= 1`, or post-`fork()` children: runs inline with
    ///   zero synchronization overhead.
    pub fn parallel_for_nested<F>(&self, count: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        if count == 0 {
            return;
        }

        if count <= 1
            || self.num_threads <= 1
            || self.inner.is_none()
            || std::process::id() != self.creator_pid
            || IN_NESTED_SUBJOB.with(Cell::get)
        {
            for i in 0..count {
                f(i);
            }
            return;
        }

        let pid = self.pool_id();
        if let Some(ah) = ACTIVE_HOST.with(Cell::get)
            && ah.pool_id == pid
        {
            // SAFETY: `ACTIVE_HOST` is set exclusively inside `DagJob::run_worker` for this
            // pool and restored before `InFlightGuard` / `PublishGuard` complete.
            let host = unsafe { &*ah.host };
            host.execute_nested_parallel_for(ah.worker_id, count, &f);
            return;
        }

        if !IN_WORKER.with(Cell::get) {
            self.parallel_for(count, f);
            return;
        }

        // Inside top-level `parallel_for` or a different pool's worker: fall back inline.
        for i in 0..count {
            f(i);
        }
    }
}

impl Drop for DagThreadPool {
    fn drop(&mut self) {
        // After a Unix `fork()`, pre-fork OS threads no longer exist in the child process;
        // avoid attempting to notify or join handles that belong to the parent process.
        if std::process::id() != self.creator_pid {
            return;
        }

        if let Some(inner) = &self.inner {
            inner.job_state.0.fetch_or(SHUTDOWN_BIT, Ordering::Release);
            fence(Ordering::SeqCst);
            let _g = inner.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            inner.work_cvar.notify_all();
        }

        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

// ============================================================================
// Comprehensive Concurrency, Coarsening, Panic, Nested & Fork Test Suite
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::UnsafeCell;
    use std::collections::HashSet;
    use std::sync::Barrier;

    /// Helper buffer backed by `UnsafeCell` to verify that Release/Acquire synchronization
    /// inside `execute_dag` makes non-atomic writes in child nodes strictly visible to parent
    /// nodes without any extra synchronization in the closure.
    struct SharedSlots<T>(Vec<UnsafeCell<T>>);

    // SAFETY: Each index `node` is written exclusively by `f(node)` once and read only by
    // `f(parent[node])`, which runs strictly after `f(node)` completes.
    unsafe impl<T: Send> Sync for SharedSlots<T> {}

    impl<T: Copy> SharedSlots<T> {
        fn new(val: T, len: usize) -> Self {
            Self((0..len).map(|_| UnsafeCell::new(val)).collect())
        }

        unsafe fn write(&self, idx: usize, val: T) {
            unsafe {
                *self.0[idx].get() = val;
            }
        }

        unsafe fn read(&self, idx: usize) -> T {
            unsafe { *self.0[idx].get() }
        }
    }

    /// Build CSR `(children_ptr, children)` from a `parents` array (`-1` for roots).
    fn build_children_csr(parents: &[isize]) -> (Vec<usize>, Vec<usize>) {
        let n = parents.len();
        let mut counts = vec![0usize; n];
        for &p in parents {
            if p >= 0 {
                counts[p as usize] += 1;
            }
        }
        let mut ptr = vec![0usize; n + 1];
        for i in 0..n {
            ptr[i + 1] = ptr[i] + counts[i];
        }
        let mut cursor = ptr[..n].to_vec();
        let mut children = vec![0usize; ptr[n]];
        for (c, &p) in parents.iter().enumerate() {
            if p >= 0 {
                let p_idx = p as usize;
                children[cursor[p_idx]] = c;
                cursor[p_idx] += 1;
            }
        }
        (ptr, children)
    }

    /// Deterministic xorshift64 PRNG (zero dependencies).
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_usize(&mut self, upper: usize) -> usize {
            (self.next_u64() as usize) % upper
        }
        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
    }

    /// Build a complete binary tree with `num_nodes = (1 << depth) - 1` numbered in postorder
    /// (children always have smaller indices than their parent).
    fn make_postordered_binary_tree(depth: u32) -> (Vec<isize>, Vec<usize>, Vec<usize>, Vec<f64>) {
        let num_nodes = (1usize << depth) - 1;
        let mut parents = vec![-1isize; num_nodes];
        let mut weights = vec![0.0f64; num_nodes];

        fn fill(
            d: u32,
            next_id: &mut usize,
            parents: &mut [isize],
            weights: &mut [f64],
        ) -> (usize, f64) {
            if d == 1 {
                let id = *next_id;
                *next_id += 1;
                weights[id] = 100.0 + (id as f64) * 10.0;
                return (id, weights[id]);
            }
            let (l_id, l_w) = fill(d - 1, next_id, parents, weights);
            let (r_id, r_w) = fill(d - 1, next_id, parents, weights);
            let id = *next_id;
            *next_id += 1;
            parents[l_id] = id as isize;
            parents[r_id] = id as isize;
            let w = 1_000.0 + l_w + r_w;
            weights[id] = w;
            (id, w)
        }

        let mut next_id = 0usize;
        let (root, _) = fill(depth, &mut next_id, &mut parents, &mut weights);
        assert_eq!(next_id, num_nodes);
        assert_eq!(root, num_nodes - 1);

        let (children_ptr, children) = build_children_csr(&parents);
        (parents, children_ptr, children, weights)
    }

    /// Compute exact sequential bottom-up hash over any valid forest (works for any numbering).
    fn sequential_dag_hash(
        parents: &[isize],
        children_ptr: &[usize],
        children: &[usize],
    ) -> Vec<u64> {
        let n = parents.len();
        let mut rem: Vec<usize> = (0..n)
            .map(|u| children_ptr[u + 1] - children_ptr[u])
            .collect();
        let mut stack: Vec<usize> = (0..n).filter(|&u| rem[u] == 0).collect();
        let mut vals = vec![0u64; n];
        let mut visited = 0usize;

        while let Some(u) = stack.pop() {
            let mut acc = (u as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(1);
            for &c in &children[children_ptr[u]..children_ptr[u + 1]] {
                acc = acc.wrapping_add(vals[c].rotate_left(7));
            }
            vals[u] = acc;
            visited += 1;
            let p = parents[u];
            if p >= 0 {
                let p_idx = p as usize;
                rem[p_idx] -= 1;
                if rem[p_idx] == 0 {
                    stack.push(p_idx);
                }
            }
        }
        assert_eq!(visited, n);
        vals
    }

    #[test]
    fn test_01_send_sync_and_pool_construction() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<DagThreadPool>();

        let p1 = DagThreadPool::new(1);
        assert_eq!(p1.num_threads(), 1);
        assert!(p1.workers.is_empty());
        assert!(p1.inner.is_none());
        assert!(!p1.has_idle_workers());
        assert!(format!("{p1:?}").contains("DagThreadPool"));

        let p0 = DagThreadPool::new(0);
        assert!(p0.num_threads() >= 1);

        let p4 = DagThreadPool::new(4);
        assert_eq!(p4.num_threads(), 4);
        assert_eq!(p4.workers.len(), 3);
        assert!(p4.has_idle_workers());
    }

    #[test]
    fn test_02_binary_tree_dag_ordering_and_memory_visibility() {
        let (parents, children_ptr, children, weights) = make_postordered_binary_tree(10); // 1023 nodes
        let n = parents.len();
        let expected = sequential_dag_hash(&parents, &children_ptr, &children);

        for &threads in &[1usize, 2, 4, 8] {
            let pool = DagThreadPool::new(threads);
            for &coarsen in &[DEFAULT_COARSEN_THRESHOLD, 0.0] {
                let done_flags: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
                let visits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                let slots = SharedSlots::new(0u64, n);

                pool.execute_dag_with_config(
                    n,
                    &parents,
                    &children_ptr,
                    &children,
                    &weights,
                    DagScheduleConfig {
                        coarsen_threshold: coarsen,
                        ..Default::default()
                    },
                    |u| {
                        let prev_visits = visits[u].fetch_add(1, Ordering::Relaxed);
                        assert_eq!(prev_visits, 0, "node {u} executed more than once");

                        let mut acc = (u as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(1);
                        for &c in &children[children_ptr[u]..children_ptr[u + 1]] {
                            assert!(
                                done_flags[c].load(Ordering::Relaxed),
                                "parent {u} started before child {c} finished"
                            );
                            // Non-atomic read relying purely on `execute_dag`'s Release/Acquire fence.
                            let child_val = unsafe { slots.read(c) };
                            acc = acc.wrapping_add(child_val.rotate_left(7));
                        }
                        unsafe {
                            slots.write(u, acc);
                        }
                        done_flags[u].store(true, Ordering::Relaxed);
                    },
                );

                for u in 0..n {
                    assert_eq!(visits[u].load(Ordering::Relaxed), 1);
                    assert_eq!(unsafe { slots.read(u) }, expected[u]);
                }
            }
        }
    }

    #[test]
    fn test_03_non_postordered_dag_ordering() {
        let (post_parents, _, _, post_weights) = make_postordered_binary_tree(10); // 1023 nodes
        let n = post_parents.len();

        let mut rng = Rng(0x1234_5678_9ABC_DEF0);
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.next_usize(i + 1);
            perm.swap(i, j);
        }

        let perms: Vec<Vec<usize>> = vec![(0..n).rev().collect(), perm];
        for pmap in perms {
            let mut parents = vec![-1isize; n];
            let mut weights = vec![0.0f64; n];
            for old in 0..n {
                let new = pmap[old];
                weights[new] = post_weights[old];
                parents[new] = if post_parents[old] < 0 {
                    -1
                } else {
                    pmap[post_parents[old] as usize] as isize
                };
            }
            let (children_ptr, children) = build_children_csr(&parents);
            let expected = sequential_dag_hash(&parents, &children_ptr, &children);

            for &threads in &[1usize, 8] {
                let pool = DagThreadPool::new(threads);
                let slots = SharedSlots::new(0u64, n);
                let visits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                pool.execute_dag(n, &parents, &children_ptr, &children, &weights, |u| {
                    assert_eq!(visits[u].fetch_add(1, Ordering::Relaxed), 0);
                    let mut acc = (u as u64)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(1);
                    for &c in &children[children_ptr[u]..children_ptr[u + 1]] {
                        let cv = unsafe { slots.read(c) };
                        acc = acc.wrapping_add(cv.rotate_left(7));
                    }
                    unsafe {
                        slots.write(u, acc);
                    }
                });
                for u in 0..n {
                    assert_eq!(visits[u].load(Ordering::Relaxed), 1);
                    assert_eq!(unsafe { slots.read(u) }, expected[u]);
                }
            }
        }
    }

    #[test]
    fn test_04_random_forest_dag_and_coarsening_stress() {
        let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64);
        let pool1 = DagThreadPool::new(1);
        let pool8 = DagThreadPool::new(8);

        for trial in 0..12 {
            let n = 400 + trial * 350;
            let mut parents = vec![-1isize; n];
            let mut weights = vec![0.0f64; n];
            for u in 0..n {
                weights[u] = rng.next_f64() * 2000.0;
                if u + 1 < n && rng.next_usize(18) != 0 {
                    let p = u + 1 + rng.next_usize(n - 1 - u);
                    parents[u] = p as isize;
                }
            }
            for u in 0..n {
                if parents[u] >= 0 {
                    weights[parents[u] as usize] += weights[u];
                }
            }
            let (children_ptr, children) = build_children_csr(&parents);
            let expected = sequential_dag_hash(&parents, &children_ptr, &children);

            let res1 = SharedSlots::new(0u64, n);
            pool1.execute_dag(n, &parents, &children_ptr, &children, &weights, |u| {
                let mut acc = (u as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(1);
                for &c in &children[children_ptr[u]..children_ptr[u + 1]] {
                    acc = acc.wrapping_add(unsafe { res1.read(c) }.rotate_left(7));
                }
                unsafe {
                    res1.write(u, acc);
                }
            });

            let res8 = SharedSlots::new(0u64, n);
            let visits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool8.execute_dag(n, &parents, &children_ptr, &children, &weights, |u| {
                assert_eq!(visits[u].fetch_add(1, Ordering::Relaxed), 0);
                let mut acc = (u as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(1);
                for &c in &children[children_ptr[u]..children_ptr[u + 1]] {
                    acc = acc.wrapping_add(unsafe { res8.read(c) }.rotate_left(7));
                }
                unsafe {
                    res8.write(u, acc);
                }
            });

            for u in 0..n {
                assert_eq!(visits[u].load(Ordering::Relaxed), 1);
                assert_eq!(unsafe { res1.read(u) }, expected[u]);
                assert_eq!(unsafe { res8.read(u) }, expected[u]);
            }
        }
    }

    #[test]
    fn test_05_star_and_chain_extreme_topologies() {
        let pool = DagThreadPool::new(8);

        // 50,001-node star tree mimicking `boyd1` (50k tiny leaves into 1 root).
        let n_star = 50_001usize;
        let mut parents = vec![(n_star - 1) as isize; n_star];
        parents[n_star - 1] = -1;
        let mut weights = vec![44.0f64; n_star];
        weights[n_star - 1] = (n_star - 1) as f64 * 44.0 + 25_000.0;
        let (cptr, ch) = build_children_csr(&parents);
        let expected = sequential_dag_hash(&parents, &cptr, &ch);

        let slots = SharedSlots::new(0u64, n_star);
        let visits: Vec<AtomicUsize> = (0..n_star).map(|_| AtomicUsize::new(0)).collect();
        let st = pool.execute_dag_with_stats(
            n_star,
            &parents,
            &cptr,
            &ch,
            &weights,
            DagScheduleConfig::default(),
            |u| {
                assert_eq!(visits[u].fetch_add(1, Ordering::Relaxed), 0);
                let mut acc = (u as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(1);
                for &c in &ch[cptr[u]..cptr[u + 1]] {
                    acc = acc.wrapping_add(unsafe { slots.read(c) }.rotate_left(7));
                }
                unsafe {
                    slots.write(u, acc);
                }
            },
        );
        assert!(
            st.num_tasks < 256,
            "expected star tree to coarsen below 256 tasks, got {}",
            st.num_tasks
        );
        assert!(st.dfs_contiguous);
        assert!(st.num_initial_tasks > 1);
        assert!(st.init_claims > 0);
        assert_eq!(unsafe { slots.read(n_star - 1) }, expected[n_star - 1]);
        for u in 0..n_star {
            assert_eq!(visits[u].load(Ordering::Relaxed), 1);
        }

        // 5,000-node deep chain verifying 100% direct inline parent continuation.
        let n_chain = 5_000usize;
        let mut c_parents: Vec<isize> = (1..=n_chain).map(|i| i as isize).collect();
        c_parents[n_chain - 1] = -1;
        let c_weights: Vec<f64> = (1..=n_chain).map(|i| (i as f64) * 100_000.0).collect();
        let (ccptr, cch) = build_children_csr(&c_parents);
        let c_exp = sequential_dag_hash(&c_parents, &ccptr, &cch);
        let c_slots = SharedSlots::new(0u64, n_chain);
        let st_chain = pool.execute_dag_with_stats(
            n_chain,
            &c_parents,
            &ccptr,
            &cch,
            &c_weights,
            DagScheduleConfig {
                coarsen_threshold: 0.0,
                ..Default::default()
            },
            |u| {
                let mut acc = (u as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(1);
                for &c in &cch[ccptr[u]..ccptr[u + 1]] {
                    acc = acc.wrapping_add(unsafe { c_slots.read(c) }.rotate_left(7));
                }
                unsafe {
                    c_slots.write(u, acc);
                }
            },
        );
        assert_eq!(st_chain.inline_continuations, n_chain - 1);
        assert_eq!(st_chain.num_nodes, n_chain);
        let _ = (
            st_chain.deque_pushes,
            st_chain.deque_pops,
            st_chain.steals,
            st_chain.parks,
        );
        assert_eq!(unsafe { c_slots.read(n_chain - 1) }, c_exp[n_chain - 1]);
    }

    #[test]
    fn test_06_priority_scheduling_and_edge_weights() {
        let parents = [-1isize, 0, 0, 0, 0];
        let (cptr, ch) = build_children_csr(&parents);
        let weights = [200.0, 10.0, 50.0, 30.0, 90.0];
        let order = Mutex::new(Vec::new());
        let pool1 = DagThreadPool::new(1);
        pool1.execute_dag(5, &parents, &cptr, &ch, &weights, |u| {
            order.lock().unwrap().push(u);
        });
        assert_eq!(*order.lock().unwrap(), vec![4, 2, 3, 1, 0]);

        let (bp, bcptr, bch, _) = make_postordered_binary_tree(9); // 511 nodes
        let n = bp.len();
        let expected = sequential_dag_hash(&bp, &bcptr, &bch);
        let pool8 = DagThreadPool::new(8);

        let weight_cases: Vec<Vec<f64>> = vec![
            vec![0.0; n],
            vec![-0.0; n],
            vec![f64::NAN; n],
            (0..n)
                .map(|i| match i % 5 {
                    0 => f64::NAN,
                    1 => f64::NEG_INFINITY,
                    2 => -10.0,
                    3 => 0.0,
                    _ => 1.0,
                })
                .collect(),
            (0..n).map(|i| (n - i) as f64).collect(),
        ];

        for w in weight_cases {
            let slots = SharedSlots::new(0u64, n);
            pool8.execute_dag(n, &bp, &bcptr, &bch, &w, |u| {
                let mut acc = (u as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(1);
                for &c in &bch[bcptr[u]..bcptr[u + 1]] {
                    acc = acc.wrapping_add(unsafe { slots.read(c) }.rotate_left(7));
                }
                unsafe {
                    slots.write(u, acc);
                }
            });
            assert_eq!(unsafe { slots.read(n - 1) }, expected[n - 1]);
        }
    }

    #[test]
    fn test_07_parallel_for_and_top_level_nested_parity() {
        let pool1 = DagThreadPool::new(1);
        let pool8 = DagThreadPool::new(8);

        for &count in &[0usize, 1, 2, 7, 8, 9, 63, 64, 65, 1024, 20_000] {
            let out1: Vec<AtomicU64> = (0..count).map(|_| AtomicU64::new(0)).collect();
            let out8: Vec<AtomicU64> = (0..count).map(|_| AtomicU64::new(0)).collect();
            let out8_nested: Vec<AtomicU64> = (0..count).map(|_| AtomicU64::new(0)).collect();
            let hits8: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();
            let hits8_nested: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();

            pool1.parallel_for(count, |i| {
                let v = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1);
                out1[i].store(v, Ordering::Relaxed);
            });
            pool8.parallel_for(count, |i| {
                assert_eq!(hits8[i].fetch_add(1, Ordering::Relaxed), 0);
                let v = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1);
                out8[i].store(v, Ordering::Relaxed);
            });
            pool8.parallel_for_nested(count, |i| {
                assert_eq!(hits8_nested[i].fetch_add(1, Ordering::Relaxed), 0);
                let v = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1);
                out8_nested[i].store(v, Ordering::Relaxed);
            });

            for i in 0..count {
                assert_eq!(hits8[i].load(Ordering::Relaxed), 1);
                assert_eq!(hits8_nested[i].load(Ordering::Relaxed), 1);
                let v1 = out1[i].load(Ordering::Relaxed);
                assert_eq!(v1, out8[i].load(Ordering::Relaxed));
                assert_eq!(v1, out8_nested[i].load(Ordering::Relaxed));
            }
        }
    }

    #[test]
    fn test_08_reentrant_parallel_for_and_dag_inside_workers() {
        let (parents, children_ptr, children, weights) = make_postordered_binary_tree(8); // 255 nodes
        let n = parents.len();
        let pool = DagThreadPool::new(8);
        let sums: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();

        pool.execute_dag(n, &parents, &children_ptr, &children, &weights, |u| {
            let local_sum = AtomicUsize::new(0);
            pool.parallel_for(64, |k| {
                local_sum.fetch_add(k + 1, Ordering::Relaxed);
            });
            assert_eq!(local_sum.load(Ordering::Relaxed), 64 * 65 / 2);

            let sub_parents = [2isize, 2, -1];
            let sub_cptr = [0usize, 0, 0, 2];
            let sub_ch = [0usize, 1];
            let sub_w = [1.0, 1.0, 3.0];
            let sub_count = AtomicUsize::new(0);
            pool.execute_dag(3, &sub_parents, &sub_cptr, &sub_ch, &sub_w, |_| {
                sub_count.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(sub_count.load(Ordering::Relaxed), 3);

            let mut total = local_sum.load(Ordering::Relaxed);
            for &c in &children[children_ptr[u]..children_ptr[u + 1]] {
                total += sums[c].load(Ordering::Relaxed);
            }
            sums[u].store(total, Ordering::Relaxed);
        });

        assert_eq!(sums[n - 1].load(Ordering::Relaxed), n * (64 * 65 / 2));
    }

    #[test]
    fn test_09_nested_parallel_for_harnesses_idle_workers_and_depth2_inline() {
        let pool = DagThreadPool::new(8);
        // 4-node chain: only 1 worker can hold a DAG node at a time, leaving 7 workers idle!
        let parents = [1isize, 2, 3, -1];
        let (cptr, ch) = build_children_csr(&parents);
        let weights = [100_000.0, 200_000.0, 300_000.0, 400_000.0];

        let helper_threads = Mutex::new(HashSet::new());
        let total_acc = AtomicUsize::new(0);

        pool.execute_dag(4, &parents, &cptr, &ch, &weights, |u| {
            // 7 background workers are idle during this chain!
            assert!(
                pool.has_idle_workers(),
                "expected idle workers during chain node {u}"
            );

            let seen_hits: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(0)).collect();
            pool.parallel_for_nested(64, |i| {
                // Depth-1 leaf sub-job must report no idle workers for depth-2 spawning.
                assert!(!pool.has_idle_workers());
                assert_eq!(seen_hits[i].fetch_add(1, Ordering::Relaxed), 0);
                helper_threads
                    .lock()
                    .unwrap()
                    .insert(thread::current().id());

                // Real non-foldable CPU work (~50 us/tile) so idle workers claim tiles concurrently.
                let mut x = (i as u64).wrapping_add(1);
                for _ in 0..40_000 {
                    x = std::hint::black_box(x)
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1);
                }
                std::hint::black_box(x);

                // Depth-2 nested call MUST fall back inline without deadlocking!
                let inner_sum = AtomicUsize::new(0);
                pool.parallel_for_nested(16, |j| {
                    inner_sum.fetch_add(j + 1, Ordering::Relaxed);
                });
                assert_eq!(inner_sum.load(Ordering::Relaxed), 16 * 17 / 2);
                total_acc.fetch_add(inner_sum.load(Ordering::Relaxed), Ordering::Relaxed);
            });

            for (i, h) in seen_hits.iter().enumerate() {
                assert_eq!(h.load(Ordering::Relaxed), 1, "tile {i} on node {u}");
            }
        });

        assert_eq!(total_acc.load(Ordering::Relaxed), 4 * 64 * (16 * 17 / 2));
        let distinct = helper_threads.lock().unwrap().len();
        assert!(
            distinct >= 2,
            "expected parallel_for_nested inside execute_dag to use multiple threads, got {distinct}"
        );
    }

    #[test]
    fn test_10_nested_parallel_for_concurrent_multi_owner_tree_stress() {
        let (parents, children_ptr, children, weights) = make_postordered_binary_tree(9); // 511 nodes
        let n = parents.len();
        let expected = sequential_dag_hash(&parents, &children_ptr, &children);
        let pool = DagThreadPool::new(8);

        let slots = SharedSlots::new(0u64, n);
        let tile_totals: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();

        // Disable coarsening so all 511 nodes run as independent DAG tasks and many workers
        // simultaneously publish depth-1 `parallel_for_nested` sub-jobs.
        pool.execute_dag_with_config(
            n,
            &parents,
            &children_ptr,
            &children,
            &weights,
            DagScheduleConfig {
                coarsen_threshold: 0.0,
                ..Default::default()
            },
            |u| {
                let node_sum = AtomicUsize::new(0);
                let count = 32 + (u % 33);
                pool.parallel_for_nested(count, |i| {
                    // Occasional depth-2 call inside high-contention multi-owner tree.
                    let mut v = i + 1;
                    if i % 11 == 0 {
                        let d2 = AtomicUsize::new(0);
                        pool.parallel_for_nested(8, |k| {
                            d2.fetch_add(k, Ordering::Relaxed);
                        });
                        v += d2.load(Ordering::Relaxed);
                    }
                    node_sum.fetch_add(v, Ordering::Relaxed);
                });

                let mut expected_sum = count * (count + 1) / 2;
                let d2_hits = (0..count).filter(|i| i % 11 == 0).count();
                expected_sum += d2_hits * (7 * 8 / 2);
                assert_eq!(node_sum.load(Ordering::Relaxed), expected_sum);
                tile_totals[u].store(expected_sum, Ordering::Relaxed);

                let mut acc = (u as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(1);
                for &c in &children[children_ptr[u]..children_ptr[u + 1]] {
                    acc = acc.wrapping_add(unsafe { slots.read(c) }.rotate_left(7));
                }
                unsafe {
                    slots.write(u, acc);
                }
            },
        );

        for u in 0..n {
            assert_eq!(unsafe { slots.read(u) }, expected[u]);
            assert!(tile_totals[u].load(Ordering::Relaxed) > 0);
        }
    }

    #[test]
    fn test_11_has_idle_workers_saturated_vs_narrow() {
        let pool = DagThreadPool::new(4);
        // 4 leaves into 1 root (5 nodes total): all 4 threads saturate on the 4 leaves,
        // then 3 threads go idle when only the root remains.
        let parents = [4isize, 4, 4, 4, -1];
        let (cptr, ch) = build_children_csr(&parents);
        let weights = [100_000.0, 100_000.0, 100_000.0, 100_000.0, 500_000.0];

        let leaf_barrier = Barrier::new(4);
        let saw_saturated = AtomicBool::new(false);
        let saw_idle_at_root = AtomicBool::new(false);

        pool.execute_dag_with_config(
            5,
            &parents,
            &cptr,
            &ch,
            &weights,
            DagScheduleConfig {
                coarsen_threshold: 0.0,
                ..Default::default()
            },
            |u| {
                if u < 4 {
                    leaf_barrier.wait();
                    if !pool.has_idle_workers() {
                        saw_saturated.store(true, Ordering::Relaxed);
                    }
                    leaf_barrier.wait();
                } else {
                    // Wait briefly for the 3 sibling workers to enter idle state.
                    for _ in 0..10_000 {
                        if pool.has_idle_workers() {
                            saw_idle_at_root.store(true, Ordering::Relaxed);
                            break;
                        }
                        thread::yield_now();
                    }
                }
            },
        );

        assert!(
            saw_saturated.load(Ordering::Relaxed),
            "expected has_idle_workers() == false when all 4 workers are saturated"
        );
        assert!(
            saw_idle_at_root.load(Ordering::Relaxed),
            "expected has_idle_workers() == true at root when 3 workers are idle"
        );
    }

    #[test]
    fn test_12_panic_storm_dag_and_nested_recovery() {
        let pool = DagThreadPool::new(8);

        // 1. Panic inside a coarsened range batch.
        let n_star = 10_001usize;
        let mut sp = vec![(n_star - 1) as isize; n_star];
        sp[n_star - 1] = -1;
        let mut sw = vec![40.0f64; n_star];
        sw[n_star - 1] = 500_000.0;
        let (scptr, sch) = build_children_csr(&sp);

        let res = catch_unwind(AssertUnwindSafe(|| {
            pool.execute_dag(n_star, &sp, &scptr, &sch, &sw, |u| {
                if u == 4242 {
                    panic!("coarse range boom at 4242");
                }
            });
        }));
        let err = res.expect_err("expected panic propagation from coarse batch");
        let msg = err
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| err.downcast_ref::<String>().map(|s| s.as_str()))
            .unwrap_or("");
        assert!(msg.contains("coarse range boom at 4242"), "got {msg:?}");

        // 2. Multi-worker DAG panic storm (coarsened & uncoarsened).
        let (bp, bcptr, bch, bw) = make_postordered_binary_tree(10); // 1023 nodes
        let nb = bp.len();
        for round in 0..4 {
            let res = catch_unwind(AssertUnwindSafe(|| {
                pool.execute_dag_with_config(
                    nb,
                    &bp,
                    &bcptr,
                    &bch,
                    &bw,
                    DagScheduleConfig {
                        coarsen_threshold: if round % 2 == 0 {
                            DEFAULT_COARSEN_THRESHOLD
                        } else {
                            0.0
                        },
                        inline_preempt_ratio: 1.5,
                        ..Default::default()
                    },
                    |u| {
                        if u % 17 == 3 {
                            panic!("panic storm node {u}");
                        }
                    },
                );
            }));
            let err = res.expect_err("expected panic storm propagation");
            let msg = err
                .downcast_ref::<String>()
                .map(|s| s.as_str())
                .unwrap_or("");
            assert!(msg.contains("panic storm node"), "got {msg:?}");
        }

        // 3. Panic inside `parallel_for_nested` CAUGHT inside a DAG task: DAG completes cleanly!
        let completed_nodes = AtomicUsize::new(0);
        pool.execute_dag_with_config(
            nb,
            &bp,
            &bcptr,
            &bch,
            &bw,
            DagScheduleConfig {
                coarsen_threshold: 0.0,
                ..Default::default()
            },
            |u| {
                if u == 500 || u == nb - 1 {
                    let r = catch_unwind(AssertUnwindSafe(|| {
                        pool.parallel_for_nested(128, |i| {
                            if i == 77 {
                                panic!("caught nested boom at node {u}");
                            }
                        });
                    }));
                    assert!(r.is_err(), "expected caught nested panic at node {u}");
                }
                completed_nodes.fetch_add(1, Ordering::Relaxed);
            },
        );
        assert_eq!(completed_nodes.load(Ordering::Relaxed), nb);

        // 4. Uncaught panic inside `parallel_for_nested` inside `execute_dag` propagates to caller!
        let res_nested_uncaught = catch_unwind(AssertUnwindSafe(|| {
            pool.execute_dag_with_config(
                nb,
                &bp,
                &bcptr,
                &bch,
                &bw,
                DagScheduleConfig {
                    coarsen_threshold: 0.0,
                    ..Default::default()
                },
                |u| {
                    if u == 100 || u == 200 || u == 300 {
                        pool.parallel_for_nested(256, |i| {
                            if i == 123 {
                                panic!("uncaught nested boom at node {u}");
                            }
                        });
                    }
                },
            );
        }));
        let err = res_nested_uncaught.expect_err("expected uncaught nested panic to propagate");
        let msg = err
            .downcast_ref::<String>()
            .map(|s| s.as_str())
            .unwrap_or("");
        assert!(msg.contains("uncaught nested boom"), "got {msg:?}");

        // 5. Panic inside top-level `parallel_for` and `parallel_for_nested`.
        let res_pf = catch_unwind(AssertUnwindSafe(|| {
            pool.parallel_for(4096, |i| {
                if i == 1337 {
                    panic!("parallel_for boom 1337");
                }
            });
        }));
        assert!(res_pf.is_err());

        let res_pfn = catch_unwind(AssertUnwindSafe(|| {
            pool.parallel_for_nested(4096, |i| {
                if i == 2025 {
                    panic!("top-level parallel_for_nested boom");
                }
            });
        }));
        assert!(res_pfn.is_err());

        // 6. Pool must remain 100% healthy and reusable after all panic storms.
        for _ in 0..8 {
            let cnt = AtomicUsize::new(0);
            pool.execute_dag(nb, &bp, &bcptr, &bch, &bw, |u| {
                if u == nb - 1 {
                    let s = AtomicUsize::new(0);
                    pool.parallel_for_nested(100, |i| {
                        s.fetch_add(i, Ordering::Relaxed);
                    });
                    assert_eq!(s.load(Ordering::Relaxed), 99 * 100 / 2);
                }
                cnt.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(cnt.load(Ordering::Relaxed), nb);

            let sum = AtomicUsize::new(0);
            pool.parallel_for(500, |i| {
                sum.fetch_add(i, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 499 * 500 / 2);
        }
    }

    #[test]
    fn test_13_chase_lev_deque_fuzz_conservation() {
        const TOTAL_ITEMS: u32 = 100_000;
        let deque = Arc::new(WorkStealingDeque::new(256));
        let seen: Arc<Vec<AtomicU32>> =
            Arc::new((0..TOTAL_ITEMS).map(|_| AtomicU32::new(0)).collect());
        let produced_done = Arc::new(AtomicBool::new(false));
        let stolen_count = Arc::new(AtomicUsize::new(0));

        let mut thieves = Vec::new();
        for _ in 0..7 {
            let d = Arc::clone(&deque);
            let s = Arc::clone(&seen);
            let pd = Arc::clone(&produced_done);
            let sc = Arc::clone(&stolen_count);
            thieves.push(thread::spawn(move || {
                loop {
                    match d.steal() {
                        Steal::Success(v) => {
                            assert_eq!(
                                s[v as usize].fetch_add(1, Ordering::Relaxed),
                                0,
                                "duplicate item {v} stolen!"
                            );
                            sc.fetch_add(1, Ordering::Relaxed);
                        }
                        Steal::Retry => std::hint::spin_loop(),
                        Steal::Empty => {
                            if pd.load(Ordering::Acquire) && d.is_empty() {
                                break;
                            }
                            std::hint::spin_loop();
                        }
                    }
                }
            }));
        }

        let mut owned_popped = 0usize;
        for item in 0..TOTAL_ITEMS {
            while !deque.push(item) {
                if let Some(v) = deque.pop() {
                    assert_eq!(
                        seen[v as usize].fetch_add(1, Ordering::Relaxed),
                        0,
                        "duplicate item {v} popped!"
                    );
                    owned_popped += 1;
                } else {
                    std::hint::spin_loop();
                }
            }
            if item % 3 == 0
                && let Some(v) = deque.pop()
            {
                assert_eq!(
                    seen[v as usize].fetch_add(1, Ordering::Relaxed),
                    0,
                    "duplicate item {v} popped!"
                );
                owned_popped += 1;
            }
        }
        while let Some(v) = deque.pop() {
            assert_eq!(
                seen[v as usize].fetch_add(1, Ordering::Relaxed),
                0,
                "duplicate item {v} popped!"
            );
            owned_popped += 1;
        }
        produced_done.store(true, Ordering::Release);
        for t in thieves {
            t.join().unwrap();
        }
        assert_eq!(
            owned_popped + stolen_count.load(Ordering::Relaxed),
            TOTAL_ITEMS as usize
        );
        for i in 0..TOTAL_ITEMS as usize {
            assert_eq!(
                seen[i].load(Ordering::Relaxed),
                1,
                "item {i} lost or duplicated in Chase-Lev deque!"
            );
        }
    }

    #[test]
    fn test_14_concurrent_external_callers_and_fork_pid_guard() {
        let pool = Arc::new(DagThreadPool::new(8));
        let (parents, cptr, ch, w) = make_postordered_binary_tree(9); // 511 nodes
        let n = parents.len();
        let expected = sequential_dag_hash(&parents, &cptr, &ch);

        let mut handles = Vec::new();
        for _ in 0..4 {
            let p = Arc::clone(&pool);
            let parents = parents.clone();
            let cptr = cptr.clone();
            let ch = ch.clone();
            let w = w.clone();
            let exp = expected.clone();
            handles.push(thread::spawn(move || {
                for _ in 0..6 {
                    let slots = SharedSlots::new(0u64, n);
                    p.execute_dag(n, &parents, &cptr, &ch, &w, |u| {
                        if u == n - 1 {
                            let s = AtomicUsize::new(0);
                            p.parallel_for_nested(64, |i| {
                                s.fetch_add(i, Ordering::Relaxed);
                            });
                            assert_eq!(s.load(Ordering::Relaxed), 63 * 64 / 2);
                        }
                        let mut acc = (u as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(1);
                        for &c in &ch[cptr[u]..cptr[u + 1]] {
                            acc = acc.wrapping_add(unsafe { slots.read(c) }.rotate_left(7));
                        }
                        unsafe {
                            slots.write(u, acc);
                        }
                    });
                    assert_eq!(unsafe { slots.read(n - 1) }, exp[n - 1]);

                    let acc = AtomicUsize::new(0);
                    p.parallel_for(256, |i| {
                        acc.fetch_add(i, Ordering::Relaxed);
                    });
                    assert_eq!(acc.load(Ordering::Relaxed), 255 * 256 / 2);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        // Simulated post-`fork()` child PID mismatch: must fall back inline cleanly.
        let mut forked_pool = DagThreadPool::new(4);
        let real_pid = forked_pool.creator_pid;
        forked_pool.creator_pid = real_pid.wrapping_add(1);
        assert!(!forked_pool.can_use_workers());
        assert!(!forked_pool.has_idle_workers());
        let slots = SharedSlots::new(0u64, n);
        forked_pool.execute_dag(n, &parents, &cptr, &ch, &w, |u| {
            let mut acc = (u as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(1);
            for &c in &ch[cptr[u]..cptr[u + 1]] {
                acc = acc.wrapping_add(unsafe { slots.read(c) }.rotate_left(7));
            }
            unsafe {
                slots.write(u, acc);
            }
        });
        assert_eq!(unsafe { slots.read(n - 1) }, expected[n - 1]);
        let s = AtomicUsize::new(0);
        forked_pool.parallel_for_nested(128, |i| {
            s.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(s.load(Ordering::Relaxed), 127 * 128 / 2);
        // Restore real PID before drop so background worker threads join cleanly.
        forked_pool.creator_pid = real_pid;
    }

    #[test]
    fn test_15_top_down_cp_weight_coarsening() {
        // Mimic `multifrontal.rs` passing top-down `sym.cp_weight` where a large root front
        // (`1e8` FLOPs) sits above thousands of tiny leaf subtrees (`50..500` FLOPs each).
        // Without top-down detection, every leaf would inherit `cp_weight >= 1e8` and fail to
        // coarsen; with top-down detection, leaf subtrees collapse aggressively while keeping
        // exact bottom-up dependency ordering.
        let (parents, cptr, ch, _) = make_postordered_binary_tree(13); // 8,191 nodes
        let n = parents.len();
        let expected = sequential_dag_hash(&parents, &cptr, &ch);

        let mut own_flops = vec![120.0f64; n];
        own_flops[n - 1] = 1.0e8; // giant root front
        // Build top-down cp_weight exactly as `symbolic::assembly` does:
        let mut cp_weight = own_flops.clone();
        for s in (0..n).rev() {
            let p = parents[s];
            if p >= 0 {
                cp_weight[s] += cp_weight[p as usize];
            }
        }

        let pool = DagThreadPool::new(8);
        let slots = SharedSlots::new(0u64, n);
        let visits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();

        let st = pool.execute_dag_with_stats(
            n,
            &parents,
            &cptr,
            &ch,
            &cp_weight,
            DagScheduleConfig::default(),
            |u| {
                assert_eq!(visits[u].fetch_add(1, Ordering::Relaxed), 0);
                let mut acc = (u as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(1);
                for &c in &ch[cptr[u]..cptr[u + 1]] {
                    acc = acc.wrapping_add(unsafe { slots.read(c) }.rotate_left(7));
                }
                unsafe {
                    slots.write(u, acc);
                }
            },
        );

        assert!(
            st.num_tasks < n / 8,
            "expected top-down cp_weight tree ({n} nodes) to coarsen by >8x, got {} tasks",
            st.num_tasks
        );
        assert!(st.dfs_contiguous);
        assert_eq!(unsafe { slots.read(n - 1) }, expected[n - 1]);
        for u in 0..n {
            assert_eq!(visits[u].load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn test_16_execute_dag_with_threads_cap_and_panic_safety() {
        let (parents, cptr, ch, weights) = make_postordered_binary_tree(10); // 1023 nodes
        let n = parents.len();
        let expected = sequential_dag_hash(&parents, &cptr, &ch);
        let pool = DagThreadPool::new(8);

        for &cap in &[1usize, 2, 4, 8, 16] {
            let slots = SharedSlots::new(0u64, n);
            let visits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            let thread_ids = Mutex::new(HashSet::new());

            pool.execute_dag_with_threads(cap, n, &parents, &cptr, &ch, &weights, |u| {
                assert_eq!(visits[u].fetch_add(1, Ordering::Relaxed), 0);
                thread_ids.lock().unwrap().insert(thread::current().id());
                let mut acc = (u as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(1);
                for &c in &ch[cptr[u]..cptr[u + 1]] {
                    acc = acc.wrapping_add(unsafe { slots.read(c) }.rotate_left(7));
                }
                unsafe {
                    slots.write(u, acc);
                }
            });

            let used = thread_ids.lock().unwrap().len();
            assert!(
                used <= cap.min(8),
                "cap={cap} allowed {used} threads (exceeds limit)"
            );
            assert_eq!(unsafe { slots.read(n - 1) }, expected[n - 1]);
            for u in 0..n {
                assert_eq!(visits[u].load(Ordering::Relaxed), 1);
            }
        }

        // Panic recovery under worker cap, followed by full-pool reuse.
        let res = catch_unwind(AssertUnwindSafe(|| {
            pool.execute_dag_with_threads(2, n, &parents, &cptr, &ch, &weights, |u| {
                if u == 512 {
                    panic!("capped boom 512");
                }
            });
        }));
        assert!(res.is_err());

        let slots = SharedSlots::new(0u64, n);
        pool.execute_dag(n, &parents, &cptr, &ch, &weights, |u| {
            let mut acc = (u as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(1);
            for &c in &ch[cptr[u]..cptr[u + 1]] {
                acc = acc.wrapping_add(unsafe { slots.read(c) }.rotate_left(7));
            }
            unsafe {
                slots.write(u, acc);
            }
        });
        assert_eq!(unsafe { slots.read(n - 1) }, expected[n - 1]);
    }
}
