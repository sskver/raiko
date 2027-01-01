//! The part of the CUDA driver raiko needs, loaded at run time.

use std::cell::RefCell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr::{null, null_mut};
use std::rc::Rc;

use anyhow::{Context, Result, bail, ensure};
use libloading::Library;

type Handle = *mut c_void;

macro_rules! driver {
    ($($name:ident($($ty:ty),*);)*) => {
        #[allow(non_snake_case)]
        struct Driver { $($name: unsafe extern "C" fn($($ty),*) -> c_int,)* _lib: Library }
        impl Driver {
            fn load() -> Result<Self> {
                // SAFETY: the signatures are cuda.h's
                unsafe {
                    let lib = Library::new("libcuda.so.1").context("no CUDA driver")?;
                    Ok(Self { $($name: *lib.get(concat!(stringify!($name), "\0").as_bytes())?,)* _lib: lib })
                }
            }
        }
    };
}

driver! {
    cuInit(c_uint);
    cuDeviceGet(*mut c_int, c_int);
    cuDeviceGetName(*mut c_char, c_int, c_int);
    cuDevicePrimaryCtxRetain(*mut Handle, c_int);
    cuDevicePrimaryCtxRelease_v2(c_int);
    cuCtxSetCurrent(Handle);
    cuCtxSynchronize();
    cuMemAlloc_v2(*mut u64, usize);
    cuMemFree_v2(u64);
    cuMemGetInfo_v2(*mut usize, *mut usize);
    cuMemcpyHtoD_v2(u64, *const c_void, usize);
    cuMemsetD8_v2(u64, u8, usize);
    cuMemcpyDtoD_v2(u64, u64, usize);
    cuMemcpyDtoH_v2(*mut c_void, u64, usize);
    cuMemHostAlloc(*mut *mut c_void, usize, c_uint);
    cuMemFreeHost(*mut c_void);
    cuMemcpyHtoDAsync_v2(u64, *const c_void, usize, Handle);
    cuMemcpyDtoHAsync_v2(*mut c_void, u64, usize, Handle);
    cuMemcpyDtoDAsync_v2(u64, u64, usize, Handle);
    cuModuleLoadDataEx(*mut Handle, *const c_void, c_uint, *mut c_int, *mut *mut c_void);
    cuModuleUnload(Handle);
    cuModuleGetFunction(*mut Handle, Handle, *const c_char);
    cuFuncGetAttribute(*mut c_int, c_int, Handle);
    cuFuncSetAttribute(Handle, c_int, c_int);
    cuLaunchKernel(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void);
    cuStreamCreate(*mut Handle, c_uint);
    cuStreamDestroy_v2(Handle);
    cuStreamWaitEvent(Handle, Handle, c_uint);
    cuEventCreate(*mut Handle, c_uint);
    cuEventDestroy_v2(Handle);
    cuEventRecord(Handle, Handle);
    cuEventSynchronize(Handle);
    cuEventElapsedTime(*mut f32, Handle, Handle);
    cuModuleGetGlobal_v2(*mut u64, *mut usize, Handle, *const c_char);
    cuGetErrorName(c_int, *mut *const c_char);
}

impl Driver {
    fn check(&self, code: c_int, what: &str) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        let mut name = null();
        // SAFETY: the driver returns a static string
        unsafe {
            (self.cuGetErrorName)(code, &mut name);
            bail!("{what}: {}", if name.is_null() { "unknown error".into() } else { CStr::from_ptr(name).to_string_lossy() })
        }
    }
}

struct Context_ {
    driver: Driver,
    device: c_int,
    /// while somebody watches: the kernels launched, and an event after each
    watched: RefCell<Option<Vec<(String, Handle)>>>,
    /// while somebody records: the launches
    recorded: RefCell<Option<Vec<Launch>>>,
}

/// A launch to do again.
#[derive(Clone)]
pub struct Launch {
    pub name: String,
    raw: Handle,
    pub blocks: usize,
    pub block: (u32, u32),
    pub shared: usize,
    pub args: Vec<u64>,
}
impl Drop for Context_ {
    fn drop(&mut self) {
        // SAFETY: retained in Gpu::open
        unsafe { (self.driver.cuDevicePrimaryCtxRelease_v2)(self.device) };
    }
}

#[derive(Clone)]
pub struct Gpu(Rc<Context_>);

/// Device memory, freed when dropped.
pub struct Buffer {
    gpu: Gpu,
    /// of which it is a part, if it is one
    whole: Option<Rc<Buffer>>,
    pub ptr: u64,
    pub bytes: usize,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Place {
    /// pinned, so that the GPU copies it by itself
    Ram,
    Vram,
}

enum Memory {
    Ram(*mut u8),
    Vram(Buffer),
}

/// Memory to keep things in that the GPU does not need now. Freed when dropped, after the copies in flight.
pub struct Store {
    gpu: Gpu,
    memory: Memory,
    pub bytes: usize,
}

/// What any bits in memory are one of.
///
/// # Safety
/// No invalid values, and at most a page's alignment.
pub unsafe trait Number: Copy {}
// SAFETY: plain numbers
unsafe impl Number for f32 {}
// SAFETY: the same
unsafe impl Number for u32 {}
// SAFETY: the same
unsafe impl Number for u16 {}

/// A store on loan to the processor.
pub struct Filling<'a, T> {
    store: &'a Store,
    pub values: &'a mut [T],
}
/// Values on their way into a store.
pub struct Landing<'a, T> {
    at: *mut u8,
    n: usize,
    done: Event<'a>,
    _values: PhantomData<&'a mut [T]>,
}

struct Loaded {
    gpu: Gpu,
    raw: Handle,
    params: HashMap<String, Vec<Param>>,
}
/// A kernel's parameter, as its PTX declares it.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Param {
    Pointer,
    U32,
    Other,
}
pub struct Module(Rc<Loaded>);

pub struct Kernel {
    module: Rc<Loaded>,
    raw: Handle,
    name: String,
    params: Vec<Param>,
}

struct Event<'a>(&'a Gpu, Handle);

/// A second queue, for copies that go on while kernels run. Nothing in it waits for the kernels, nor they for it, but for a `Mark`.
/// `Gpu::sync` waits for both.
pub struct Side(Gpu, Handle);
/// A point in one queue that the other can wait for.
pub struct Mark(Gpu, Handle);

impl Gpu {
    pub fn open(index: i32) -> Result<Self> {
        let d = Driver::load()?;
        let (mut device, mut ctx) = (0, null_mut());
        // SAFETY: plain driver calls on locals
        unsafe {
            d.check((d.cuInit)(0), "cuInit")?;
            d.check((d.cuDeviceGet)(&mut device, index), "no such GPU")?;
            d.check((d.cuDevicePrimaryCtxRetain)(&mut ctx, device), "opening the GPU")?;
            d.check((d.cuCtxSetCurrent)(ctx), "opening the GPU")?;
        }
        Ok(Self(Rc::new(Context_ { driver: d, device, watched: RefCell::new(None), recorded: RefCell::new(None) })))
    }

    pub fn name(&self) -> Result<String> {
        let mut s = [0u8; 100];
        let d = &self.0.driver;
        // SAFETY: the driver writes at most the length it is given, with a zero at the end
        d.check(unsafe { (d.cuDeviceGetName)(s.as_mut_ptr().cast(), s.len() as c_int, self.0.device) }, "GPU name")?;
        Ok(CStr::from_bytes_until_nul(&s)?.to_string_lossy().into_owned())
    }

    pub fn alloc(&self, bytes: usize) -> Result<Buffer> {
        let d = &self.0.driver;
        let mut ptr = 0;
        // SAFETY: a plain allocation
        d.check(unsafe { (d.cuMemAlloc_v2)(&mut ptr, bytes) }, "allocating GPU memory")?;
        Ok(Buffer { gpu: self.clone(), whole: None, ptr, bytes })
    }

    pub fn store(&self, place: Place, bytes: usize) -> Result<Store> {
        let memory = match place {
            Place::Vram => Memory::Vram(self.alloc(bytes)?),
            Place::Ram => {
                let (d, mut at) = (&self.0.driver, null_mut());
                // SAFETY: a plain allocation
                d.check(unsafe { (d.cuMemHostAlloc)(&mut at, bytes, 0) }, "allocating pinned memory")?;
                Memory::Ram(at.cast())
            }
        };
        Ok(Store { gpu: self.clone(), memory, bytes })
    }

    pub fn zeros(&self, bytes: usize) -> Result<Buffer> {
        let b = self.alloc(bytes)?;
        b.clear()?;
        Ok(b)
    }

    pub fn upload<T: Copy>(&self, v: &[T]) -> Result<Buffer> {
        let b = self.alloc(size_of_val(v))?;
        b.write(0, v)?;
        Ok(b)
    }

    /// Compiles PTX. A block of 1024 threads only fits the GPU with `registers` at most 64 each.
    pub fn module(&self, ptx: &str, registers: Option<u32>) -> Result<Module> {
        let d = &self.0.driver;
        let (text, mut raw) = (CString::new(ptx)?, null_mut());
        const MAX_REGISTERS: c_int = 0;
        let (mut option, mut value) = (MAX_REGISTERS, registers.unwrap_or(0) as usize as *mut c_void);
        // SAFETY: zero-terminated PTX, and one option or none
        let r = unsafe { (d.cuModuleLoadDataEx)(&mut raw, text.as_ptr().cast(), registers.is_some() as c_uint, &mut option, &mut value) };
        d.check(r, "loading the kernels")?;
        Ok(Module(Rc::new(Loaded { gpu: self.clone(), raw, params: params(ptx) })))
    }

    pub fn sync(&self) -> Result<()> {
        let d = &self.0.driver;
        // SAFETY: no arguments
        d.check(unsafe { (d.cuCtxSynchronize)() }, "running the kernels")
    }

    /// While somebody watches: what the GPU has done since the last mark was this.
    fn mark(&self, name: impl FnOnce() -> String) -> Result<()> {
        if let Some(seen) = &mut *self.0.watched.borrow_mut() {
            let e = self.event()?;
            e.record()?;
            seen.push((name(), e.1));
            // `watch` frees it
            std::mem::forget(e);
        }
        Ok(())
    }
    /// A copy, with what the CPU did before it apart.
    fn copying(&self, name: &str, bytes: usize, copy: impl FnOnce() -> Result<()>) -> Result<()> {
        self.mark(|| "(the CPU, before a copy)".into())?;
        copy()?;
        self.mark(|| format!("({name} {})", if bytes < 1024 { format!("{bytes} bytes") } else { format!("{} KB", bytes / 1024) }))
    }

    /// Runs `f` and returns its kernels and copies in order, each with the ms from the end of the one before to its own end.
    /// Gaps count for the kernel after them.
    pub fn watch(&self, f: impl FnOnce() -> Result<()>) -> Result<Vec<(String, f32)>> {
        let start = self.event()?;
        start.record()?;
        *self.0.watched.borrow_mut() = Some(vec![]);
        let done = f();
        let seen = self.0.watched.borrow_mut().take().unwrap_or_default();
        // events from here on free themselves
        let seen: Vec<(String, Event)> = seen.into_iter().map(|(name, e)| (name, Event(self, e))).collect();
        done?;
        self.sync()?;
        let (d, mut last, mut times) = (&self.0.driver, &start, vec![]);
        for (name, e) in &seen {
            let mut ms = 0.0;
            // SAFETY: both are recorded and done
            d.check(unsafe { (d.cuEventElapsedTime)(&mut ms, last.1, e.1) }, "event")?;
            times.push((name.clone(), ms));
            last = e;
        }
        Ok(times)
    }

    /// Runs `f` and returns its launches.
    pub fn record(&self, f: impl FnOnce() -> Result<()>) -> Result<Vec<Launch>> {
        *self.0.recorded.borrow_mut() = Some(vec![]);
        let done = f();
        let launches = self.0.recorded.borrow_mut().take().unwrap_or_default();
        done.map(|_| launches)
    }
    /// Does a launch again.
    ///
    /// # Safety
    /// Its kernel and all buffers must still be there.
    pub unsafe fn again(&self, l: &Launch) -> Result<()> {
        let mut p: Vec<*mut c_void> = l.args.iter().map(|a| (a as *const u64).cast_mut().cast()).collect();
        let d = &self.0.driver;
        // SAFETY: the caller's promise, and `launch` has checked the parameters
        let r = unsafe {
            (d.cuLaunchKernel)(l.raw, l.blocks as c_uint, 1, 1, l.block.0, l.block.1, 1, l.shared as c_uint, null_mut(), p.as_mut_ptr(), null_mut())
        };
        d.check(r, "launching a kernel")?;
        self.mark(|| l.name.clone())
    }

    fn event(&self) -> Result<Event<'_>> {
        let (d, mut e) = (&self.0.driver, null_mut());
        // SAFETY: destroyed by Event's drop
        d.check(unsafe { (d.cuEventCreate)(&mut e, 0) }, "event")?;
        Ok(Event(self, e))
    }

    /// Bytes of its memory that nobody has.
    pub fn free(&self) -> Result<usize> {
        let (d, mut free, mut all) = (&self.0.driver, 0, 0);
        // SAFETY: two numbers to write to
        d.check(unsafe { (d.cuMemGetInfo_v2)(&mut free, &mut all) }, "asking for free memory")?;
        Ok(free)
    }
    pub fn side(&self) -> Result<Side> {
        // the kernels' queue is CUDA's oldest, which waits for all others unless they say so
        const NON_BLOCKING: c_uint = 1;
        let (d, mut s) = (&self.0.driver, null_mut());
        // SAFETY: destroyed by Side's drop
        d.check(unsafe { (d.cuStreamCreate)(&mut s, NON_BLOCKING) }, "a second queue")?;
        Ok(Side(self.clone(), s))
    }
    pub fn new_mark(&self) -> Result<Mark> {
        const NO_TIMES: c_uint = 2;
        let (d, mut e) = (&self.0.driver, null_mut());
        // SAFETY: destroyed by Mark's drop
        d.check(unsafe { (d.cuEventCreate)(&mut e, NO_TIMES) }, "event")?;
        Ok(Mark(self.clone(), e))
    }

    /// Milliseconds the GPU takes from the first to the last thing `f` launches.
    pub fn time(&self, f: impl FnOnce() -> Result<()>) -> Result<f32> {
        let (a, b) = (self.event()?, self.event()?);
        a.record()?;
        f()?;
        b.record()?;
        b.wait()?;
        let (d, mut ms) = (&self.0.driver, 0.0);
        // SAFETY: both are recorded and done
        d.check(unsafe { (d.cuEventElapsedTime)(&mut ms, a.1, b.1) }, "event")?;
        Ok(ms)
    }
}

impl Mark {
    fn queue(side: Option<&Side>) -> Handle {
        side.map_or(null_mut(), |s| s.1)
    }
    /// Passed once all that is in the queue now is done: the kernels' or the other one.
    pub fn set(&self, side: Option<&Side>) -> Result<()> {
        let d = &self.0.0.driver;
        // SAFETY: both are alive
        d.check(unsafe { (d.cuEventRecord)(self.1, Self::queue(side)) }, "event")
    }
    /// What comes into the queue from now on waits for where the mark was last set. If it never was, for nothing.
    pub fn hold(&self, side: Option<&Side>) -> Result<()> {
        let d = &self.0.0.driver;
        // SAFETY: both are alive
        d.check(unsafe { (d.cuStreamWaitEvent)(Self::queue(side), self.1, 0) }, "waiting for the other queue")
    }
}
impl Side {
    /// Copies from a store in RAM. Neither may change or go before that is done.
    pub fn load(&self, from: &Store, from_at: usize, to: &Buffer, to_at: usize, bytes: usize) -> Result<()> {
        from.fits(from_at, to, to_at, bytes)?;
        let (d, at) = (&self.0.0.driver, from.address().context("not in RAM")? + from_at as u64);
        // SAFETY: both ranges are inside their memory
        d.check(unsafe { (d.cuMemcpyHtoDAsync_v2)(to.ptr + to_at as u64, at as *const c_void, bytes, self.1) }, "copying ahead")
    }
}
impl Drop for Mark {
    fn drop(&mut self) {
        // SAFETY: made in Gpu::new_mark; the driver keeps what a queue still needs
        unsafe { (self.0.0.driver.cuEventDestroy_v2)(self.1) };
    }
}
impl Drop for Side {
    fn drop(&mut self) {
        // SAFETY: made in Gpu::side
        unsafe { (self.0.0.driver.cuStreamDestroy_v2)(self.1) };
    }
}

impl Event<'_> {
    /// Happens once everything launched before is done.
    fn record(&self) -> Result<()> {
        let d = &self.0.0.driver;
        // SAFETY: made in Gpu::event
        d.check(unsafe { (d.cuEventRecord)(self.1, null_mut()) }, "event")
    }
    fn wait(&self) -> Result<()> {
        let d = &self.0.0.driver;
        // SAFETY: as above
        d.check(unsafe { (d.cuEventSynchronize)(self.1) }, "running the kernels")
    }
}

/// Every kernel's parameters.
fn params(ptx: &str) -> HashMap<String, Vec<Param>> {
    let mut kernels = HashMap::new();
    for entry in ptx.split(".entry ").skip(1) {
        let Some((name, rest)) = entry.split_once('(') else { continue };
        let list = rest.split_once(')').map_or("", |(list, _)| list);
        let kind = |p: &str| match () {
            _ if p.contains(".ptr") => Param::Pointer,
            _ if p.contains(".u32") => Param::U32,
            _ => Param::Other,
        };
        let params = list.split(',').filter(|p| p.contains(".param")).map(kind).collect();
        kernels.insert(name.trim().to_string(), params);
    }
    kernels
}

impl Drop for Event<'_> {
    fn drop(&mut self) {
        // SAFETY: made in Gpu::time
        unsafe { (self.0.0.driver.cuEventDestroy_v2)(self.1) };
    }
}

impl Buffer {
    /// The memory lives as long as any part of it.
    pub fn part(whole: &Rc<Buffer>, at: usize, bytes: usize) -> Buffer {
        assert!(at + bytes <= whole.bytes, "a part of {bytes} bytes at {at}");
        Buffer { gpu: whole.gpu.clone(), whole: Some(whole.clone()), ptr: whole.ptr + at as u64, bytes }
    }
    pub fn write<T: Copy>(&self, at: usize, v: &[T]) -> Result<()> {
        let n = size_of_val(v);
        ensure!(at + n <= self.bytes, "writing past the end of a GPU buffer");
        let d = &self.gpu.0.driver;
        // SAFETY: in bounds, and the copy is done when the call returns
        self.gpu.copying("upload", n, || d.check(unsafe { (d.cuMemcpyHtoD_v2)(self.ptr + at as u64, v.as_ptr().cast(), n) }, "copying to the GPU"))
    }
    /// Copies the first `bytes` of another buffer.
    pub fn copy(&self, at: usize, from: &Buffer, bytes: usize) -> Result<()> {
        ensure!(at + bytes <= self.bytes && bytes <= from.bytes, "copy past the end of a GPU buffer");
        let d = &self.gpu.0.driver;
        // SAFETY: both ranges are inside their buffers
        self.gpu.copying("copy", bytes, || d.check(unsafe { (d.cuMemcpyDtoD_v2)(self.ptr + at as u64, from.ptr, bytes) }, "copying GPU memory"))
    }
    /// Copies `bytes` from place `start` of another buffer.
    pub fn copy_part(&self, at: usize, from: &Buffer, start: usize, bytes: usize) -> Result<()> {
        ensure!(at + bytes <= self.bytes && start + bytes <= from.bytes, "copy past the end of a GPU buffer");
        let d = &self.gpu.0.driver;
        // SAFETY: both ranges are inside their buffers
        self.gpu.copying("copy", bytes, || {
            d.check(unsafe { (d.cuMemcpyDtoD_v2)(self.ptr + at as u64, from.ptr + start as u64, bytes) }, "copying GPU memory")
        })
    }
    /// Copies `bytes` from further back in the buffer to its start.
    pub fn move_up(&self, from: usize, bytes: usize) -> Result<()> {
        ensure!(bytes <= from && from + bytes <= self.bytes, "moving more than fits before it");
        let d = &self.gpu.0.driver;
        // SAFETY: both ranges are inside, and apart
        d.check(unsafe { (d.cuMemcpyDtoD_v2)(self.ptr, self.ptr + from as u64, bytes) }, "copying GPU memory")
    }
    pub fn clear(&self) -> Result<()> {
        self.fill(0)
    }
    /// Every byte the same.
    pub fn fill(&self, byte: u8) -> Result<()> {
        let d = &self.gpu.0.driver;
        // SAFETY: the whole buffer and no more
        d.check(unsafe { (d.cuMemsetD8_v2)(self.ptr, byte, self.bytes) }, "filling GPU memory")
    }
    pub fn read_f32(&self, n: usize) -> Result<Vec<f32>> {
        ensure!(n * 4 <= self.bytes, "reading past the end of a GPU buffer");
        let mut v = vec![0f32; n];
        let d = &self.gpu.0.driver;
        // SAFETY: in bounds on both sides
        self.gpu.copying("read", n * 4, || d.check(unsafe { (d.cuMemcpyDtoH_v2)(v.as_mut_ptr().cast(), self.ptr, n * 4) }, "copying from the GPU"))?;
        Ok(v)
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        if self.whole.is_none() {
            // SAFETY: allocated in Gpu::alloc
            unsafe { (self.gpu.0.driver.cuMemFree_v2)(self.ptr) };
        }
    }
}

/// All copies go in order with the kernels: a pass that follows waits for them.
impl Store {
    /// Where it is, if in RAM. Kernels can read from there too.
    pub fn address(&self) -> Option<u64> {
        match &self.memory {
            Memory::Ram(at) => Some(*at as u64),
            Memory::Vram(_) => None,
        }
    }
    /// Where it is, in VRAM or in pinned RAM. Kernels can read from either.
    pub fn ptr(&self) -> u64 {
        match &self.memory {
            Memory::Ram(at) => *at as u64,
            Memory::Vram(b) => b.ptr,
        }
    }
    /// Writes host values into the store at byte offset `at`.
    pub fn write<T: Copy>(&self, at: usize, v: &[T]) -> Result<()> {
        let n = size_of_val(v);
        ensure!(at.checked_add(n).is_some_and(|end| end <= self.bytes), "writing past the end of a store");
        match &self.memory {
            Memory::Vram(b) => b.write(at, v),
            Memory::Ram(to) => {
                // SAFETY: `at + n <= self.bytes`, and `v` does not overlap the pinned allocation
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr().cast::<u8>(), to.add(at), n) };
                Ok(())
            }
        }
    }
    /// Copies a VRAM store into a new pinned-RAM store, waiting until the copy finishes so the old one can be dropped.
    pub fn to_ram(&self) -> Result<Store> {
        let Memory::Vram(b) = &self.memory else { bail!("store is already in RAM") };
        let ram = self.gpu.store(Place::Ram, self.bytes)?;
        ram.save(0, b, 0, self.bytes)?;
        self.gpu.sync()?;
        Ok(ram)
    }
    /// Starts copying from GPU memory. Sees what was launched before; later launches may overwrite the source safely.
    pub fn save(&self, at: usize, from: &Buffer, from_at: usize, bytes: usize) -> Result<()> {
        self.fits(at, from, from_at, bytes)?;
        let (d, from) = (&self.gpu.0.driver, from.ptr + from_at as u64);
        // SAFETY: both ranges are inside their memory, and ours is not freed before the copy is done
        let r = unsafe {
            match &self.memory {
                Memory::Ram(to) => (d.cuMemcpyDtoHAsync_v2)(to.add(at).cast(), from, bytes, null_mut()),
                Memory::Vram(to) => (d.cuMemcpyDtoDAsync_v2)(to.ptr + at as u64, from, bytes, null_mut()),
            }
        };
        d.check(r, "saving GPU memory")
    }
    /// Starts copying to GPU memory. Whatever is launched later sees it.
    pub fn load(&self, at: usize, to: &Buffer, to_at: usize, bytes: usize) -> Result<()> {
        self.fits(at, to, to_at, bytes)?;
        let (d, to) = (&self.gpu.0.driver, to.ptr + to_at as u64);
        // SAFETY: as in `save`
        let r = unsafe {
            match &self.memory {
                Memory::Ram(from) => (d.cuMemcpyHtoDAsync_v2)(to, from.add(at).cast(), bytes, null_mut()),
                Memory::Vram(from) => (d.cuMemcpyDtoDAsync_v2)(to, from.ptr + at as u64, bytes, null_mut()),
            }
        };
        d.check(r, "loading GPU memory")
    }
    /// Starts copying the first `n` values of a buffer here, for `Landing::wait` to show.
    pub fn start<T: Number>(&mut self, from: &Buffer, n: usize) -> Result<Landing<'_, T>> {
        self.save(0, from, 0, n * size_of::<T>())?;
        let done = self.gpu.event()?;
        done.record()?;
        Ok(Landing { at: self.ram()?, n, done, _values: PhantomData })
    }
    /// Room for `n` values that go to the GPU later. Waits until it has what was here before.
    pub fn fill<T: Number>(&mut self, n: usize) -> Result<Filling<'_, T>> {
        ensure!(n * size_of::<T>() <= self.bytes, "more than there is in a store");
        self.gpu.sync()?;
        // SAFETY: enough memory for them, from the start of a page on; any bits are a number; no copy is in flight, and
        // the store is borrowed until `load` takes the slice back
        let values = unsafe { std::slice::from_raw_parts_mut(self.ram()?.cast(), n) };
        Ok(Filling { store: self, values })
    }
    fn ram(&self) -> Result<*mut u8> {
        match self.memory {
            Memory::Ram(at) => Ok(at),
            Memory::Vram(_) => bail!("the processor cannot see a store in VRAM"),
        }
    }
    fn fits(&self, at: usize, buffer: &Buffer, buffer_at: usize, bytes: usize) -> Result<()> {
        let inside = |at: usize, size: usize| at.checked_add(bytes).is_some_and(|end| end <= size);
        ensure!(inside(at, self.bytes) && inside(buffer_at, buffer.bytes), "copy past the end of a store or a GPU buffer");
        Ok(())
    }
}
impl<T: Number> Filling<'_, T> {
    /// Starts copying them to the start of a buffer.
    pub fn load(self, to: &Buffer) -> Result<()> {
        self.store.load(0, to, 0, size_of_val(self.values))
    }
}
impl<'a, T: Number> Landing<'a, T> {
    /// Waits for the copy, and for nothing that was launched after it.
    pub fn wait(self) -> Result<&'a [T]> {
        self.done.wait()?;
        // SAFETY: `save` checked the size and has filled all of it, from the start of a page on; the store stays borrowed
        // for as long as the slice lives
        Ok(unsafe { std::slice::from_raw_parts(self.at.cast(), self.n) })
    }
}
impl Drop for Store {
    fn drop(&mut self) {
        // nothing sensible is left to do with an error here
        let _ = self.gpu.sync();
        if let Memory::Ram(at) = self.memory {
            // SAFETY: allocated in Gpu::store, and no copy uses it anymore
            unsafe { (self.gpu.0.driver.cuMemFreeHost)(at.cast()) };
        }
    }
}

impl Module {
    pub fn kernel(&self, name: &str) -> Result<Kernel> {
        let d = &self.0.gpu.0.driver;
        let (c, mut raw) = (CString::new(name)?, null_mut());
        // SAFETY: the kernel keeps the module loaded
        d.check(unsafe { (d.cuModuleGetFunction)(&mut raw, self.0.raw, c.as_ptr()) }, name)?;
        // a launch may ask for up to 96 KB of shared memory, twice the default limit
        const MAX_DYNAMIC_SHARED: c_int = 8;
        d.check(unsafe { (d.cuFuncSetAttribute)(raw, MAX_DYNAMIC_SHARED, 96 << 10) }, "kernel attribute")?;
        let params = self.0.params.get(name).with_context(|| format!("no parameters of {name} in the PTX"))?.clone();
        Ok(Kernel { module: self.0.clone(), raw, name: name.into(), params })
    }
}
impl Module {
    /// A static variable of the kernels, while the module is there. Nobody frees it.
    pub fn global(&self, name: &str) -> Result<std::mem::ManuallyDrop<Buffer>> {
        let (gpu, text) = (&self.0.gpu, CString::new(name)?);
        let (mut ptr, mut bytes) = (0, 0);
        // SAFETY: the module is loaded and the name ends with a zero
        gpu.0.driver.check(unsafe { (gpu.0.driver.cuModuleGetGlobal_v2)(&mut ptr, &mut bytes, self.0.raw, text.as_ptr()) }, name)?;
        Ok(std::mem::ManuallyDrop::new(Buffer { gpu: gpu.clone(), whole: None, ptr, bytes }))
    }
}
impl Drop for Loaded {
    fn drop(&mut self) {
        // SAFETY: loaded in Gpu::module
        unsafe { (self.gpu.0.driver.cuModuleUnload)(self.raw) };
    }
}

impl Kernel {
    /// (registers, stack bytes) a thread uses.
    pub fn cost(&self) -> Result<(i32, i32)> {
        let d = &self.module.gpu.0.driver;
        let get = |id| {
            let mut v = 0;
            // SAFETY: NUM_REGS is 4, LOCAL_SIZE_BYTES 3
            d.check(unsafe { (d.cuFuncGetAttribute)(&mut v, id, self.raw) }, "kernel attribute").map(|_| v)
        };
        Ok((get(4)?, get(3)?))
    }

    /// # Safety
    /// `args` must be the kernel's parameters in order, 8 bytes each or less, and every pointer good for what it does.
    pub unsafe fn launch(&self, blocks: usize, block: (u32, u32), shared: usize, args: &[u64]) -> Result<()> {
        // the driver would read past the end, or take a pointer for a number, and say nothing
        ensure!(args.len() == self.params.len(), "{} takes {} parameters, not {}", self.name, self.params.len(), args.len());
        for (i, (a, p)) in args.iter().zip(&self.params).enumerate() {
            let fine = match p {
                Param::Pointer => *a == 0 || *a > u32::MAX as u64,
                Param::U32 => *a <= u32::MAX as u64,
                Param::Other => true,
            };
            ensure!(fine, "parameter {i} of {} is a {p:?}, and {a:#x} is not", self.name);
        }
        if let Some(launches) = &mut *self.module.gpu.0.recorded.borrow_mut() {
            launches.push(Launch { name: self.name.clone(), raw: self.raw, blocks, block, shared, args: args.to_vec() });
        }
        let mut p: Vec<*mut c_void> = args.iter().map(|a| (a as *const u64).cast_mut().cast()).collect();
        // SAFETY: the caller's promise
        unsafe { self.launch_with((blocks, 1), block, shared, &mut p) }
    }

    /// # Safety
    /// As `launch`, with pointers to parameters of any size.
    pub unsafe fn launch_with(&self, blocks: (usize, usize), block: (u32, u32), shared: usize, args: &mut [*mut c_void]) -> Result<()> {
        let d = &self.module.gpu.0.driver;
        let ((bx, by), (x, y)) = (blocks, block);
        // SAFETY: the caller's promise; the driver copies the parameters before it returns
        let r = unsafe {
            (d.cuLaunchKernel)(
                self.raw, bx as c_uint, by as c_uint, 1, x, y, 1, shared as c_uint, null_mut(), args.as_mut_ptr(), null_mut(),
            )
        };
        d.check(r, "launching a kernel")?;
        self.module.gpu.mark(|| format!("{} in {}", self.name, bx * by))
    }

    /// Gives the launch as much of the L1 cache as shared memory as it can use.
    pub fn prefer_shared(&self) -> Result<()> {
        let d = &self.module.gpu.0.driver;
        // SAFETY: attribute 9 is the shared memory carveout, in percent
        d.check(unsafe { (d.cuFuncSetAttribute)(self.raw, 9, 100) }, "kernel attribute")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_parameters() {
        let ptx = ".visible .entry a(\n\t.param .u64 .ptr .align 1 a_0,\n\t.param .u32 a_1\n)\n{\n}\n.visible .entry b()\n{\n}";
        let p = params(ptx);
        assert_eq!(p["a"], [Param::Pointer, Param::U32]);
        assert!(p["b"].is_empty());
    }
}
