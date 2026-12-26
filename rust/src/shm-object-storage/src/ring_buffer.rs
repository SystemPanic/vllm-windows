// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Writer side of the POSIX shared-memory ring buffer.
//!
//! Rust port of `SingleWriterShmRingBuffer` (writer-only) from
//! `vllm/distributed/device_communicators/shm_object_storage.py`.
//!
//! On Unix the segment is a POSIX `shm_open` object. On Windows it is a named,
//! pagefile-backed file mapping, which is what Python's
//! `shared_memory.SharedMemory` uses there, so Python readers attach by the
//! same name on both platforms.

use std::collections::HashMap;
#[cfg(unix)]
use std::fs::File;
use std::sync::atomic::{AtomicI32, Ordering};

#[cfg(unix)]
use memmap2::MmapMut;
#[cfg(unix)]
use rustix::fs::Mode;
#[cfg(unix)]
use rustix::shm;

use crate::error::{Error, Result, bail_shm_storage_create};

/// The writable mapping of the whole segment.
#[cfg(unix)]
type ShmMap = MmapMut;
#[cfg(windows)]
type ShmMap = windows_shm::ShmMap;

const ID_NBYTES: usize = 4;
const SIZE_NBYTES: usize = 4;
/// 4 bytes for id, 4 bytes for buffer size.
pub const MD_SIZE: usize = ID_NBYTES + SIZE_NBYTES;
/// Size of the handle-signing secret stored at the start of the segment.
pub const AUTH_SECRET_BYTES: usize = 32;
/// Physical offset of the ring buffer chunks inside the segment; logical
/// addresses are unchanged, so every chunk lives at `DATA_OFFSET + logical`.
pub const DATA_OFFSET: usize = AUTH_SECRET_BYTES;
/// Exclusive monotonic id bound, so `2**31 - 1` is the max value.
const ID_MAX: u32 = 1 << 31;
/// Alignment of chunk positions within the data buffer.
const CHUNK_ALIGN: usize = 8;
const _: () =
    assert!(DATA_OFFSET.is_multiple_of(CHUNK_ALIGN) && MD_SIZE.is_multiple_of(CHUNK_ALIGN));

/// The ring buffer has no contiguous space for the chunk; free chunks with
/// [`SingleWriterShmRingBuffer::free_buf`] and retry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("not enough space in the data buffer, try freeing up space first")]
pub struct NotEnoughSpace;

/// Writer of a shared-memory ring buffer read by other processes.
///
/// Segment layout: `[32-byte handle-signing secret][chunks...]`, where each
/// chunk is `[4-byte monotonic_id][4-byte chunk_size][payload]` with
/// little-endian signed integers, as the Python readers decode them.
///
/// Chunks are allocated in FIFO order at increasing logical addresses; the
/// physical position is `logical % data_buffer_size`, and a chunk that does
/// not fit before the end starts the next lap. Allocation bookkeeping lives
/// only in this process: readers locate a chunk by the address in its handle
/// and check its `monotonic_id` to detect reuse after wraparound.
pub struct SingleWriterShmRingBuffer {
    /// Unlinks the segment's name when the writer drops, unless
    /// [`Self::unlink_name`] already did.
    #[cfg(unix)]
    unlink_guard: Option<ShmUnlinkGuard>,
    data_buffer_size: usize,
    map: ShmMap,
    /// monotonic_id -> start address.
    metadata: HashMap<u32, usize>,
    monotonic_id_end: u32,
    monotonic_id_start: u32,
    data_buffer_start: usize,
    data_buffer_end: usize,
}

impl SingleWriterShmRingBuffer {
    /// Create a new shared memory segment named `name` (without the leading
    /// slash), failing if the name is taken.
    ///
    /// Like Python's `shared_memory.SharedMemory(name, create=True)`, this
    /// uses `shm_open` on Unix and a named file mapping on Windows, so Python
    /// readers attach by the same name.
    pub fn create(data_buffer_size: usize, name: &str) -> Result<Self> {
        if data_buffer_size == 0 {
            bail_shm_storage_create!(name = name, "buffer size must be positive");
        }
        #[cfg(unix)]
        let (unlink_guard, map) = create_segment(data_buffer_size, name)?;
        #[cfg(windows)]
        let map = create_segment(data_buffer_size, name)?;

        let mut buffer = Self {
            #[cfg(unix)]
            unlink_guard: Some(unlink_guard),
            data_buffer_size,
            map,
            metadata: HashMap::new(),
            monotonic_id_end: 0,
            monotonic_id_start: 0,
            data_buffer_start: 0,
            data_buffer_end: 0,
        };
        buffer.init_auth_secret();
        tracing::debug!(name, data_buffer_size, "created new shared memory buffer");
        Ok(buffer)
    }

    /// Remove the segment's name while keeping this mapping.
    ///
    /// Call once every reader has opened the segment. From then on a crash of
    /// any process cannot leak it: the kernel frees the memory when the last
    /// mapping goes away. No process can open the segment by name afterwards.
    ///
    /// On Windows this does nothing: a file mapping's name cannot be removed
    /// while handles to it are open, and the kernel already frees the mapping
    /// (and its name) once the last handle or view closes, including when a
    /// process crashes, so nothing can leak.
    pub fn unlink_name(&mut self) {
        #[cfg(unix)]
        self.unlink_guard.take();
    }
}

/// Create and map the POSIX shm segment: the secret region plus
/// `data_buffer_size` bytes of chunks.
#[cfg(unix)]
fn create_segment(data_buffer_size: usize, name: &str) -> Result<(ShmUnlinkGuard, ShmMap)> {
    let shm_name = format!("/{name}");

    // Fail without unlinking when the name is taken: the existing segment
    // belongs to another writer.
    let fd = match shm::open(
        &shm_name,
        shm::OFlags::CREATE | shm::OFlags::EXCL | shm::OFlags::RDWR,
        Mode::RUSR | Mode::WUSR,
    ) {
        Ok(fd) => fd,
        Err(error) => {
            bail_shm_storage_create!(name = name, "{}", std::io::Error::from(error))
        }
    };
    // From here on, the segment is ours: unlink it on failure or drop.
    let unlink_guard = ShmUnlinkGuard(shm_name);

    let file = File::from(fd);
    let map = match file
        .set_len((data_buffer_size + DATA_OFFSET) as u64)
        // SAFETY: other processes only modify the 4-byte reader counts of
        // chunks whose handles were handed out. The writer reads those only
        // atomically through raw pointers (see `reader_count`), never
        // through slices, and every other byte is written only by this
        // process.
        .and_then(|()| unsafe { MmapMut::map_mut(&file) })
    {
        Ok(map) => map,
        Err(error) => bail_shm_storage_create!(name = name, "{error}"),
    };
    Ok((unlink_guard, map))
}

/// Create and map the named file mapping: the secret region plus
/// `data_buffer_size` bytes of chunks.
#[cfg(windows)]
fn create_segment(data_buffer_size: usize, name: &str) -> Result<ShmMap> {
    let Some(len) = data_buffer_size.checked_add(DATA_OFFSET) else {
        bail_shm_storage_create!(name = name, "buffer size overflows");
    };
    // Fails without touching the existing mapping when the name is taken: it
    // belongs to another writer.
    match windows_shm::ShmMap::create(name, len) {
        Ok(map) => Ok(map),
        Err(error) => bail_shm_storage_create!(name = name, "{error}"),
    }
}

impl SingleWriterShmRingBuffer {
    /// Write the random handle-signing secret at the start of the segment.
    fn init_auth_secret(&mut self) {
        let secret: [u8; AUTH_SECRET_BYTES] = rand::random();
        self.map[..AUTH_SECRET_BYTES].copy_from_slice(&secret);
    }

    /// Return the current handle-signing secret.
    pub fn auth_secret(&self) -> [u8; AUTH_SECRET_BYTES] {
        self.map[..AUTH_SECRET_BYTES].try_into().expect("secret region is 32 bytes")
    }

    /// Clear the ring buffer.
    pub fn clear(&mut self) {
        self.metadata.clear();
        // Keep IDs increasing so handles issued before the clear (e.g. for
        // requests still draining) fail the ID check once their chunk is
        // reused, instead of resolving to a different object.
        self.monotonic_id_start = self.monotonic_id_end;
        self.data_buffer_start = 0;
        self.data_buffer_end = 0;
    }

    /// Allocate a buffer of `MD_SIZE` + `size` bytes in the shared memory.
    /// Memory layout:
    /// `[4-byte monotonic_id][4-byte size][buffer data...]`
    ///
    /// Returns the logical start address and the assigned monotonic id.
    pub fn allocate_buf(
        &mut self,
        size: usize,
    ) -> std::result::Result<(usize, u32), NotEnoughSpace> {
        assert!(size > 0, "size must be greater than 0");
        let size = size + MD_SIZE; // add metadata size to the buffer size
        let lap_start = self.data_buffer_end - self.data_buffer_end % self.data_buffer_size;
        // Start each chunk at an aligned position so its reader count can be
        // loaded atomically. Readers locate chunks by handle address and slice
        // them by the header size, so the padding is invisible to them.
        let position = (self.data_buffer_end % self.data_buffer_size).next_multiple_of(CHUNK_ALIGN);
        // reset to beginning if the buffer does not have enough contiguous space
        let buffer_end_reset = if position + size > self.data_buffer_size {
            lap_start + self.data_buffer_size
        } else {
            // no reset needed
            lap_start + position
        };

        // check if we have enough space in the data buffer
        // i.e. if the new end (self.data_buffer_end + size)
        // exceeds the start of the data buffer
        let occupied_size_new = buffer_end_reset + size - self.data_buffer_start;
        if occupied_size_new > self.data_buffer_size {
            return Err(NotEnoughSpace);
        }
        self.data_buffer_end = buffer_end_reset;

        // first 4 bytes as the monotonic id, next 4 bytes as the size
        let offset = self.chunk_offset(self.data_buffer_end);
        // `monotonic_id_end < ID_MAX` and the object storage bounds `size`, so
        // both fit the signed header fields readers decode.
        self.write_i32(offset, self.monotonic_id_end as i32);
        self.write_i32(
            offset + ID_NBYTES,
            i32::try_from(size).expect("chunk size fits i32"),
        );

        // record metadata
        self.metadata.insert(self.monotonic_id_end, self.data_buffer_end);
        // update buffer and monotonic id indices
        let current_buffer_end = self.data_buffer_end;
        let current_id_end = self.monotonic_id_end;
        self.data_buffer_end += size;
        self.monotonic_id_end = (self.monotonic_id_end + 1) % ID_MAX;
        Ok((current_buffer_end, current_id_end))
    }

    /// Read the `[4-byte monotonic_id][4-byte size]` chunk header at the
    /// logical `address`.
    pub fn chunk_header(&self, address: usize) -> (u32, usize) {
        let offset = self.chunk_offset(address);
        let id = self.read_i32(offset) as u32;
        let size = self.read_i32(offset + ID_NBYTES) as usize;
        (id, size)
    }

    /// Read the reader reference count stored in the first 4 bytes of the
    /// chunk payload at the logical `address`.
    ///
    /// Readers in other processes update this field concurrently, so it is
    /// loaded atomically.
    pub fn reader_count(&self, address: usize) -> i32 {
        let offset = self.chunk_offset(address) + MD_SIZE;
        assert!(
            offset + 4 <= self.segment_size(),
            "reader count out of bounds"
        );
        // SAFETY: in bounds per the assert, and 4-byte aligned because the
        // mapping is page-aligned while `DATA_OFFSET`, `MD_SIZE`, and chunk
        // positions are multiples of `CHUNK_ALIGN` (see `allocate_buf`).
        let count = unsafe { AtomicI32::from_ptr(self.map.as_ptr().add(offset).cast_mut().cast()) };
        i32::from_le(count.load(Ordering::Acquire))
    }

    /// Write `data` at `payload_offset` bytes into the payload of the chunk at
    /// the logical `address`.
    pub fn write_payload(&mut self, address: usize, payload_offset: usize, data: &[u8]) {
        let result = self.write_payload_with(address, payload_offset, data.len(), |buf| {
            buf.copy_from_slice(data);
            Ok::<(), std::convert::Infallible>(())
        });
        let Ok(()) = result;
    }

    /// Write `len` payload bytes at `payload_offset` through `write`, which
    /// receives the mutable chunk slice, instead of copying a pre-built
    /// buffer.
    pub fn write_payload_with<E>(
        &mut self,
        address: usize,
        payload_offset: usize,
        len: usize,
        write: impl FnOnce(&mut [u8]) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        let offset = self.chunk_offset(address) + MD_SIZE + payload_offset;
        assert!(
            offset + len <= self.segment_size(),
            "payload write out of bounds"
        );
        write(&mut self.map[offset..offset + len])
    }

    /// Free buffers in FIFO order while `is_free_fn` accepts them, reclaiming
    /// at most `nbytes` worth of chunks.
    ///
    /// Freeing only updates this process's bookkeeping; shared memory is not
    /// touched.
    ///
    /// If freed memory spreads across the end and start of the ring buffer,
    /// the actual freed memory will be in two segments. In this case there
    /// still might not be a contiguous space of `nbytes` available.
    ///
    /// Unlike the Python original, which hands the whole payload view to
    /// `is_free_fn`, the callback receives the monotonic id and the chunk's
    /// reader reference count, which is all the writer's free check needs.
    ///
    /// Returns the monotonic ids of the freed chunks.
    pub fn free_buf(
        &mut self,
        is_free_fn: impl Fn(u32, i32) -> bool,
        nbytes: Option<usize>,
    ) -> Vec<u32> {
        // if nbytes is None, free up the maximum size of the ring buffer
        let nbytes = nbytes.unwrap_or(self.data_buffer_size);
        let mut freed_bytes = 0;
        let mut freed_ids = Vec::new();
        while let Some(&address) = self.metadata.get(&self.monotonic_id_start) {
            if freed_bytes >= nbytes {
                break;
            }
            let (_, size) = self.chunk_header(address);
            if !is_free_fn(self.monotonic_id_start, self.reader_count(address)) {
                // there are still readers, we cannot free the buffer
                break;
            }
            // check passed, we can free the buffer
            self.metadata.remove(&self.monotonic_id_start);
            self.monotonic_id_start = (self.monotonic_id_start + 1) % ID_MAX;
            if let Some(&next_address) = self.metadata.get(&self.monotonic_id_start) {
                // pointing to the start addr of next allocation
                self.data_buffer_start += (next_address + self.data_buffer_size
                    - self.data_buffer_start)
                    % self.data_buffer_size;
            } else {
                // no remaining allocation, reset to zero
                self.data_buffer_start = 0;
                self.data_buffer_end = 0;
            }
            freed_bytes += size;
            freed_ids.push(self.monotonic_id_start.wrapping_sub(1) % ID_MAX);
        }

        tracing::debug!(
            freed_bytes,
            monotonic_id_start = self.monotonic_id_start,
            monotonic_id_end = self.monotonic_id_end,
            "freed space in the ring buffer",
        );

        // buffer wrap around
        if self.data_buffer_start >= self.data_buffer_size {
            self.data_buffer_start -= self.data_buffer_size;
            self.data_buffer_end -= self.data_buffer_size;
        }

        freed_ids
    }

    fn chunk_offset(&self, address: usize) -> usize {
        DATA_OFFSET + address % self.data_buffer_size
    }

    /// Total mapped size: the 32-byte secret region plus the data buffer.
    fn segment_size(&self) -> usize {
        DATA_OFFSET + self.data_buffer_size
    }

    fn write_i32(&mut self, offset: usize, value: i32) {
        self.map[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn read_i32(&self, offset: usize) -> i32 {
        i32::from_le_bytes(self.map[offset..offset + 4].try_into().expect("4-byte read"))
    }
}

/// Unlinks the POSIX shm object it names on drop. Existing mappings stay
/// valid; the memory is released once the last process unmaps it.
#[cfg(unix)]
struct ShmUnlinkGuard(String);

#[cfg(unix)]
impl Drop for ShmUnlinkGuard {
    fn drop(&mut self) {
        let _ = shm::unlink(&self.0);
    }
}

/// Named, pagefile-backed file mappings, as Python's
/// `shared_memory.SharedMemory` creates them on Windows.
#[cfg(windows)]
mod windows_shm {
    use std::ffi::c_void;
    use std::io;
    use std::ops::{Deref, DerefMut};
    use std::ptr;

    type Handle = *mut c_void;

    const INVALID_HANDLE_VALUE: Handle = -1isize as Handle;
    const PAGE_READWRITE: u32 = 0x04;
    const FILE_MAP_WRITE: u32 = 0x0002;
    pub(super) const FILE_MAP_READ: u32 = 0x0004;
    const ERROR_ALREADY_EXISTS: i32 = 183;

    // Declared here rather than through `windows-sys` so the crate needs no
    // Windows-only dependency. These signatures are stable Win32 ABI.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            file: Handle,
            attributes: *const c_void,
            protect: u32,
            maximum_size_high: u32,
            maximum_size_low: u32,
            name: *const u16,
        ) -> Handle;
        #[cfg(test)]
        pub(super) fn OpenFileMappingW(
            desired_access: u32,
            inherit_handle: i32,
            name: *const u16,
        ) -> Handle;
        fn MapViewOfFile(
            mapping: Handle,
            desired_access: u32,
            offset_high: u32,
            offset_low: u32,
            bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(base_address: *const c_void) -> i32;
        pub(super) fn CloseHandle(handle: Handle) -> i32;
        fn SetLastError(code: u32);
    }

    /// Encode `name` as a NUL-terminated UTF-16 kernel object name.
    pub(super) fn wide_name(name: &str) -> io::Result<Vec<u16>> {
        if name.contains('\0') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "shared memory name contains a NUL byte",
            ));
        }
        Ok(name.encode_utf16().chain(std::iter::once(0)).collect())
    }

    /// A read-write view of a named file mapping. Dropping it unmaps the view
    /// and closes the handle; the kernel frees the mapping and its name once
    /// no process holds a handle or view.
    pub struct ShmMap {
        handle: Handle,
        ptr: *mut u8,
        len: usize,
    }

    // SAFETY: the view is plain memory owned by this value, like
    // `memmap2::MmapMut`, which is `Send` and `Sync`.
    unsafe impl Send for ShmMap {}
    unsafe impl Sync for ShmMap {}

    impl ShmMap {
        /// Create a new zero-filled mapping of `len` bytes named `name`,
        /// failing with `ErrorKind::AlreadyExists` if the name is taken.
        ///
        /// Uses the name as is, like Python, so it lives in the session's
        /// `Local\` namespace.
        pub fn create(name: &str, len: usize) -> io::Result<Self> {
            let wide = wide_name(name)?;
            let size = len as u64;
            // SAFETY: plain Win32 calls with a NUL-terminated name. A new
            // mapping does not reliably clear the thread's last error, so
            // clear it first to detect ERROR_ALREADY_EXISTS.
            let handle = unsafe {
                SetLastError(0);
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    ptr::null(),
                    PAGE_READWRITE,
                    (size >> 32) as u32,
                    size as u32,
                    wide.as_ptr(),
                )
            };
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }
            let error = io::Error::last_os_error();
            if error.raw_os_error() == Some(ERROR_ALREADY_EXISTS) {
                // The handle refers to another writer's mapping: leave it be.
                // SAFETY: `handle` is a valid handle that we own.
                unsafe { CloseHandle(handle) };
                return Err(error);
            }

            // SAFETY: `handle` is a valid mapping of at least `len` bytes.
            // Other processes only modify the 4-byte reader counts of chunks
            // whose handles were handed out; see the SAFETY note on the Unix
            // `create_segment`.
            let ptr = unsafe { MapViewOfFile(handle, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, len) };
            if ptr.is_null() {
                let error = io::Error::last_os_error();
                // SAFETY: `handle` is a valid handle that we own.
                unsafe { CloseHandle(handle) };
                return Err(error);
            }
            Ok(Self {
                handle,
                ptr: ptr.cast(),
                len,
            })
        }
    }

    impl Deref for ShmMap {
        type Target = [u8];

        fn deref(&self) -> &[u8] {
            // SAFETY: the view is `len` mapped bytes, alive until drop.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    impl DerefMut for ShmMap {
        fn deref_mut(&mut self) -> &mut [u8] {
            // SAFETY: the view is `len` mapped, writable bytes, alive until
            // drop, and `&mut self` makes this the only slice of it.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    impl Drop for ShmMap {
        fn drop(&mut self) {
            // SAFETY: both were created in `create` and are released once.
            unsafe {
                UnmapViewOfFile(self.ptr.cast());
                CloseHandle(self.handle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn unique_name() -> String {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        format!("vllm-mm-shm-test-ring-{}-{id}", std::process::id())
    }

    fn create_buffer(size: usize) -> SingleWriterShmRingBuffer {
        SingleWriterShmRingBuffer::create(size, &unique_name()).expect("create ring buffer")
    }

    #[cfg(unix)]
    #[test]
    fn create_fails_when_name_exists_and_keeps_the_existing_segment() {
        let name = unique_name();
        let _buffer = SingleWriterShmRingBuffer::create(1024, &name).unwrap();
        let result = SingleWriterShmRingBuffer::create(1024, &name);
        let error = match result {
            Ok(_) => panic!("creating an existing segment must fail"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("File exists"), "{error}");
        assert!(
            std::path::Path::new(&format!("/dev/shm/{name}")).exists(),
            "a failed create must not unlink the existing segment"
        );
    }

    #[cfg(unix)]
    #[test]
    fn create_failure_after_open_unlinks_the_new_segment() {
        let name = unique_name();
        // The segment size does not fit `off_t`, so resizing fails after the
        // segment was created.
        let result = SingleWriterShmRingBuffer::create(usize::MAX / 2, &name);
        assert!(result.is_err());
        assert!(!std::path::Path::new(&format!("/dev/shm/{name}")).exists());
    }

    #[cfg(unix)]
    #[test]
    fn drop_unlinks_the_segment() {
        let name = unique_name();
        let buffer = SingleWriterShmRingBuffer::create(1024, &name).unwrap();
        let path = format!("/dev/shm/{name}");
        assert!(std::path::Path::new(&path).exists());
        drop(buffer);
        assert!(!std::path::Path::new(&path).exists());
    }

    #[cfg(unix)]
    fn shm_name_exists(name: &str) -> bool {
        shm::open(format!("/{name}"), shm::OFlags::RDONLY, Mode::empty()).is_ok()
    }

    #[cfg(unix)]
    #[test]
    fn unlink_name_removes_the_name_and_keeps_the_mapping() {
        let name = unique_name();
        let mut buffer = SingleWriterShmRingBuffer::create(1024, &name).unwrap();
        assert!(shm_name_exists(&name));

        buffer.unlink_name();
        assert!(!shm_name_exists(&name));
        let (address, id) = buffer.allocate_buf(16).unwrap();
        assert_eq!(buffer.chunk_header(address).0, id);

        buffer.unlink_name();
        drop(buffer);
        assert!(!shm_name_exists(&name));
    }

    #[cfg(windows)]
    fn shm_name_exists(name: &str) -> bool {
        let wide = windows_shm::wide_name(name).unwrap();
        // SAFETY: plain Win32 calls with a NUL-terminated name.
        unsafe {
            let handle =
                windows_shm::OpenFileMappingW(windows_shm::FILE_MAP_READ, 0, wide.as_ptr());
            if handle.is_null() {
                return false;
            }
            windows_shm::CloseHandle(handle);
        }
        true
    }

    #[cfg(windows)]
    #[test]
    fn create_fails_when_name_exists_and_keeps_the_existing_segment() {
        let name = unique_name();
        let _buffer = SingleWriterShmRingBuffer::create(1024, &name).unwrap();
        let result = SingleWriterShmRingBuffer::create(1024, &name);
        let error = match result {
            Ok(_) => panic!("creating an existing segment must fail"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("already exists"), "{error}");
        assert!(
            shm_name_exists(&name),
            "a failed create must not close the existing segment"
        );
    }

    #[cfg(windows)]
    #[test]
    fn create_failure_leaves_no_segment() {
        let name = unique_name();
        // The pagefile cannot back a mapping this large.
        let result = SingleWriterShmRingBuffer::create(usize::MAX / 2, &name);
        assert!(result.is_err());
        assert!(!shm_name_exists(&name));
    }

    #[cfg(windows)]
    #[test]
    fn drop_releases_the_segment() {
        let name = unique_name();
        let buffer = SingleWriterShmRingBuffer::create(1024, &name).unwrap();
        assert!(shm_name_exists(&name));
        drop(buffer);
        assert!(!shm_name_exists(&name));
    }

    #[cfg(windows)]
    #[test]
    fn unlink_name_keeps_the_mapping_and_drop_releases_the_name() {
        let name = unique_name();
        let mut buffer = SingleWriterShmRingBuffer::create(1024, &name).unwrap();

        // Windows cannot remove the name of an open mapping, so it stays
        // until the last handle closes.
        buffer.unlink_name();
        assert!(shm_name_exists(&name));
        let (address, id) = buffer.allocate_buf(16).unwrap();
        assert_eq!(buffer.chunk_header(address).0, id);

        drop(buffer);
        assert!(!shm_name_exists(&name));
    }

    #[test]
    fn linear_allocation_records_metadata_and_header() {
        // Scenario 1: Simple Linear Allocation
        let mut buffer = create_buffer(100);

        let (address, id) = buffer.allocate_buf(20).unwrap();
        assert_eq!((address, id), (0, 0));
        assert_eq!(buffer.chunk_header(address), (0, 28));

        // The next chunk starts at the aligned position after 28.
        let (address, id) = buffer.allocate_buf(30).unwrap();
        assert_eq!((address, id), (32, 1));
        assert_eq!(buffer.chunk_header(address), (1, 38));
    }

    #[test]
    fn free_buf_advances_start_and_resets_when_empty() {
        // Scenario 2: Memory Reclamation
        let mut buffer = create_buffer(100);
        buffer.allocate_buf(20).unwrap();
        buffer.allocate_buf(30).unwrap();

        // Free only the first chunk; freeing stops at the first chunk that
        // still has readers.
        let freed = buffer.free_buf(|id, _| id == 0, None);
        assert_eq!(freed, vec![0]);
        assert_eq!(buffer.monotonic_id_start, 1);
        assert_eq!(buffer.data_buffer_start, 32);

        let freed = buffer.free_buf(|_, _| true, None);
        assert_eq!(freed, vec![1]);
        assert_eq!(buffer.data_buffer_start, 0);
        assert_eq!(buffer.data_buffer_end, 0);
    }

    #[test]
    fn allocation_wraps_around_after_reclamation() {
        // Scenario 3: Wraparound Allocation
        let mut buffer = create_buffer(100);
        buffer.allocate_buf(20).unwrap();
        buffer.allocate_buf(30).unwrap();
        buffer.free_buf(|_, _| true, None);

        // 48 bytes do not fit after the freed tail, so allocation wraps.
        let (address, id) = buffer.allocate_buf(40).unwrap();
        assert_eq!((address, id), (0, 2));
        assert_eq!(buffer.chunk_header(address), (2, 48));
    }

    #[test]
    fn allocation_fails_when_buffer_is_full() {
        // Scenario 4: Error Handling - Out of Space
        let mut buffer = create_buffer(100);
        buffer.allocate_buf(20).unwrap();
        buffer.allocate_buf(30).unwrap();
        buffer.free_buf(|id, _| id == 0, None);

        // Aligned end 72: occupied_size_new = 72 + 28 - 32 = 68 fits.
        let (address, _) = buffer.allocate_buf(20).unwrap();
        assert_eq!(address, 72);
        // Next chunk wraps to offset 100: 100 + 28 - 32 = 96 fits.
        let (address, _) = buffer.allocate_buf(20).unwrap();
        assert_eq!(address, 100);
        // No space left at all.
        assert_eq!(buffer.allocate_buf(1), Err(NotEnoughSpace));
    }

    #[test]
    fn chunks_stay_aligned_across_wraparound() {
        // A buffer size that is not a multiple of the alignment, so the second
        // lap starts at an unaligned logical address (101).
        let mut buffer = create_buffer(101);
        let mut wrapped = false;
        for _ in 0..8 {
            // 21-byte chunks; when full, free only the oldest one so live
            // chunks force a genuine wraparound instead of a reset to zero.
            let (address, _) = buffer
                .allocate_buf(13)
                .or_else(|_| {
                    buffer.free_buf(|_, _| true, Some(1));
                    buffer.allocate_buf(13)
                })
                .unwrap();
            assert_eq!(address % 101 % CHUNK_ALIGN, 0, "chunk at {address}");
            wrapped |= address >= 101;
        }
        assert!(wrapped, "the sequence must wrap");
    }

    #[test]
    fn free_buf_respects_nbytes_budget() {
        let mut buffer = create_buffer(256);
        buffer.allocate_buf(20).unwrap(); // chunk size 28
        buffer.allocate_buf(20).unwrap();
        buffer.allocate_buf(20).unwrap();

        // Budget below one chunk still frees the first chunk (Python frees
        // while freed_bytes < nbytes, checking before freeing).
        let freed = buffer.free_buf(|_, _| true, Some(10));
        assert_eq!(freed, vec![0]);
    }

    #[test]
    fn free_buf_skips_live_chunks_in_fifo_order() {
        let mut buffer = create_buffer(256);
        buffer.allocate_buf(20).unwrap();
        buffer.allocate_buf(20).unwrap();
        buffer.allocate_buf(20).unwrap();

        // Chunk 0 is still referenced: nothing is freed even though chunk 1
        // would be free.
        let freed = buffer.free_buf(|id, _| id == 1, None);
        assert!(freed.is_empty());
        assert_eq!(buffer.monotonic_id_start, 0);
    }

    #[test]
    fn reader_count_is_read_from_payload_start() {
        let mut buffer = create_buffer(256);
        let (address, _) = buffer.allocate_buf(20).unwrap();
        buffer.write_payload(address, 0, &7_i32.to_le_bytes());
        assert_eq!(buffer.reader_count(address), 7);
    }

    #[test]
    fn clear_keeps_ids_increasing() {
        let mut buffer = create_buffer(100);
        buffer.allocate_buf(20).unwrap();
        buffer.clear();

        // Addresses restart at zero, but IDs keep increasing so handles
        // issued before the clear fail the ID check once their chunk is
        // reused, instead of resolving to a different object.
        let (address, id) = buffer.allocate_buf(20).unwrap();
        assert_eq!((address, id), (0, 1));
    }

    #[test]
    fn segment_starts_with_a_random_auth_secret() {
        let buffer = create_buffer(100);
        let secret = buffer.auth_secret();
        assert_ne!(secret, [0u8; AUTH_SECRET_BYTES]);
        assert_ne!(secret, create_buffer(100).auth_secret());
    }

    #[test]
    fn chunk_writes_never_touch_the_secret_region() {
        let mut buffer = create_buffer(100);
        let secret = buffer.auth_secret();

        let (address, _) = buffer.allocate_buf(20).unwrap();
        buffer.write_payload(address, 0, &[0xFF; 20]);
        assert_eq!(buffer.auth_secret(), secret);
    }
}