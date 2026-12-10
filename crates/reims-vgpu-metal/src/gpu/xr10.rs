//! Software decoding for Apple-only extended-range XR10 (`550..=555`), two-plane YCbCr/RGB
//! (`500..=545`), and ASTC IOSurface-backed textures on non-Apple GPUs.
//!
//! On non-Apple GPUs (such as x86-64 macOS over ReimsGraphics):
//! - `BGR10_XR` (554/555) carries 10-bit fixed-point channels with top bits `[31:30] = 0`; aliasing
//!   it directly to `BGR10A2Unorm` turns unused padding bits into `alpha = 0` (invisible!).
//! - `BGRA10_XR` (552/553) carries 10-bit fixed-point channels in `[15:6]` (`(code - 384) / 510`);
//!   aliasing it directly to `RGBA16Float` turns opaque `alpha = 0xDF80` into IEEE f16 `-480.0`
//!   (clamped to `0`, invisible!).
//! - `RGB10A8_2P_XR10` (550/551) has 4-bpp `BGR10_XR` in plane 0 and 1-bpp `A8` in plane 1.
//! - Two-plane YCbCr/RGB formats (`500..=545`) cannot be backed directly by non-Apple Metal.
//!
//! We back all XR10 textures with `RGBA16Float` (preserving full extended range and alpha) and
//! two-plane YCbCr/RGB textures with `BGRA8Unorm`, decoding CPU-written IOSurface / buffer bytes
//! lazily on GPU read with epoch + 64-bit FNV-1a hash caching so unchanged textures cost ~0 ns.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

use objc2::msg_send;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSMutableData, NSNumber};
use objc2_io_surface::IOSurfaceRef;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLDevice, MTLOrigin,
    MTLRegion, MTLResource, MTLResourceOptions, MTLSize, MTLStorageMode, MTLTexture,
};

use crate::os::iosurface::MetalSurface;
use crate::spi::methods::{BufferSpi, TextureSpi};

static XR10_FORMAT_KEY: u8 = 0;
static SURF_DECODE_SURF_KEY: u8 = 0;
static SURF_DECODE_META_KEY: u8 = 0;

struct RetainedTex(*const c_void);
unsafe impl Send for RetainedTex {}

impl RetainedTex {
    unsafe fn retain(tex: &ProtocolObject<dyn MTLTexture>) -> Self {
        let ptr = tex as *const ProtocolObject<dyn MTLTexture> as *const c_void;
        unsafe { CFRetain(ptr) };
        Self(ptr)
    }
    fn ptr(&self) -> *const c_void {
        self.0
    }
    unsafe fn as_texture(&self) -> &ProtocolObject<dyn MTLTexture> {
        unsafe { &*(self.0 as *const ProtocolObject<dyn MTLTexture>) }
    }
}

impl Drop for RetainedTex {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { CFRelease(self.0) };
        }
    }
}

struct RetainedBuf(*const c_void);
unsafe impl Send for RetainedBuf {}

impl RetainedBuf {
    unsafe fn retain(buf: &ProtocolObject<dyn MTLBuffer>) -> Self {
        let ptr = buf as *const ProtocolObject<dyn MTLBuffer> as *const c_void;
        unsafe { CFRetain(ptr) };
        Self(ptr)
    }
    unsafe fn as_buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        unsafe { &*(self.0 as *const ProtocolObject<dyn MTLBuffer>) }
    }
}

impl Drop for RetainedBuf {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { CFRelease(self.0) };
        }
    }
}

struct PendingXr10Wb {
    tex: RetainedTex,
    staging: Option<RetainedBuf>,
    w: usize,
    h: usize,
}

static PENDING_XR10_WB: std::sync::OnceLock<
    reims_vgpu_core::sync::Mutex<std::collections::HashMap<usize, Vec<PendingXr10Wb>>>,
> = std::sync::OnceLock::new();
static XR10_WB_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static DECODE_SHADOW_BLOOM: crate::os::iosurface::PtrBloom = crate::os::iosurface::PtrBloom::new();
static DECODE_SHADOW_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static XR10_FMT_BLOOM: crate::os::iosurface::PtrBloom = crate::os::iosurface::PtrBloom::new();
static XR10_FMT_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);


#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRetain(cf: *const c_void) -> *const c_void;
    fn CFRelease(cf: *const c_void);
}

unsafe extern "C" {
    fn objc_setAssociatedObject(
        object: *const c_void,
        key: *const c_void,
        value: *const c_void,
        policy: usize,
    );
    fn objc_getAssociatedObject(object: *const c_void, key: *const c_void) -> *mut c_void;
}

pub(crate) fn is_xr10_format(pf: usize) -> bool {
    matches!(pf, 550..=555)
}

pub(crate) fn is_ycbcr_2p_format(pf: usize) -> bool {
    matches!(
        pf,
        500 | 502..=503 | 505..=510 | 520 | 522..=523 | 525..=530 | 540..=545
    )
}

pub(crate) fn attach_xr10_format(tex_ptr: *const c_void, orig_pf: usize) {
    XR10_FMT_BLOOM.insert(tex_ptr as usize);
    XR10_FMT_COUNT.fetch_add(1, Ordering::Release);
    let num = NSNumber::new_u64(orig_pf as u64);
    let num_ptr: *const c_void = objc2::rc::Retained::as_ptr(&num).cast();
    unsafe {
        objc_setAssociatedObject(
            tex_ptr,
            &XR10_FORMAT_KEY as *const u8 as *const c_void,
            num_ptr,
            1, // OBJC_ASSOCIATION_RETAIN_NONATOMIC
        );
    }
}

#[inline]
pub(crate) fn associated_xr10_format(tex_ptr: *const c_void) -> Option<usize> {
    if XR10_FMT_COUNT.load(Ordering::Acquire) == 0
        || !XR10_FMT_BLOOM.maybe_contains(tex_ptr as usize)
    {
        return None;
    }
    let raw = unsafe {
        objc_getAssociatedObject(tex_ptr, &XR10_FORMAT_KEY as *const u8 as *const c_void)
    };
    if raw.is_null() {
        return None;
    }
    let num = unsafe { &*(raw.cast::<NSNumber>()) };
    Some(num.as_u64() as usize)
}

#[inline]
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 255 {
        if frac != 0 {
            return sign | 0x7e00; // NaN
        }
        return sign | 0x7c00; // Inf
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = frac | 0x80_0000;
        let shift = (14 - new_exp) as u32;
        let mut h = (m >> shift) as u16;
        if ((m >> (shift - 1)) & 1) != 0 {
            h += 1;
        }
        return sign | h;
    }
    let mut h = sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16);
    if (frac & 0x1000) != 0 {
        h += 1;
    }
    h
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn linear_to_srgb_signed(v: f32) -> f32 {
    let a = v.abs();
    let s = if a <= 0.0031308 {
        a * 12.92
    } else {
        1.055 * a.powf(1.0 / 2.4) - 0.055
    };
    if v < 0.0 { -s } else { s }
}

#[inline]
fn encode_xr10_channel(v: f32, srgb: bool) -> u32 {
    if v.is_nan() {
        return 384;
    }
    let e = if srgb { linear_to_srgb_signed(v) } else { v };
    (e * 510.0 + 384.0).round().clamp(0.0, 1023.0) as u32
}

#[inline]
fn is_writeback_shadow_format(pf: usize) -> bool {
    is_xr10_format(pf) || matches!(pf, 540..=542)
}

fn xr10_to_f16_lut(srgb: bool) -> &'static [u16; 1024] {
    if srgb {
        static LUT: std::sync::OnceLock<[u16; 1024]> = std::sync::OnceLock::new();
        LUT.get_or_init(|| {
            let mut t = [0u16; 1024];
            for c in 0..1024u32 {
                t[c as usize] = f32_to_f16(decode_xr10_channel(c, true));
            }
            t
        })
    } else {
        static LUT: std::sync::OnceLock<[u16; 1024]> = std::sync::OnceLock::new();
        LUT.get_or_init(|| {
            let mut t = [0u16; 1024];
            for c in 0..1024u32 {
                t[c as usize] = f32_to_f16(decode_xr10_channel(c, false));
            }
            t
        })
    }
}

fn xr10_alpha_to_f16_lut() -> &'static [u16; 1024] {
    static LUT: std::sync::OnceLock<[u16; 1024]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0u16; 1024];
        for c in 0..1024u32 {
            let a = ((c as i32 - 384) as f32 * (1.0 / 510.0)).clamp(0.0, 1.0);
            t[c as usize] = f32_to_f16(a);
        }
        t
    })
}

fn u8_to_f16_lut() -> &'static [u16; 256] {
    static LUT: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0u16; 256];
        for a in 0..256usize {
            t[a] = f32_to_f16(a as f32 * (1.0 / 255.0));
        }
        t
    })
}

fn f16_to_xr10_lut(srgb: bool) -> &'static [u16; 65536] {
    if srgb {
        static LUT: std::sync::OnceLock<Box<[u16; 65536]>> = std::sync::OnceLock::new();
        LUT.get_or_init(|| {
            let mut v = vec![0u16; 65536].into_boxed_slice();
            for h in 0..65536usize {
                v[h] = encode_xr10_channel(f16_to_f32(h as u16), true) as u16;
            }
            v.try_into().unwrap()
        })
    } else {
        static LUT: std::sync::OnceLock<Box<[u16; 65536]>> = std::sync::OnceLock::new();
        LUT.get_or_init(|| {
            let mut v = vec![0u16; 65536].into_boxed_slice();
            for h in 0..65536usize {
                v[h] = encode_xr10_channel(f16_to_f32(h as u16), false) as u16;
            }
            v.try_into().unwrap()
        })
    }
}

fn f16_to_xr10_alpha_lut() -> &'static [u16; 65536] {
    static LUT: std::sync::OnceLock<Box<[u16; 65536]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = vec![0u16; 65536].into_boxed_slice();
        for h in 0..65536usize {
            let f = f16_to_f32(h as u16);
            let a = if f.is_nan() { f } else { f.clamp(0.0, 1.0) };
            v[h] = encode_xr10_channel(a, false) as u16;
        }
        v.try_into().unwrap()
    })
}

fn f16_to_u8_alpha_lut() -> &'static [u8; 65536] {
    static LUT: std::sync::OnceLock<Box<[u8; 65536]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = vec![0u8; 65536].into_boxed_slice();
        for h in 0..65536usize {
            let a = f16_to_f32(h as u16);
            v[h] = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        v.try_into().unwrap()
    })
}

static STAGING_POOL: std::sync::OnceLock<
    reims_vgpu_core::sync::Mutex<Vec<(usize, RetainedBuf)>>,
> = std::sync::OnceLock::new();

fn take_staging_buf(
    dev: &ProtocolObject<dyn MTLDevice>,
    byte_len: usize,
) -> Option<RetainedBuf> {
    if let Some(pool) = STAGING_POOL.get() {
        let mut guard = pool.lock();
        if let Some(pos) = guard.iter().position(|(len, _)| *len == byte_len) {
            return Some(guard.swap_remove(pos).1);
        }
    }
    dev.newBufferWithLength_options(byte_len, MTLResourceOptions::StorageModeShared)
        .map(|b| unsafe { RetainedBuf::retain(&*b) })
}

fn return_staging_buf(byte_len: usize, buf: RetainedBuf) {
    if byte_len == 0 || byte_len > 32 * 1024 * 1024 {
        return;
    }
    let pool = STAGING_POOL
        .get_or_init(|| reims_vgpu_core::sync::Mutex::new(Vec::with_capacity(4)));
    let mut guard = pool.lock();
    if guard.len() < 4 {
        guard.push((byte_len, buf));
    }
}

#[inline]
pub(crate) fn queue_xr10_writeback(cb_key: usize, tex: &ProtocolObject<dyn MTLTexture>) {
    let tex_ptr = tex as *const ProtocolObject<dyn MTLTexture> as *const c_void;
    if DECODE_SHADOW_COUNT.load(Ordering::Acquire) == 0
        || !DECODE_SHADOW_BLOOM.maybe_contains(tex_ptr as usize)
    {
        return;
    }
    let meta_ptr = unsafe {
        objc_getAssociatedObject(
            tex_ptr,
            &SURF_DECODE_META_KEY as *const u8 as *const c_void,
        )
    };
    if meta_ptr.is_null() {
        return;
    }
    let orig_pf = unsafe {
        let meta = &*(meta_ptr as *const NSMutableData);
        let raw: *mut c_void = msg_send![meta, mutableBytes];
        if raw.is_null() {
            return;
        }
        *raw.cast::<u64>() as usize
    };
    if !is_writeback_shadow_format(orig_pf) {
        return;
    }
    let map = PENDING_XR10_WB
        .get_or_init(|| reims_vgpu_core::sync::Mutex::new(std::collections::HashMap::new()));
    let mut guard = map.lock();
    let list = guard.entry(cb_key).or_default();
    if !list.iter().any(|t| t.tex.ptr() == tex_ptr) {
        unsafe {
            let meta = &*(meta_ptr as *const NSMutableData);
            let raw: *mut c_void = msg_send![meta, mutableBytes];
            if !raw.is_null() {
                let in_flight = &*(raw.cast::<u64>().add(6).cast::<AtomicU64>());
                in_flight.fetch_add(1, Ordering::AcqRel);
            }
        }
        list.push(PendingXr10Wb {
            tex: unsafe { RetainedTex::retain(tex) },
            staging: None,
            w: 0,
            h: 0,
        });
        XR10_WB_COUNT.fetch_add(1, Ordering::Release);
    }
}

#[inline]
pub(crate) fn has_xr10_writebacks(cb_key: usize) -> bool {
    if XR10_WB_COUNT.load(Ordering::Relaxed) == 0 {
        return false;
    }
    let Some(map) = PENDING_XR10_WB.get() else {
        return false;
    };
    map.lock().get(&cb_key).is_some_and(|v| !v.is_empty())
}

/// Encodes GPU-to-staging-buffer blits on `cb` BEFORE `commit()` so `flush_xr10_writebacks`
/// inside `addCompletedHandler:` only reads CPU memory and never calls `getBytes:` /
/// `waitUntilCompleted` on `RgfxCompletionThread`.
pub(crate) fn stage_xr10_writebacks(cb: &ProtocolObject<dyn MTLCommandBuffer>) {
    if XR10_WB_COUNT.load(Ordering::Relaxed) == 0 {
        return;
    }
    let Some(map) = PENDING_XR10_WB.get() else {
        return;
    };
    let cb_key = std::ptr::from_ref(cb) as *const () as usize;
    let mut list = {
        let mut guard = map.lock();
        match guard.remove(&cb_key) {
            Some(v) if !v.is_empty() => v,
            _ => return,
        }
    };
    if let Some(blit) = cb.blitCommandEncoder() {
        for item in &mut list {
            let tex = unsafe { item.tex.as_texture() };
            let tex_ptr = item.tex.ptr();
            let meta_ptr = unsafe {
                objc_getAssociatedObject(
                    tex_ptr,
                    &SURF_DECODE_META_KEY as *const u8 as *const c_void,
                )
            };
            if meta_ptr.is_null() {
                continue;
            }
            let (orig_pf, w, h) = unsafe {
                let meta = &*(meta_ptr as *const NSMutableData);
                let raw: *mut c_void = msg_send![meta, mutableBytes];
                if raw.is_null() {
                    continue;
                }
                let words = raw.cast::<u64>();
                (
                    *words.add(0) as usize,
                    (*words.add(1) as usize).min(tex.width()),
                    (*words.add(2) as usize).min(tex.height()),
                )
            };
            if w == 0 || h == 0 {
                continue;
            }
            let bpp = if is_xr10_format(orig_pf) { 8usize } else { 4usize };
            let byte_len = match w.checked_mul(h).and_then(|n| n.checked_mul(bpp)) {
                Some(n) if n > 0 && n <= 64 * 1024 * 1024 => n,
                _ => continue,
            };
            let dev = tex.device();
            if let Some(staging) = take_staging_buf(&*dev, byte_len) {
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                        tex,
                        0,
                        0,
                        MTLOrigin { x: 0, y: 0, z: 0 },
                        MTLSize {
                            width: w,
                            height: h,
                            depth: 1,
                        },
                        staging.as_buffer(),
                        0,
                        w * bpp,
                        byte_len,
                    );
                }
                item.staging = Some(staging);
                item.w = w;
                item.h = h;
            }
        }
        blit.endEncoding();
    }
    map.lock().insert(cb_key, list);
}

pub(crate) fn flush_xr10_writebacks(cb_key: usize) {
    if XR10_WB_COUNT.load(Ordering::Relaxed) == 0 {
        return;
    }
    let Some(map) = PENDING_XR10_WB.get() else {
        return;
    };
    let list = map.lock().remove(&cb_key).unwrap_or_default();
    if !list.is_empty() {
        XR10_WB_COUNT.fetch_sub(list.len(), Ordering::AcqRel);
    }
    for mut item in list {
        let tex_ptr = item.tex.ptr();
        let meta_ptr = unsafe {
            objc_getAssociatedObject(
                tex_ptr,
                &SURF_DECODE_META_KEY as *const u8 as *const c_void,
            )
        };
        let dec_in_flight = |mp: *mut c_void| {
            if !mp.is_null() {
                unsafe {
                    let meta = &*(mp as *const NSMutableData);
                    let raw: *mut c_void = msg_send![meta, mutableBytes];
                    if !raw.is_null() {
                        let slot = &*(raw.cast::<u64>().add(6).cast::<AtomicU64>());
                        let _ = slot.try_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                            Some(v.saturating_sub(1))
                        });
                    }
                }
            }
        };
        let Some(staging_wrap) = item.staging.take() else {
            dec_in_flight(meta_ptr);
            continue;
        };
        let surf_ptr = unsafe {
            objc_getAssociatedObject(
                tex_ptr,
                &SURF_DECODE_SURF_KEY as *const u8 as *const c_void,
            )
        };
        if surf_ptr.is_null() || meta_ptr.is_null() {
            let blen = unsafe { staging_wrap.as_buffer().length() };
            return_staging_buf(blen, staging_wrap);
            dec_in_flight(meta_ptr);
            continue;
        }
        let blen = unsafe { staging_wrap.as_buffer().length() };
        unsafe {
            let meta = &*(meta_ptr as *const NSMutableData);
            let raw: *mut c_void = msg_send![meta, mutableBytes];
            if raw.is_null() {
                return_staging_buf(blen, staging_wrap);
                continue;
            }
            let words = raw.cast::<u64>();
            let orig_pf = *words.add(0) as usize;
            let w = item.w;
            let h = item.h;
            let staging = staging_wrap.as_buffer();
            let src_ptr = BufferSpi::contents(staging);
            if is_xr10_format(orig_pf)
                && w > 0
                && h > 0
                && !src_ptr.is_null()
                && blen >= w * h * 8
            {
                let f16_buf = std::slice::from_raw_parts(src_ptr.cast::<u16>(), w * h * 4);
                let surf_ref = &*surf_ptr.cast::<IOSurfaceRef>();
                if crate::os::iosurface::lock_readwrite(surf_ref) {
                    let plane_count = crate::os::iosurface::surface_plane_count(surf_ref);
                    let (p0, bpr0, w0, h0) = crate::os::iosurface::surface_plane_info_mut(surf_ref, 0);
                    let (p1, bpr1, w1, h1) = if plane_count >= 2 {
                        crate::os::iosurface::surface_plane_info_mut(surf_ref, 1)
                    } else {
                        (std::ptr::null_mut(), 0, 0, 0)
                    };
                    let cw = w.min(w0);
                    let ch = h.min(h0);
                    let srgb = matches!(orig_pf, 551 | 553 | 555);
                    if !p0.is_null() && cw > 0 && ch > 0 {
                        let lut = f16_to_xr10_lut(srgb);
                        match orig_pf {
                            552 | 553 if bpr0 >= cw * 8 => {
                                let a_lut = f16_to_xr10_alpha_lut();
                                for y in 0..ch {
                                    let dst_row = p0.add(y * bpr0);
                                    let src_row = &f16_buf[y * w * 4..];
                                    for x in 0..cw {
                                        let idx = x * 4;
                                        let r = lut[src_row[idx] as usize];
                                        let g = lut[src_row[idx + 1] as usize];
                                        let b = lut[src_row[idx + 2] as usize];
                                        let a = a_lut[src_row[idx + 3] as usize];
                                        let px = dst_row.add(x * 8);
                                        std::ptr::write_unaligned(px.cast::<u16>(), b << 6);
                                        std::ptr::write_unaligned(px.add(2).cast::<u16>(), g << 6);
                                        std::ptr::write_unaligned(px.add(4).cast::<u16>(), r << 6);
                                        std::ptr::write_unaligned(px.add(6).cast::<u16>(), a << 6);
                                    }
                                }
                            }
                            554 | 555 if bpr0 >= cw * 4 => {
                                for y in 0..ch {
                                    let dst_row = p0.add(y * bpr0);
                                    let src_row = &f16_buf[y * w * 4..];
                                    for x in 0..cw {
                                        let idx = x * 4;
                                        let r = lut[src_row[idx] as usize] as u32;
                                        let g = lut[src_row[idx + 1] as usize] as u32;
                                        let b = lut[src_row[idx + 2] as usize] as u32;
                                        let word = b | (g << 10) | (r << 20) | (3u32 << 30);
                                        std::ptr::write_unaligned(dst_row.add(x * 4).cast::<u32>(), word);
                                    }
                                }
                            }
                            550 | 551 if bpr0 >= cw * 4 => {
                                let a8_lut = f16_to_u8_alpha_lut();
                                let has_p1 = !p1.is_null() && bpr1 >= cw && w1 >= cw && h1 >= ch;
                                for y in 0..ch {
                                    let dst0 = p0.add(y * bpr0);
                                    let dst1 = if has_p1 { p1.add(y * bpr1) } else { std::ptr::null_mut() };
                                    let src_row = &f16_buf[y * w * 4..];
                                    for x in 0..cw {
                                        let idx = x * 4;
                                        let r = lut[src_row[idx] as usize] as u32;
                                        let g = lut[src_row[idx + 1] as usize] as u32;
                                        let b = lut[src_row[idx + 2] as usize] as u32;
                                        let word = b | (g << 10) | (r << 20) | (3u32 << 30);
                                        std::ptr::write_unaligned(dst0.add(x * 4).cast::<u32>(), word);
                                        if !dst1.is_null() {
                                            *dst1.add(x) = a8_lut[src_row[idx + 3] as usize];
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                        if !crate::os::iosurface::is_fallback_surface(surf_ptr.cast::<IOSurfaceRef>()) {
                            let bpp0 = if matches!(orig_pf, 552 | 553) { 8 } else { 4 };
                            let mut hval: u64 = 0xcbf29ce484222325;
                            hval = hash_plane(p0, bpr0, cw * bpp0, ch, hval);
                            if matches!(orig_pf, 550 | 551) && !p1.is_null() && bpr1 >= cw && h1 >= ch {
                                hval = hash_plane(p1, bpr1, cw, ch, hval);
                            }
                            let last_hash_slot = &*(words.add(3).cast::<AtomicU64>());
                            last_hash_slot.store(hval, Ordering::Relaxed);
                        }
                    }
                    crate::os::iosurface::unlock_readwrite(surf_ref);
                    let last_epoch_slot = &*(words.add(4).cast::<AtomicU64>());
                    let flags_slot = &*(words.add(5).cast::<AtomicU64>());
                    let last_seed_slot = &*(words.add(7).cast::<AtomicU64>());
                    last_seed_slot.store(crate::os::iosurface::surface_seed(surf_ref) as u64, Ordering::Relaxed);
                    last_epoch_slot.store(crate::os::iosurface::sync_epoch(), Ordering::Relaxed);
                    flags_slot.fetch_or(1, Ordering::Release);
                }
            } else if matches!(orig_pf, 540..=542)
                && w > 0
                && h > 0
                && !src_ptr.is_null()
                && blen >= w * h * 4
            {
                let bgra_buf = std::slice::from_raw_parts(src_ptr.cast::<u8>(), w * h * 4);
                let surf_ref = &*surf_ptr.cast::<IOSurfaceRef>();
                if crate::os::iosurface::lock_readwrite(surf_ref) {
                    let plane_count = crate::os::iosurface::surface_plane_count(surf_ref);
                    let (p0, bpr0, w0, h0) = crate::os::iosurface::surface_plane_info_mut(surf_ref, 0);
                    let (p1, bpr1, w1, h1) = if plane_count >= 2 {
                        crate::os::iosurface::surface_plane_info_mut(surf_ref, 1)
                    } else {
                        (std::ptr::null_mut(), 0, 0, 0)
                    };
                    let cw = w.min(w0);
                    let ch = h.min(h0);
                    if !p0.is_null() && bpr0 >= cw && cw > 0 && ch > 0 {
                        let x_shift = if w1 > 0 && w1 * 2 <= cw + 1 { 1usize } else { 0usize };
                        let y_shift = if h1 > 0 && h1 * 2 <= ch + 1 { 1usize } else { 0usize };
                        for y in 0..ch {
                            let dst0 = p0.add(y * bpr0);
                            let src_row = &bgra_buf[y * w * 4..];
                            for x in 0..cw {
                                *dst0.add(x) = src_row[x * 4 + 1]; // G -> plane 0
                            }
                        }
                        if !p1.is_null() && w1 > 0 && h1 > 0 && bpr1 >= w1 * 2 {
                            for cy in 0..h1 {
                                let sy = (cy << y_shift).min(ch - 1);
                                let dst1 = p1.add(cy * bpr1);
                                let src_row = &bgra_buf[sy * w * 4..];
                                for cx in 0..w1 {
                                    let sx = (cx << x_shift).min(cw - 1);
                                    *dst1.add(cx * 2) = src_row[sx * 4];     // B -> Cb
                                    *dst1.add(cx * 2 + 1) = src_row[sx * 4 + 2]; // R -> Cr
                                }
                            }
                        }
                        if !crate::os::iosurface::is_fallback_surface(surf_ptr.cast::<IOSurfaceRef>()) {
                            let mut hval: u64 = 0xcbf29ce484222325;
                            hval = hash_plane(p0, bpr0, cw, ch, hval);
                            if !p1.is_null() && bpr1 > 0 && h1 > 0 {
                                hval = hash_plane(p1, bpr1, (w1 * 2).min(bpr1), h1, hval);
                            }
                            let last_hash_slot = &*(words.add(3).cast::<AtomicU64>());
                            last_hash_slot.store(hval, Ordering::Relaxed);
                        }
                    }
                    crate::os::iosurface::unlock_readwrite(surf_ref);
                    let last_epoch_slot = &*(words.add(4).cast::<AtomicU64>());
                    let flags_slot = &*(words.add(5).cast::<AtomicU64>());
                    let last_seed_slot = &*(words.add(7).cast::<AtomicU64>());
                    last_seed_slot.store(crate::os::iosurface::surface_seed(surf_ref) as u64, Ordering::Relaxed);
                    last_epoch_slot.store(crate::os::iosurface::sync_epoch(), Ordering::Relaxed);
                    flags_slot.fetch_or(1, Ordering::Release);
                }
            }
            return_staging_buf(blen, staging_wrap);
            dec_in_flight(meta_ptr);
        }
    }
}

#[inline]
fn srgb_to_linear_signed(s: f32) -> f32 {
    let a = s.abs();
    let lin = if a <= 0.04045 {
        a / 12.92
    } else {
        ((a + 0.055) / 1.055).powf(2.4)
    };
    if s < 0.0 { -lin } else { lin }
}

#[inline]
fn decode_xr10_channel(code10: u32, srgb: bool) -> f32 {
    let v = (code10 as i32 - 384) as f32 * (1.0 / 510.0);
    if srgb {
        srgb_to_linear_signed(v)
    } else {
        v
    }
}

#[inline]
fn hash_plane(ptr: *const u8, bpr: usize, row_bytes: usize, h: usize, mut hval: u64) -> u64 {
    let n = row_bytes.min(bpr);
    for y in 0..h {
        let row = unsafe { ptr.add(y * bpr) };
        let chunks = n / 8;
        for c in 0..chunks {
            let word = unsafe { std::ptr::read_unaligned(row.add(c * 8).cast::<u64>()) };
            hval ^= word;
            hval = hval.wrapping_mul(0x100000001b3);
        }
        for i in (chunks * 8)..n {
            hval ^= unsafe { *row.add(i) } as u64;
            hval = hval.wrapping_mul(0x100000001b3);
        }
    }
    hval
}

/// Decodes XR10 planes (`550..=555`) into tightly packed `RGBA16Float` (`w * h * 8` bytes).
fn decode_xr10_planes_to_rgba16f(
    orig_pf: usize,
    p0: *const u8,
    bpr0: usize,
    p1: *const u8,
    bpr1: usize,
    w: usize,
    h: usize,
) -> Vec<u16> {
    let srgb = matches!(orig_pf, 551 | 553 | 555);
    let lut = xr10_to_f16_lut(srgb);
    let mut out = vec![0u16; w * h * 4];
    let one_f16 = f32_to_f16(1.0);
    match orig_pf {
        552 | 553 => {
            let a_lut = xr10_alpha_to_f16_lut();
            for y in 0..h {
                let row0 = unsafe { p0.add(y * bpr0) };
                let dst = &mut out[y * w * 4..(y + 1) * w * 4];
                for x in 0..w {
                    let px = unsafe { row0.add(x * 8) };
                    let b_code = (unsafe { std::ptr::read_unaligned(px.cast::<u16>()) } >> 6) as usize & 0x3ff;
                    let g_code = (unsafe { std::ptr::read_unaligned(px.add(2).cast::<u16>()) } >> 6) as usize & 0x3ff;
                    let r_code = (unsafe { std::ptr::read_unaligned(px.add(4).cast::<u16>()) } >> 6) as usize & 0x3ff;
                    let a_code = (unsafe { std::ptr::read_unaligned(px.add(6).cast::<u16>()) } >> 6) as usize & 0x3ff;
                    let idx = x * 4;
                    dst[idx] = lut[r_code];
                    dst[idx + 1] = lut[g_code];
                    dst[idx + 2] = lut[b_code];
                    dst[idx + 3] = a_lut[a_code];
                }
            }
        }
        554 | 555 => {
            for y in 0..h {
                let row0 = unsafe { p0.add(y * bpr0) };
                let dst = &mut out[y * w * 4..(y + 1) * w * 4];
                for x in 0..w {
                    let word = unsafe { std::ptr::read_unaligned(row0.add(x * 4).cast::<u32>()) };
                    let idx = x * 4;
                    dst[idx] = lut[((word >> 20) & 0x3ff) as usize];
                    dst[idx + 1] = lut[((word >> 10) & 0x3ff) as usize];
                    dst[idx + 2] = lut[(word & 0x3ff) as usize];
                    dst[idx + 3] = one_f16;
                }
            }
        }
        550 | 551 => {
            let a8_lut = u8_to_f16_lut();
            for y in 0..h {
                let row0 = unsafe { p0.add(y * bpr0) };
                let row1 = if !p1.is_null() {
                    unsafe { p1.add(y * bpr1) }
                } else {
                    std::ptr::null()
                };
                let dst = &mut out[y * w * 4..(y + 1) * w * 4];
                for x in 0..w {
                    let word = unsafe { std::ptr::read_unaligned(row0.add(x * 4).cast::<u32>()) };
                    let idx = x * 4;
                    dst[idx] = lut[((word >> 20) & 0x3ff) as usize];
                    dst[idx + 1] = lut[((word >> 10) & 0x3ff) as usize];
                    dst[idx + 2] = lut[(word & 0x3ff) as usize];
                    dst[idx + 3] = if !row1.is_null() {
                        a8_lut[unsafe { *row1.add(x) } as usize]
                    } else {
                        one_f16
                    };
                }
            }
        }
        _ => {}
    }
    out
}

/// Decodes a strided buffer region of XR10 pixels (`550..=555`) into tightly packed `RGBA16Float`
/// bytes. Returns `(bytes, dst_bytes_per_row)`.
pub(crate) fn decode_xr10_buffer_region(
    orig_pf: usize,
    src: &[u8],
    bpr: usize,
    w: usize,
    h: usize,
) -> Option<(Vec<u8>, usize)> {
    if !is_xr10_format(orig_pf) || w == 0 || h == 0 {
        return None;
    }
    let bpp = if matches!(orig_pf, 552 | 553) { 8 } else { 4 };
    let row_bytes = w * bpp;
    let stride = if bpr == 0 { row_bytes } else { bpr };
    if stride < row_bytes {
        return None;
    }
    let needed = stride.saturating_mul(h - 1).saturating_add(row_bytes);
    if needed > src.len() {
        return None;
    }
    let words = decode_xr10_planes_to_rgba16f(
        orig_pf,
        src.as_ptr(),
        stride,
        std::ptr::null(),
        0,
        w,
        h,
    );
    let mut bytes = Vec::with_capacity(words.len() * 2);
    for w16 in words {
        bytes.extend_from_slice(&w16.to_ne_bytes());
    }
    Some((bytes, w * 8))
}

/// Decodes a two-plane YCbCr (`500..=530`) or raw-codes RGB (`540..=545`, e.g. `RGB8_444_2P`
/// over `_RB4`) surface into `BGRA8Unorm`.
///
/// Per Apple Silicon Metal behavior (metal2vulkan `ycbcr_convert`):
/// - `540..=542` (`RGB8_420/422/444_2P`): raw 8-bit codes without YCbCr matrix:
///   `R = Cr (plane1[2*cx + 1])`, `G = Y (plane0[x])`, `B = Cb (plane1[2*cx])`, `A = 255`.
/// - `543..=545` (`RGB10_420/422/444_2P`): raw 10-bit unpacked codes in high bits of LE `u16`.
/// - `500..=530`: YCbCr -> RGB (BT.709).
fn decode_ycbcr_2p_to_bgra8(
    orig_pf: usize,
    p0: *const u8,
    bpr0: usize,
    p1: *const u8,
    bpr1: usize,
    w1: usize,
    h1: usize,
    fourcc: u32,
    w: usize,
    h: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 4];
    let x_shift = if w1 > 0 && w1 * 2 <= w + 1 { 1usize } else { 0usize };
    let y_shift = if h1 > 0 && h1 * 2 <= h + 1 { 1usize } else { 0usize };
    if matches!(orig_pf, 540..=542) {
        // RGB8_*_2P: raw 8-bit codes (no YCbCr matrix), BGRA8Unorm = [Cb, Y, Cr, 255]
        for y in 0..h {
            let row_y = unsafe { p0.add(y * bpr0) };
            let cy = (y >> y_shift).min(h1.saturating_sub(1));
            let row_c = if !p1.is_null() && h1 > 0 {
                unsafe { p1.add(cy * bpr1) }
            } else {
                std::ptr::null()
            };
            let dst = &mut out[y * w * 4..(y + 1) * w * 4];
            for x in 0..w {
                let g = unsafe { *row_y.add(x) };
                let (b, r) = if !row_c.is_null() && w1 > 0 {
                    let cx = (x >> x_shift).min(w1.saturating_sub(1));
                    (unsafe { *row_c.add(cx * 2) }, unsafe { *row_c.add(cx * 2 + 1) })
                } else {
                    (0, 0)
                };
                dst[x * 4] = b;
                dst[x * 4 + 1] = g;
                dst[x * 4 + 2] = r;
                dst[x * 4 + 3] = 255;
            }
        }
        return out;
    }
    if matches!(orig_pf, 543..=545) {
        // RGB10_*_2P: raw 10-bit unpacked codes in high bits of u16, BGRA8Unorm = [Cb>>8, Y>>8, Cr>>8, 255]
        for y in 0..h {
            let row_y = unsafe { p0.add(y * bpr0) };
            let cy = (y >> y_shift).min(h1.saturating_sub(1));
            let row_c = if !p1.is_null() && h1 > 0 {
                unsafe { p1.add(cy * bpr1) }
            } else {
                std::ptr::null()
            };
            let dst = &mut out[y * w * 4..(y + 1) * w * 4];
            for x in 0..w {
                let g = (unsafe { std::ptr::read_unaligned(row_y.add(x * 2).cast::<u16>()) } >> 8) as u8;
                let (b, r) = if !row_c.is_null() && w1 > 0 {
                    let cx = (x >> x_shift).min(w1.saturating_sub(1));
                    let cb = (unsafe { std::ptr::read_unaligned(row_c.add(cx * 4).cast::<u16>()) } >> 8) as u8;
                    let cr = (unsafe { std::ptr::read_unaligned(row_c.add(cx * 4 + 2).cast::<u16>()) } >> 8) as u8;
                    (cb, cr)
                } else {
                    (0, 0)
                };
                dst[x * 4] = b;
                dst[x * 4 + 1] = g;
                dst[x * 4 + 2] = r;
                dst[x * 4 + 3] = 255;
            }
        }
        return out;
    }
    let full_range = (fourcc & 0xff) == b'f' as u32;
    for y in 0..h {
        let row_y = unsafe { p0.add(y * bpr0) };
        let cy = (y >> y_shift).min(h1.saturating_sub(1));
        let row_c = if !p1.is_null() && h1 > 0 {
            unsafe { p1.add(cy * bpr1) }
        } else {
            std::ptr::null()
        };
        let dst = &mut out[y * w * 4..(y + 1) * w * 4];
        for x in 0..w {
            let y_raw = unsafe { *row_y.add(x) } as f32;
            let (cb_raw, cr_raw) = if !row_c.is_null() && w1 > 0 {
                let cx = (x >> x_shift).min(w1.saturating_sub(1));
                (
                    unsafe { *row_c.add(cx * 2) } as f32,
                    unsafe { *row_c.add(cx * 2 + 1) } as f32,
                )
            } else {
                (128.0, 128.0)
            };
            let (yf, cb, cr) = if full_range {
                (y_raw, cb_raw - 128.0, cr_raw - 128.0)
            } else {
                (
                    (y_raw - 16.0) * (255.0 / 219.0),
                    (cb_raw - 128.0) * (255.0 / 224.0),
                    (cr_raw - 128.0) * (255.0 / 224.0),
                )
            };
            // BT.709
            let r = (yf + 1.5748 * cr).clamp(0.0, 255.0) as u8;
            let g = (yf - 0.1873 * cb - 0.4681 * cr).clamp(0.0, 255.0) as u8;
            let b = (yf + 1.8556 * cb).clamp(0.0, 255.0) as u8;
            dst[x * 4] = b;
            dst[x * 4 + 1] = g;
            dst[x * 4 + 2] = r;
            dst[x * 4 + 3] = 255;
        }
    }
    out
}

pub(crate) fn attach_surface_decode_shadow(
    tex: &ProtocolObject<dyn MTLTexture>,
    surf: &MetalSurface,
    orig_pf: usize,
    w: usize,
    h: usize,
) {
    let tex_ptr = tex as *const ProtocolObject<dyn MTLTexture> as *const c_void;
    let surf_ptr = surf.as_iosurface_ref() as *const IOSurfaceRef as *const c_void;
    let meta_words: [u64; 8] = [
        orig_pf as u64,
        w as u64,
        h as u64,
        0,        // last_hash
        0,        // last_epoch
        0,        // flags: bit 0 = hash_valid
        0,        // in_flight_writes
        u64::MAX, // last_seed
    ];
    let meta_bytes = unsafe { std::slice::from_raw_parts(meta_words.as_ptr().cast::<u8>(), 64) };
    let meta = NSMutableData::with_bytes(meta_bytes);
    let meta_ptr = (&*meta) as *const NSMutableData as *const c_void;
    DECODE_SHADOW_BLOOM.insert(tex_ptr as usize);
    DECODE_SHADOW_COUNT.fetch_add(1, Ordering::Release);
    unsafe {
        objc_setAssociatedObject(
            tex_ptr,
            &SURF_DECODE_SURF_KEY as *const u8 as *const c_void,
            surf_ptr,
            1, // OBJC_ASSOCIATION_RETAIN_NONATOMIC
        );
        objc_setAssociatedObject(
            tex_ptr,
            &SURF_DECODE_META_KEY as *const u8 as *const c_void,
            meta_ptr,
            1, // OBJC_ASSOCIATION_RETAIN_NONATOMIC
        );
    }
    if is_xr10_format(orig_pf) {
        attach_xr10_format(tex_ptr, orig_pf);
    }
    sync_surface_decode_shadow(tex);
}

pub(crate) fn propagate_surface_decode_shadow(
    parent: &ProtocolObject<dyn MTLTexture>,
    view: &ProtocolObject<dyn MTLTexture>,
) {
    let parent_ptr = parent as *const ProtocolObject<dyn MTLTexture> as *const c_void;
    let has_fmt = XR10_FMT_COUNT.load(Ordering::Acquire) != 0
        && XR10_FMT_BLOOM.maybe_contains(parent_ptr as usize);
    let has_dec = DECODE_SHADOW_COUNT.load(Ordering::Acquire) != 0
        && DECODE_SHADOW_BLOOM.maybe_contains(parent_ptr as usize);
    if !has_fmt && !has_dec {
        return;
    }
    let view_ptr = view as *const ProtocolObject<dyn MTLTexture> as *const c_void;
    unsafe {
        if has_fmt {
            let fmt_ptr = objc_getAssociatedObject(
                parent_ptr,
                &XR10_FORMAT_KEY as *const u8 as *const c_void,
            );
            if !fmt_ptr.is_null() {
                XR10_FMT_BLOOM.insert(view_ptr as usize);
                XR10_FMT_COUNT.fetch_add(1, Ordering::Release);
                objc_setAssociatedObject(
                    view_ptr,
                    &XR10_FORMAT_KEY as *const u8 as *const c_void,
                    fmt_ptr,
                    1,
                );
            }
        }
        if !has_dec {
            return;
        }
        let surf_ptr = objc_getAssociatedObject(
            parent_ptr,
            &SURF_DECODE_SURF_KEY as *const u8 as *const c_void,
        );
        if surf_ptr.is_null() {
            return;
        }
        let meta_ptr = objc_getAssociatedObject(
            parent_ptr,
            &SURF_DECODE_META_KEY as *const u8 as *const c_void,
        );
        if meta_ptr.is_null() {
            return;
        }
        DECODE_SHADOW_BLOOM.insert(view_ptr as usize);
        DECODE_SHADOW_COUNT.fetch_add(1, Ordering::Release);
        objc_setAssociatedObject(
            view_ptr,
            &SURF_DECODE_SURF_KEY as *const u8 as *const c_void,
            surf_ptr,
            1,
        );
        objc_setAssociatedObject(
            view_ptr,
            &SURF_DECODE_META_KEY as *const u8 as *const c_void,
            meta_ptr,
            1,
        );
    }
}

#[inline]
pub(crate) fn associated_decode_surface(
    tex: &ProtocolObject<dyn MTLTexture>,
) -> *mut IOSurfaceRef {
    let tex_ptr = tex as *const ProtocolObject<dyn MTLTexture> as *const c_void;
    if DECODE_SHADOW_COUNT.load(Ordering::Acquire) == 0
        || !DECODE_SHADOW_BLOOM.maybe_contains(tex_ptr as usize)
    {
        return std::ptr::null_mut();
    }
    unsafe {
        objc_getAssociatedObject(
            tex_ptr,
            &SURF_DECODE_SURF_KEY as *const u8 as *const c_void,
        )
        .cast::<IOSurfaceRef>()
    }
}

pub(crate) fn mark_surface_decode_shadow_gpu_written(_tex: &ProtocolObject<dyn MTLTexture>) {
    // Tracked balanced 1-for-1 via in_flight_writes (word 6) in queue_xr10_writeback / flush_xr10_writebacks.
}

/// Immediately mirrors CPU `replaceRegion:` uploads on a shared XR10 / 2P decode-shadow texture
/// back to its IOSurface + fallback guest RAM so subsequent syncs never wipe the uploaded data.
#[inline]
pub(crate) fn sync_shadow_after_replace_region(tex: &ProtocolObject<dyn MTLTexture>) {
    let tex_ptr = tex as *const ProtocolObject<dyn MTLTexture> as *const c_void;
    if DECODE_SHADOW_COUNT.load(Ordering::Acquire) == 0
        || !DECODE_SHADOW_BLOOM.maybe_contains(tex_ptr as usize)
    {
        return;
    }
    let surf_ptr = unsafe {
        objc_getAssociatedObject(
            tex_ptr,
            &SURF_DECODE_SURF_KEY as *const u8 as *const c_void,
        )
    };
    if surf_ptr.is_null() {
        return;
    }
    let meta_ptr = unsafe {
        objc_getAssociatedObject(
            tex_ptr,
            &SURF_DECODE_META_KEY as *const u8 as *const c_void,
        )
    };
    if meta_ptr.is_null() {
        return;
    }
    unsafe {
        let meta = &*(meta_ptr as *const NSMutableData);
        let raw: *mut c_void = msg_send![meta, mutableBytes];
        if raw.is_null() {
            return;
        }
        let words = raw.cast::<u64>();
        let orig_pf = *words.add(0) as usize;
        let w = (*words.add(1) as usize).min(tex.width());
        let h = (*words.add(2) as usize).min(tex.height());
        if !is_writeback_shadow_format(orig_pf)
            || w == 0
            || h == 0
            || tex.storageMode() != MTLStorageMode::Shared
        {
            return;
        }
        let bpp = if is_xr10_format(orig_pf) { 8usize } else { 4usize };
        let Some(byte_len) = w.checked_mul(h).and_then(|n| n.checked_mul(bpp)) else {
            return;
        };
        if byte_len == 0 || byte_len > 32 * 1024 * 1024 {
            return;
        }
        let mut buf = vec![0u8; byte_len];
        let region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: w,
                height: h,
                depth: 1,
            },
        };
        tex.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            std::ptr::NonNull::new_unchecked(buf.as_mut_ptr().cast::<c_void>()),
            w * bpp,
            region,
            0,
        );
        let surf_mut = surf_ptr.cast::<IOSurfaceRef>();
        let surf_ref = &*surf_mut;
        if !crate::os::iosurface::lock_readwrite(surf_ref) {
            return;
        }
        let plane_count = crate::os::iosurface::surface_plane_count(surf_ref);
        let (p0, bpr0, w0, h0) = crate::os::iosurface::surface_plane_info_mut(surf_ref, 0);
        let (p1, bpr1, w1, h1) = if plane_count >= 2 {
            crate::os::iosurface::surface_plane_info_mut(surf_ref, 1)
        } else {
            (std::ptr::null_mut(), 0, 0, 0)
        };
        let cw = w.min(w0);
        let ch = h.min(h0);
        if is_xr10_format(orig_pf) && !p0.is_null() && cw > 0 && ch > 0 {
            let f16_buf = std::slice::from_raw_parts(buf.as_ptr().cast::<u16>(), w * h * 4);
            let srgb = matches!(orig_pf, 551 | 553 | 555);
            let lut = f16_to_xr10_lut(srgb);
            match orig_pf {
                552 | 553 if bpr0 >= cw * 8 => {
                    let a_lut = f16_to_xr10_alpha_lut();
                    for y in 0..ch {
                        let dst_row = p0.add(y * bpr0);
                        let src_row = &f16_buf[y * w * 4..];
                        for x in 0..cw {
                            let idx = x * 4;
                            let r = lut[src_row[idx] as usize];
                            let g = lut[src_row[idx + 1] as usize];
                            let b = lut[src_row[idx + 2] as usize];
                            let a = a_lut[src_row[idx + 3] as usize];
                            let px = dst_row.add(x * 8);
                            std::ptr::write_unaligned(px.cast::<u16>(), b << 6);
                            std::ptr::write_unaligned(px.add(2).cast::<u16>(), g << 6);
                            std::ptr::write_unaligned(px.add(4).cast::<u16>(), r << 6);
                            std::ptr::write_unaligned(px.add(6).cast::<u16>(), a << 6);
                        }
                    }
                }
                554 | 555 if bpr0 >= cw * 4 => {
                    for y in 0..ch {
                        let dst_row = p0.add(y * bpr0);
                        let src_row = &f16_buf[y * w * 4..];
                        for x in 0..cw {
                            let idx = x * 4;
                            let r = lut[src_row[idx] as usize] as u32;
                            let g = lut[src_row[idx + 1] as usize] as u32;
                            let b = lut[src_row[idx + 2] as usize] as u32;
                            let word = b | (g << 10) | (r << 20) | (3u32 << 30);
                            std::ptr::write_unaligned(dst_row.add(x * 4).cast::<u32>(), word);
                        }
                    }
                }
                550 | 551 if bpr0 >= cw * 4 => {
                    let a8_lut = f16_to_u8_alpha_lut();
                    let has_p1 = !p1.is_null() && bpr1 >= cw && w1 >= cw && h1 >= ch;
                    for y in 0..ch {
                        let dst0 = p0.add(y * bpr0);
                        let dst1 = if has_p1 { p1.add(y * bpr1) } else { std::ptr::null_mut() };
                        let src_row = &f16_buf[y * w * 4..];
                        for x in 0..cw {
                            let idx = x * 4;
                            let r = lut[src_row[idx] as usize] as u32;
                            let g = lut[src_row[idx + 1] as usize] as u32;
                            let b = lut[src_row[idx + 2] as usize] as u32;
                            let word = b | (g << 10) | (r << 20) | (3u32 << 30);
                            std::ptr::write_unaligned(dst0.add(x * 4).cast::<u32>(), word);
                            if !dst1.is_null() {
                                *dst1.add(x) = a8_lut[src_row[idx + 3] as usize];
                            }
                        }
                    }
                }
                _ => {}
            }
            if !crate::os::iosurface::is_fallback_surface(surf_mut) {
                let bpp0 = if matches!(orig_pf, 552 | 553) { 8 } else { 4 };
                let mut hval: u64 = 0xcbf29ce484222325;
                hval = hash_plane(p0, bpr0, cw * bpp0, ch, hval);
                if matches!(orig_pf, 550 | 551) && !p1.is_null() && bpr1 >= cw && h1 >= ch {
                    hval = hash_plane(p1, bpr1, cw, ch, hval);
                }
                let last_hash_slot = &*(words.add(3).cast::<AtomicU64>());
                last_hash_slot.store(hval, Ordering::Relaxed);
            }
        } else if matches!(orig_pf, 540..=542) && !p0.is_null() && bpr0 >= cw && cw > 0 && ch > 0 {
            let x_shift = if w1 > 0 && w1 * 2 <= cw + 1 { 1usize } else { 0usize };
            let y_shift = if h1 > 0 && h1 * 2 <= ch + 1 { 1usize } else { 0usize };
            for y in 0..ch {
                let dst0 = p0.add(y * bpr0);
                let src_row = &buf[y * w * 4..];
                for x in 0..cw {
                    *dst0.add(x) = src_row[x * 4 + 1];
                }
            }
            if !p1.is_null() && w1 > 0 && h1 > 0 && bpr1 >= w1 * 2 {
                for cy in 0..h1 {
                    let sy = (cy << y_shift).min(ch - 1);
                    let dst1 = p1.add(cy * bpr1);
                    let src_row = &buf[sy * w * 4..];
                    for cx in 0..w1 {
                        let sx = (cx << x_shift).min(cw - 1);
                        *dst1.add(cx * 2) = src_row[sx * 4];
                        *dst1.add(cx * 2 + 1) = src_row[sx * 4 + 2];
                    }
                }
            }
            if !crate::os::iosurface::is_fallback_surface(surf_mut) {
                let mut hval: u64 = 0xcbf29ce484222325;
                hval = hash_plane(p0, bpr0, cw, ch, hval);
                if !p1.is_null() && bpr1 > 0 && h1 > 0 {
                    hval = hash_plane(p1, bpr1, (w1 * 2).min(bpr1), h1, hval);
                }
                let last_hash_slot = &*(words.add(3).cast::<AtomicU64>());
                last_hash_slot.store(hval, Ordering::Relaxed);
            }
        }
        crate::os::iosurface::unlock_readwrite(surf_ref);
        let last_epoch_slot = &*(words.add(4).cast::<AtomicU64>());
        let flags_slot = &*(words.add(5).cast::<AtomicU64>());
        let last_seed_slot = &*(words.add(7).cast::<AtomicU64>());
        last_seed_slot.store(crate::os::iosurface::surface_seed(surf_ref) as u64, Ordering::Relaxed);
        last_epoch_slot.store(crate::os::iosurface::sync_epoch(), Ordering::Relaxed);
        flags_slot.fetch_or(1, Ordering::Release);
        crate::os::iosurface::writeback_fallback_surface_ref_now(surf_mut);
    }
}

#[inline]
pub(crate) fn sync_surface_decode_shadow(tex: &ProtocolObject<dyn MTLTexture>) {
    let tex_ptr = tex as *const ProtocolObject<dyn MTLTexture> as *const c_void;
    if DECODE_SHADOW_COUNT.load(Ordering::Acquire) == 0
        || !DECODE_SHADOW_BLOOM.maybe_contains(tex_ptr as usize)
    {
        return;
    }
    let surf_ptr = unsafe {
        objc_getAssociatedObject(
            tex_ptr,
            &SURF_DECODE_SURF_KEY as *const u8 as *const c_void,
        )
    };
    if surf_ptr.is_null() {
        return;
    }
    let meta_ptr = unsafe {
        objc_getAssociatedObject(
            tex_ptr,
            &SURF_DECODE_META_KEY as *const u8 as *const c_void,
        )
    };
    if meta_ptr.is_null() {
        return;
    }
    unsafe {
        let meta = &*(meta_ptr as *const NSMutableData);
        let raw: *mut c_void = msg_send![meta, mutableBytes];
        if raw.is_null() {
            return;
        }
        let words = raw.cast::<u64>();
        let orig_pf = *words.add(0) as usize;
        let w = *words.add(1) as usize;
        let h = *words.add(2) as usize;
        let last_hash_slot = &*(words.add(3).cast::<AtomicU64>());
        let last_epoch_slot = &*(words.add(4).cast::<AtomicU64>());
        let flags_slot = &*(words.add(5).cast::<AtomicU64>());
        let in_flight_slot = &*(words.add(6).cast::<AtomicU64>());
        let flags = flags_slot.load(Ordering::Acquire);
        if in_flight_slot.load(Ordering::Acquire) > 0 {
            return;
        }
        let epoch = crate::os::iosurface::sync_epoch();
        if (flags & 1) != 0 && last_epoch_slot.load(Ordering::Relaxed) == epoch {
            return;
        }
        if w == 0 || h == 0 || w > tex.width() || h > tex.height() {
            return;
        }
        let surf_mut = surf_ptr.cast::<IOSurfaceRef>();
        let (is_fallback, fb_changed) = crate::os::iosurface::sync_fallback_surface_ref(surf_mut);
        let surf_ref = &*surf_mut;
        let last_seed_slot = &*(words.add(7).cast::<AtomicU64>());
        let cur_seed = crate::os::iosurface::surface_seed(surf_ref) as u64;
        if is_fallback
            && !fb_changed
            && (flags & 1) != 0
            && last_seed_slot.load(Ordering::Relaxed) == cur_seed
        {
            last_epoch_slot.store(epoch, Ordering::Relaxed);
            return;
        }
        if !crate::os::iosurface::lock_readonly(surf_ref) {
            return;
        }
        let plane_count = crate::os::iosurface::surface_plane_count(surf_ref);
        let (p0, bpr0, w0, h0) = crate::os::iosurface::surface_plane_info(surf_ref, 0);
        if p0.is_null() || bpr0 == 0 || w0 == 0 || h0 == 0 {
            crate::os::iosurface::unlock_readonly(surf_ref);
            return;
        }
        let cw = w.min(w0);
        let ch = h.min(h0);
        let (p1, bpr1, w1, h1) = if plane_count >= 2 {
            crate::os::iosurface::surface_plane_info(surf_ref, 1)
        } else {
            (std::ptr::null(), 0, 0, 0)
        };

        let mut hval: u64 = 0xcbf29ce484222325;
        if is_xr10_format(orig_pf) {
            let bpp0 = if matches!(orig_pf, 552 | 553) { 8 } else { 4 };
            hval = hash_plane(p0, bpr0, cw * bpp0, ch, hval);
            if matches!(orig_pf, 550 | 551) && !p1.is_null() && bpr1 >= cw && h1 >= ch {
                hval = hash_plane(p1, bpr1, cw, ch, hval);
            }
            if (flags & 1) != 0 && hval == last_hash_slot.load(Ordering::Relaxed) {
                last_epoch_slot.store(epoch, Ordering::Relaxed);
                crate::os::iosurface::unlock_readonly(surf_ref);
                last_seed_slot.store(crate::os::iosurface::surface_seed(surf_ref) as u64, Ordering::Relaxed);
                return;
            }
            let p1_ok = if matches!(orig_pf, 550 | 551) && !p1.is_null() && bpr1 >= cw && h1 >= ch {
                p1
            } else {
                std::ptr::null()
            };
            let decoded = decode_xr10_planes_to_rgba16f(orig_pf, p0, bpr0, p1_ok, bpr1, cw, ch);
            crate::os::iosurface::unlock_readonly(surf_ref);
            last_hash_slot.store(hval, Ordering::Relaxed);
            last_seed_slot.store(crate::os::iosurface::surface_seed(surf_ref) as u64, Ordering::Relaxed);
            last_epoch_slot.store(epoch, Ordering::Relaxed);
            flags_slot.fetch_or(1, Ordering::Release);
            let region = MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize {
                    width: cw,
                    height: ch,
                    depth: 1,
                },
            };
            TextureSpi::replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                tex,
                region,
                0,
                0,
                decoded.as_ptr().cast::<c_void>(),
                (cw * 8) as u64,
                0,
            );
        } else if is_ycbcr_2p_format(orig_pf) {
            hval = hash_plane(p0, bpr0, cw, ch, hval);
            if !p1.is_null() && bpr1 > 0 && h1 > 0 {
                hval = hash_plane(p1, bpr1, (w1 * 2).min(bpr1), h1, hval);
            }
            if (flags & 1) != 0 && hval == last_hash_slot.load(Ordering::Relaxed) {
                last_epoch_slot.store(epoch, Ordering::Relaxed);
                crate::os::iosurface::unlock_readonly(surf_ref);
                last_seed_slot.store(crate::os::iosurface::surface_seed(surf_ref) as u64, Ordering::Relaxed);
                return;
            }
            let fourcc = crate::os::iosurface::surface_pixel_format(surf_ref);
            let decoded = decode_ycbcr_2p_to_bgra8(orig_pf, p0, bpr0, p1, bpr1, w1, h1, fourcc, cw, ch);
            crate::os::iosurface::unlock_readonly(surf_ref);
            last_hash_slot.store(hval, Ordering::Relaxed);
            last_seed_slot.store(crate::os::iosurface::surface_seed(surf_ref) as u64, Ordering::Relaxed);
            last_epoch_slot.store(epoch, Ordering::Relaxed);
            flags_slot.fetch_or(1, Ordering::Release);
            let region = MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize {
                    width: cw,
                    height: ch,
                    depth: 1,
                },
            };
            TextureSpi::replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                tex,
                region,
                0,
                0,
                decoded.as_ptr().cast::<c_void>(),
                (cw * 4) as u64,
                0,
            );
        } else if crate::gpu::astc::backing_pixel_format(orig_pf).is_some() {
            let alloc = crate::os::iosurface::surface_alloc_size(surf_ref);
            let slice = std::slice::from_raw_parts(p0, alloc);
            let sample_len = alloc.min(bpr0.saturating_mul(ch).max(16));
            let mut hv: u64 = 0xcbf29ce484222325;
            let chunks = sample_len / 8;
            for c in 0..chunks {
                let word = std::ptr::read_unaligned(p0.add(c * 8).cast::<u64>());
                hv ^= word;
                hv = hv.wrapping_mul(0x100000001b3);
            }
            if (flags & 1) != 0 && hv == last_hash_slot.load(Ordering::Relaxed) {
                last_epoch_slot.store(epoch, Ordering::Relaxed);
                crate::os::iosurface::unlock_readonly(surf_ref);
                last_seed_slot.store(crate::os::iosurface::surface_seed(surf_ref) as u64, Ordering::Relaxed);
                return;
            }
            let decoded_opt = crate::gpu::astc::decode_region(orig_pf, slice, bpr0, 0, cw, ch, 1);
            crate::os::iosurface::unlock_readonly(surf_ref);
            if let Some((decoded, dst_bpr, _)) = decoded_opt {
                last_hash_slot.store(hv, Ordering::Relaxed);
                last_seed_slot.store(crate::os::iosurface::surface_seed(surf_ref) as u64, Ordering::Relaxed);
                last_epoch_slot.store(epoch, Ordering::Relaxed);
                flags_slot.fetch_or(1, Ordering::Release);
                let region = MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: cw,
                        height: ch,
                        depth: 1,
                    },
                };
                TextureSpi::replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                    tex,
                    region,
                    0,
                    0,
                    decoded.as_ptr().cast::<c_void>(),
                    dst_bpr as u64,
                    0,
                );
            }
        } else {
            crate::os::iosurface::unlock_readonly(surf_ref);
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_luts_match_scalar() {
        for srgb in [false, true] {
            let lut = xr10_to_f16_lut(srgb);
            for c in 0..1024u32 {
                let want = f32_to_f16(decode_xr10_channel(c, srgb));
                assert_eq!(lut[c as usize], want, "srgb={srgb} code={c}");
            }
        }
        let a_lut = xr10_alpha_to_f16_lut();
        for c in 0..1024u32 {
            let want = f32_to_f16(((c as i32 - 384) as f32 * (1.0 / 510.0)).clamp(0.0, 1.0));
            assert_eq!(a_lut[c as usize], want, "alpha code={c}");
        }
        let u8_lut = u8_to_f16_lut();
        for a in 0..256usize {
            assert_eq!(u8_lut[a], f32_to_f16(a as f32 * (1.0 / 255.0)), "u8={a}");
        }
    }

    #[test]
    fn encode_luts_match_scalar() {
        for srgb in [false, true] {
            let lut = f16_to_xr10_lut(srgb);
            for h in 0..65536usize {
                let want = encode_xr10_channel(f16_to_f32(h as u16), srgb) as u16;
                assert_eq!(lut[h], want, "srgb={srgb} h={h:#06x}");
            }
        }
        let a_lut = f16_to_xr10_alpha_lut();
        let a8_lut = f16_to_u8_alpha_lut();
        for h in 0..65536usize {
            let f = f16_to_f32(h as u16);
            let a = if f.is_nan() { f } else { f.clamp(0.0, 1.0) };
            assert_eq!(a_lut[h], encode_xr10_channel(a, false) as u16, "a h={h:#06x}");
            assert_eq!(a8_lut[h], (f.clamp(0.0, 1.0) * 255.0).round() as u8, "a8 h={h:#06x}");
        }
    }
}
