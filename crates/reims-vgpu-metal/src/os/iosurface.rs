//! `IOSurfaceCreate`, the private key externs, CF retain counting.
//!
//! Which keys a dictionary holds, and every check made before `IOSurfaceCreate` (the plane and
//! component counts), are core's (`iosurface::host_device`, the `SurfaceSpec` it builds). Here the
//! spec becomes an `NSMutableDictionary`, key by key in the spec's order, with these `NSNumber`
//! constructors (`numberWithUnsignedLongLong:` for `u64`, `numberWithUnsignedInt:` for `u32`,
//! `numberWithUnsignedChar:` for the component arrays). Each Foundation send is a
//! [`value`] send, which dies at the send if it raises.

use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;

use objc2::AnyThread;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_foundation::{
    NSArray, NSDictionary, NSMutableArray, NSMutableData, NSMutableDictionary, NSNumber, NSString,
};
use objc2_io_surface::{
    IOSurface, IOSurfacePropertyKeyHeight, IOSurfacePropertyKeyPixelFormat,
    IOSurfacePropertyKeyPlaneBase, IOSurfacePropertyKeyPlaneBytesPerElement,
    IOSurfacePropertyKeyPlaneBytesPerRow, IOSurfacePropertyKeyPlaneHeight,
    IOSurfacePropertyKeyPlaneInfo, IOSurfacePropertyKeyPlaneOffset, IOSurfacePropertyKeyPlaneWidth,
    IOSurfacePropertyKeyWidth, IOSurfaceRef,
};
use reims_vgpu_core::host::{HostPtr, PhysicalMemoryRange};
use reims_vgpu_core::num::ToU64;
use reims_vgpu_core::platform::os::surface::{
    BackingPlaneSpec, BackingSurfaceSpec, SurfacePlaneSpec, SurfaceSpec,
};
use reims_vgpu_core::platform::os::vm::KernReturn;
use reims_vgpu_core::platform::{Handle, ObjId, Platform};

use crate::msg::{fatal_send, value};
use crate::platform::MetalPlatform;

/// One CF reference to an `IOSurfaceRef` (core's `Surface`: `retained()` is `CFRetain`, `Drop`
/// is `CFRelease`, except while the thread unwinds or releases an isolated task that died
/// ([`leaks_objects`](reims_vgpu_core::tasks::isolation::life::leaks_objects)): the reference is
/// then leaked, as every platform handle of a dead task's is ([`crate::platform::Obj`]).
///
/// What a dead task holds is its own object over the surface, never the host's: a surface the
/// host lends an isolated task reaches it through a port lookup, another object with a retain
/// count of its own (`lookup_by_port`). So the leak changes no count the host reads. Measured on
/// the M3 Max, macOS 27.0.1 (26A434), 5 rounds: the host's object counts 1 whether the lookup's
/// references are released (2 rounds) or leaked (3), and in every round a new surface over the
/// same pages is made and writes them, with the earlier rounds' leaked lookups alive.
#[derive(Debug)]
pub struct MetalSurface {
    ptr: NonNull<IOSurfaceRef>,
}

// SAFETY: an IOSurfaceRef is a thread-safe CF object, shared across threads.
unsafe impl Send for MetalSurface {}
// SAFETY: as above.
unsafe impl Sync for MetalSurface {}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRetain(cf: *const std::ffi::c_void) -> *const std::ffi::c_void;
    fn CFRelease(cf: *const std::ffi::c_void);
    /// `CFIndex CFGetRetainCount(CFTypeRef)`.
    fn CFGetRetainCount(cf: *const std::ffi::c_void) -> isize;
}

// IOSurface's C API. Declared here rather than taken from objc2-io-surface, whose bindings wrap a
// NULL base address in `NonNull` and take core-foundation types this crate does not link.
#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    /// `IOSurfaceRef IOSurfaceCreate(CFDictionaryRef)`: +1 or NULL.
    fn IOSurfaceCreate(properties: &NSDictionary<NSString, AnyObject>) -> *mut IOSurfaceRef;
    fn IOSurfaceGetPixelFormat(buffer: &IOSurfaceRef) -> u32;
    fn IOSurfaceGetWidth(buffer: &IOSurfaceRef) -> usize;
    fn IOSurfaceGetHeight(buffer: &IOSurfaceRef) -> usize;
    fn IOSurfaceGetBytesPerElement(buffer: &IOSurfaceRef) -> usize;
    fn IOSurfaceGetBytesPerRow(buffer: &IOSurfaceRef) -> usize;
    fn IOSurfaceGetPlaneCount(buffer: &IOSurfaceRef) -> usize;
    fn IOSurfaceGetBaseAddressOfPlane(buffer: &IOSurfaceRef, plane_index: usize) -> *mut c_void;
    fn IOSurfaceGetBytesPerRowOfPlane(buffer: &IOSurfaceRef, plane_index: usize) -> usize;
    fn IOSurfaceGetWidthOfPlane(buffer: &IOSurfaceRef, plane_index: usize) -> usize;
    fn IOSurfaceGetHeightOfPlane(buffer: &IOSurfaceRef, plane_index: usize) -> usize;
    fn IOSurfaceAllowsPixelSizeCasting(buffer: &IOSurfaceRef) -> u8;
    /// SPI, declared here: `extern "C" uint64_t IOSurfaceGetProtectionOptions(IOSurfaceRef)`.
    fn IOSurfaceGetProtectionOptions(buffer: &IOSurfaceRef) -> u64;
    fn IOSurfaceLock(buffer: &IOSurfaceRef, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceUnlock(buffer: &IOSurfaceRef, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceGetBaseAddress(buffer: &IOSurfaceRef) -> *mut c_void;
    fn IOSurfaceGetAllocSize(buffer: &IOSurfaceRef) -> usize;
    fn IOSurfaceGetSeed(buffer: &IOSurfaceRef) -> u32;
    /// `mach_port_t IOSurfaceCreateMachPort(IOSurfaceRef)`: a send right the caller owns.
    fn IOSurfaceCreateMachPort(buffer: &IOSurfaceRef) -> u32;
    /// `IOSurfaceRef IOSurfaceLookupFromMachPort(mach_port_t)`: +1 or NULL.
    fn IOSurfaceLookupFromMachPort(port: u32) -> *mut IOSurfaceRef;

    // The public dictionary keys (`<IOSurface/IOSurfaceRef.h>`), CFStrings toll-free bridged.
    static kIOSurfacePlaneBase: &'static NSString;
    static kIOSurfacePlaneOffset: &'static NSString;
    static kIOSurfacePlaneWidth: &'static NSString;
    static kIOSurfacePlaneHeight: &'static NSString;
    static kIOSurfacePlaneSize: &'static NSString;
    static kIOSurfacePlaneBytesPerRow: &'static NSString;
    static kIOSurfacePlaneBytesPerElement: &'static NSString;
    static kIOSurfacePlaneElementWidth: &'static NSString;
    static kIOSurfacePlaneElementHeight: &'static NSString;
    static kIOSurfacePlaneComponentBitDepths: &'static NSString;
    static kIOSurfacePlaneComponentBitOffsets: &'static NSString;
    static kIOSurfacePlaneComponentNames: &'static NSString;
    static kIOSurfacePlaneComponentTypes: &'static NSString;
    static kIOSurfacePlaneComponentRanges: &'static NSString;
    static kIOSurfacePlaneInfo: &'static NSString;
    static kIOSurfacePixelFormat: &'static NSString;
    static kIOSurfaceOffset: &'static NSString;
    static kIOSurfaceAllocSize: &'static NSString;
    static kIOSurfaceWidth: &'static NSString;
    static kIOSurfaceHeight: &'static NSString;
    static kIOSurfaceBytesPerElement: &'static NSString;
    static kIOSurfaceBytesPerRow: &'static NSString;
    static kIOSurfaceElementWidth: &'static NSString;
    static kIOSurfaceElementHeight: &'static NSString;

    // The keys IOSurface exports but the SDK does not declare, linked by name. Their values are
    // IOSurface's own: `kIOSurfaceClientAddressRanges` is "IOSurfaceAddressRanges",
    // `kIOSurfaceClientDirection` "IOSurfaceDirection" (`private_keys_link`).
    static kIOSurfaceAddressFormat: &'static NSString;
    static kIOSurfaceClientAddressRanges: &'static NSString;
    static kIOSurfaceClientDirection: &'static NSString;
    static kIOSurfacePlaneCompressionFootprint: &'static NSString;
    static kIOSurfacePlaneCompressionType: &'static NSString;
    static kIOSurfacePlaneExtendedPixelsOnBottom: &'static NSString;
    static kIOSurfacePlaneExtendedPixelsOnLeft: &'static NSString;
    static kIOSurfacePlaneExtendedPixelsOnRight: &'static NSString;
    static kIOSurfacePlaneExtendedPixelsOnTop: &'static NSString;
    static kIOSurfaceProtectionOptions: &'static NSString;
}

impl MetalSurface {
    /// Takes over one CF reference to `ptr` that the caller owns (a `Create`/`Copy` result, or
    /// a `CFRetain` the caller made). Dropping the value releases it.
    ///
    /// # Safety
    ///
    /// `ptr` is a live `IOSurfaceRef`, and the caller owns the one reference it hands over (the
    /// retain made after a `+0` getter).
    pub(crate) unsafe fn from_retained(ptr: NonNull<IOSurfaceRef>) -> MetalSurface {
        MetalSurface { ptr }
    }

    /// `CFRetain(ptr)` then [`Self::from_retained`]: a new reference to a `+0` surface.
    ///
    /// # Safety
    ///
    /// `ptr` is a live `IOSurfaceRef` for the duration of the call.
    pub(crate) unsafe fn retain(ptr: NonNull<IOSurfaceRef>) -> MetalSurface {
        // SAFETY: `ptr` is live (the caller's precondition); `CFRetain` returns its argument.
        unsafe { CFRetain(ptr.as_ptr().cast_const().cast()) };
        // SAFETY: the reference just taken is handed over.
        unsafe { MetalSurface::from_retained(ptr) }
    }

    /// The surface, for a call or send that takes an `IOSurfaceRef`.
    pub(crate) fn as_iosurface_ref(&self) -> &IOSurfaceRef {
        // SAFETY: the pointer is a live IOSurfaceRef this value holds one reference to.
        unsafe { self.ptr.as_ref() }
    }
}

impl Drop for MetalSurface {
    /// The one `CFRelease` for the reference this value holds, or nothing while the thread unwinds
    /// or releases an isolated task that died.
    fn drop(&mut self) {
        if reims_vgpu_core::tasks::isolation::life::leaks_objects() {
            return;
        }
        // Remove fallback guest-RAM mappings when the last reference to this IOSurface goes,
        // preventing any recycled IOSurfaceID from ever writing into freed guest physical pages.
        unsafe {
            let cf = self.ptr.as_ptr().cast_const().cast();
            if CFGetRetainCount(cf) == 1 {
                let id = iosurface_get_id(self.as_iosurface_ref());
                remove_fallback_ranges(id, Some(self.ptr.as_ptr() as usize));
            }
            CFRelease(cf);
        }
    }
}

impl Handle for MetalSurface {
    /// `CFRetain`.
    fn clone_ref(&self) -> Self {
        // SAFETY: the pointer is live while `self` holds its reference.
        unsafe { MetalSurface::retain(self.ptr) }
    }
    /// The `IOSurfaceRef`'s address.
    fn id(&self) -> ObjId {
        ObjId(self.ptr.as_ptr().cast::<u8>().addr().to_u64())
    }
}

impl reims_vgpu_core::platform::os::surface::Surface for MetalSurface {
    fn retain_count(&self) -> i64 {
        // SAFETY: a live CF object this value holds a reference to.
        let n = unsafe { CFGetRetainCount(self.ptr.as_ptr().cast_const().cast()) };
        // CFIndex is 64-bit on every target this crate builds (D32).
        i64::try_from(n).unwrap_or(i64::MAX)
    }

    fn pixel_format(&self) -> u32 {
        // SAFETY: a live IOSurfaceRef.
        unsafe { IOSurfaceGetPixelFormat(self.as_iosurface_ref()) }
    }

    fn width(&self) -> u64 {
        // SAFETY: a live IOSurfaceRef.
        (unsafe { IOSurfaceGetWidth(self.as_iosurface_ref()) }).to_u64()
    }

    fn height(&self) -> u64 {
        // SAFETY: a live IOSurfaceRef.
        (unsafe { IOSurfaceGetHeight(self.as_iosurface_ref()) }).to_u64()
    }

    fn bytes_per_element(&self) -> u64 {
        // SAFETY: a live IOSurfaceRef.
        (unsafe { IOSurfaceGetBytesPerElement(self.as_iosurface_ref()) }).to_u64()
    }

    fn bytes_per_row(&self) -> u64 {
        // SAFETY: a live IOSurfaceRef.
        (unsafe { IOSurfaceGetBytesPerRow(self.as_iosurface_ref()) }).to_u64()
    }

    fn plane_count(&self) -> u64 {
        // SAFETY: a live IOSurfaceRef.
        (unsafe { IOSurfaceGetPlaneCount(self.as_iosurface_ref()) }).to_u64()
    }

    fn allows_pixel_size_casting(&self) -> bool {
        // SAFETY: a live IOSurfaceRef.
        (unsafe { IOSurfaceAllowsPixelSizeCasting(self.as_iosurface_ref()) }) != 0
    }

    /// SPI `IOSurfaceGetProtectionOptions`.
    fn protection_options(&self) -> u64 {
        // SAFETY: a live IOSurfaceRef.
        unsafe { IOSurfaceGetProtectionOptions(self.as_iosurface_ref()) }
    }

    fn lock(&self, options: u32) -> KernReturn {
        sync_fallback_surface(self, false);
        // SAFETY: a live IOSurfaceRef; a NULL seed is allowed.
        KernReturn(unsafe { IOSurfaceLock(self.as_iosurface_ref(), options, std::ptr::null_mut()) })
    }

    fn unlock(&self, options: u32) -> KernReturn {
        // SAFETY: a live IOSurfaceRef; a NULL seed is allowed.
        let ret = KernReturn(unsafe {
            IOSurfaceUnlock(self.as_iosurface_ref(), options, std::ptr::null_mut())
        });
        if ret.0 == 0 && (options & 1) == 0 {
            writeback_fallback_surface_on_unlock(self);
        }
        ret
    }

    fn base_address(&self) -> HostPtr {
        // SAFETY: a live IOSurfaceRef.
        HostPtr::from_ptr(unsafe { IOSurfaceGetBaseAddress(self.as_iosurface_ref()) })
    }

    fn alloc_size(&self) -> u64 {
        // SAFETY: a live IOSurfaceRef.
        (unsafe { IOSurfaceGetAllocSize(self.as_iosurface_ref()) }).to_u64()
    }

    /// The port's send right goes once the lookup has returned.
    fn lookup_by_port(&self) -> Option<Self> {
        // SAFETY: a live IOSurfaceRef.
        let port = unsafe { IOSurfaceCreateMachPort(self.as_iosurface_ref()) };
        // SAFETY: any port name is accepted; the result is +1 or NULL.
        let ptr = unsafe { IOSurfaceLookupFromMachPort(port) };
        // SAFETY: the send right IOSurfaceCreateMachPort handed over, in this task's space.
        let _ =
            unsafe { mach2::mach_port::mach_port_deallocate(mach2::traps::mach_task_self(), port) };
        // SAFETY: the lookup's +1 reference, handed over.
        NonNull::new(ptr).map(|p| unsafe { MetalSurface::from_retained(p) })
    }
}

/// A key: one of IOSurface's exported CFString constants.
type Key = &'static NSString;

/// An `NSNumber` as the dictionary's value type.
fn any(n: &NSNumber) -> &AnyObject {
    n.as_ref()
}

/// `[NSMutableDictionary new]`.
fn new_dictionary() -> Retained<NSMutableDictionary<NSString, AnyObject>> {
    value("new", NSMutableDictionary::<NSString, AnyObject>::new)
}

/// `[NSMutableArray new]`.
fn new_array() -> Retained<NSMutableArray<AnyObject>> {
    value("new", NSMutableArray::<AnyObject>::new)
}

/// `[dictionary setObject:object forKey:key]`.
fn set(d: &NSMutableDictionary<NSString, AnyObject>, key: Key, object: &AnyObject) {
    value("setObject:forKey:", || d.insert(key, object));
}

/// `[array addObject:object]`.
fn add(a: &NSMutableArray<AnyObject>, object: &AnyObject) {
    value("addObject:", || a.addObject(object));
}

/// `[dictionary setObject:[NSNumber numberWithUnsignedLongLong:v] forKey:key]`.
fn set_u64(d: &NSMutableDictionary<NSString, AnyObject>, key: Key, v: u64) {
    let n = value("numberWithUnsignedLongLong:", || NSNumber::new_u64(v));
    set(d, key, any(&n));
}

/// `[dictionary setObject:[NSNumber numberWithUnsignedInt:v] forKey:key]`.
fn set_u32(d: &NSMutableDictionary<NSString, AnyObject>, key: Key, v: u32) {
    let n = value("numberWithUnsignedInt:", || NSNumber::new_u32(v));
    set(d, key, any(&n));
}

/// One component array: `[NSNumber numberWithUnsignedChar:…]` per component, in order.
fn component_array(values: impl Iterator<Item = u8>) -> Retained<NSMutableArray<AnyObject>> {
    let a = new_array();
    for v in values {
        let n = value("numberWithUnsignedChar:", || NSNumber::new_u8(v));
        add(&a, any(&n));
    }
    a
}

/// One plane's dictionary under `kIOSurfacePlaneInfo`, for a plane core has checked (component
/// count 0..=4). The element dimensions are already decoded.
fn plane_dictionary(
    plane: &SurfacePlaneSpec,
) -> Retained<NSMutableDictionary<NSString, AnyObject>> {
    let d = new_dictionary();
    // SAFETY (every key read below): IOSurface's exported CFString constants, live for the
    // process.
    unsafe {
        set_u64(&d, kIOSurfacePlaneBase, plane.base);
        set_u64(&d, kIOSurfacePlaneOffset, plane.offset);
        set_u64(&d, kIOSurfacePlaneWidth, plane.width);
        set_u64(&d, kIOSurfacePlaneHeight, plane.height);
        set_u64(&d, kIOSurfacePlaneSize, plane.size);
        set_u64(&d, kIOSurfacePlaneBytesPerRow, plane.bytes_per_row);
        set_u64(&d, kIOSurfacePlaneBytesPerElement, plane.bytes_per_element);
        set_u32(&d, kIOSurfacePlaneElementWidth, plane.element_width);
        set_u32(&d, kIOSurfacePlaneElementHeight, plane.element_height);
        set_u32(
            &d,
            kIOSurfacePlaneCompressionFootprint,
            plane.compression_footprint,
        );
        set_u32(&d, kIOSurfaceAddressFormat, plane.address_format);
        set_u32(&d, kIOSurfacePlaneCompressionType, plane.compression_type);
        set_u32(
            &d,
            kIOSurfacePlaneExtendedPixelsOnLeft,
            plane.extended_pixels_on_left,
        );
        set_u32(
            &d,
            kIOSurfacePlaneExtendedPixelsOnTop,
            plane.extended_pixels_on_top,
        );
        set_u32(
            &d,
            kIOSurfacePlaneExtendedPixelsOnRight,
            plane.extended_pixels_on_right,
        );
        set_u32(
            &d,
            kIOSurfacePlaneExtendedPixelsOnBottom,
            plane.extended_pixels_on_bottom,
        );
        // A plane with no component has none of the five component keys.
        if !plane.components.is_empty() {
            let c = &plane.components;
            // The five arrays filled index by index.
            let depths = component_array(c.iter().map(|x| x.bit_depth));
            let offsets = component_array(c.iter().map(|x| x.bit_offset));
            let names = component_array(c.iter().map(|x| x.name));
            let types = component_array(c.iter().map(|x| x.type_));
            let ranges = component_array(c.iter().map(|x| x.range));
            set(&d, kIOSurfacePlaneComponentBitDepths, depths.as_ref());
            set(&d, kIOSurfacePlaneComponentBitOffsets, offsets.as_ref());
            set(&d, kIOSurfacePlaneComponentNames, names.as_ref());
            set(&d, kIOSurfacePlaneComponentTypes, types.as_ref());
            set(&d, kIOSurfacePlaneComponentRanges, ranges.as_ref());
        }
    }
    d
}

/// `PGPhysicalMemoryRange_t[]` as the bytes of an `NSMutableData` (host-endian `u64` pairs).
fn range_bytes(ranges: &[PhysicalMemoryRange]) -> Vec<u8> {
    let mut v = Vec::with_capacity(ranges.len().saturating_mul(16));
    for r in ranges {
        v.extend_from_slice(&r.physical_address.to_ne_bytes());
        v.extend_from_slice(&r.physical_length.to_ne_bytes());
    }
    v
}

/// The dictionary `IOSurfaceCreate` takes for `spec`. Core's checks (a plane count of 8 or more,
/// a plane whose dictionary fails) and their logs come before, in core.
pub(crate) fn surface_dictionary(
    spec: &SurfaceSpec,
) -> Retained<NSMutableDictionary<NSString, AnyObject>> {
    let d = new_dictionary();
    // SAFETY (every key read below): IOSurface's exported CFString constants.
    unsafe {
        // The plane array first, when there are planes.
        if let Some(planes) = &spec.planes {
            let a = new_array();
            // One dictionary per plane, in order.
            for p in planes {
                add(&a, plane_dictionary(p).as_ref());
            }
            set(&d, kIOSurfacePlaneInfo, a.as_ref());
        }
        set_u32(&d, kIOSurfacePixelFormat, spec.pixel_format);
        set_u64(&d, kIOSurfaceOffset, spec.offset);
        set_u64(&d, kIOSurfaceAllocSize, spec.alloc_size);
        set_u64(&d, kIOSurfaceWidth, spec.width);
        set_u64(&d, kIOSurfaceHeight, spec.height);
        set_u64(&d, kIOSurfaceBytesPerElement, spec.bytes_per_element);
        set_u64(&d, kIOSurfaceBytesPerRow, spec.bytes_per_row);
        set_u32(&d, kIOSurfaceElementWidth, spec.element_width);
        set_u32(&d, kIOSurfaceElementHeight, spec.element_height);
        set_u32(&d, kIOSurfaceAddressFormat, spec.address_format);
        set_u32(&d, kIOSurfacePlaneCompressionType, spec.compression_type);
        set_u32(
            &d,
            kIOSurfacePlaneExtendedPixelsOnLeft,
            spec.extended_pixels_on_left,
        );
        set_u32(
            &d,
            kIOSurfacePlaneExtendedPixelsOnTop,
            spec.extended_pixels_on_top,
        );
        set_u32(
            &d,
            kIOSurfacePlaneExtendedPixelsOnRight,
            spec.extended_pixels_on_right,
        );
        set_u32(
            &d,
            kIOSurfacePlaneExtendedPixelsOnBottom,
            spec.extended_pixels_on_bottom,
        );
        set_u64(&d, kIOSurfaceProtectionOptions, spec.protection_options);
        // Only for a read-only mapping.
        if let Some(direction) = spec.client_direction {
            set_u32(&d, kIOSurfaceClientDirection, direction);
        }
        // Absent for a host-only surface.
        if let Some(ranges) = &spec.client_address_ranges {
            let bytes = range_bytes(ranges);
            let data = value("initWithBytes:length:", || {
                NSMutableData::with_bytes(&bytes)
            });
            set(&d, kIOSurfaceClientAddressRanges, data.as_ref());
        }
    }
    d
}

/// `@(v)` for the `unsigned int` fields: `numberWithUnsignedInt:`.
fn boxed_u32(v: u32) -> Retained<NSNumber> {
    value("numberWithUnsignedInt:", || NSNumber::new_u32(v))
}

/// `@(v)` for the bit-fields that promote to `int`: `numberWithInt:`.
fn boxed_i32(v: i32) -> Retained<NSNumber> {
    value("numberWithInt:", || NSNumber::new_i32(v))
}

/// One `@{…}` of `planeInfo`.
fn backing_plane_dictionary(p: &BackingPlaneSpec) -> Retained<NSDictionary<NSString, AnyObject>> {
    let values = [
        boxed_u32(p.width),
        boxed_u32(p.height),
        boxed_i32(p.bytes_per_element),
        boxed_i32(p.bytes_per_row),
        boxed_u32(p.base),
        boxed_u32(p.offset),
    ];
    // SAFETY: IOSurface's exported NSString constants.
    let keys: [&NSString; 6] = unsafe {
        [
            IOSurfacePropertyKeyPlaneWidth,
            IOSurfacePropertyKeyPlaneHeight,
            IOSurfacePropertyKeyPlaneBytesPerElement,
            IOSurfacePropertyKeyPlaneBytesPerRow,
            IOSurfacePropertyKeyPlaneBase,
            IOSurfacePropertyKeyPlaneOffset,
        ]
    };
    let objects: Vec<&AnyObject> = values.iter().map(|v| any(v)).collect();
    value("initWithObjects:forKeys:count:", || {
        NSDictionary::from_slices(&keys, &objects)
    })
}

/// The properties `initWithProperties:` takes.
pub(crate) fn backing_properties(
    spec: &BackingSurfaceSpec,
) -> Retained<NSDictionary<NSString, AnyObject>> {
    // `planeInfo`, one dictionary per plane, in order
    let plane_dicts: Vec<Retained<NSDictionary<NSString, AnyObject>>> =
        spec.planes.iter().map(backing_plane_dictionary).collect();
    let plane_refs: Vec<&AnyObject> = plane_dicts.iter().map(|d| d.as_ref()).collect();
    let plane_info: Retained<NSArray<AnyObject>> = value("initWithObjects:count:", || {
        NSArray::from_slice(&plane_refs)
    });
    let pixel_format = boxed_u32(spec.pixel_format);
    let width = boxed_u32(spec.width);
    let height = boxed_u32(spec.height);
    // SAFETY: IOSurface's exported NSString constants.
    let keys: [&NSString; 4] = unsafe {
        [
            IOSurfacePropertyKeyPixelFormat,
            IOSurfacePropertyKeyPlaneInfo,
            IOSurfacePropertyKeyWidth,
            IOSurfacePropertyKeyHeight,
        ]
    };
    let objects: [&AnyObject; 4] = [
        any(&pixel_format),
        plane_info.as_ref(),
        any(&width),
        any(&height),
    ];
    value("initWithObjects:forKeys:count:", || {
        NSDictionary::from_slices(&keys, &objects)
    })
}

/// `IOSurfaceCreate` and `[[IOSurface alloc] initWithProperties:]`.
#[derive(Debug, Default)]
pub struct MetalSurfaces;

impl MetalSurfaces {
    /// The process's IoSurfaces.
    pub fn new() -> MetalSurfaces {
        MetalSurfaces
    }

    /// The `-description` of the dictionary `IOSurfaceCreate` refused, for the debug line that
    /// names it: rebuilt from the same spec key by key, as `create` builds it.
    pub fn describe(&self, spec: &SurfaceSpec) -> String {
        use objc2::runtime::NSObjectProtocol;
        let dictionary = surface_dictionary(spec);
        let description: Retained<NSString> = value("description", || {
            // SAFETY: `-description` always returns an NSString (typed NSObject by objc2's
            // runtime trait).
            unsafe { Retained::cast_unchecked(dictionary.description()) }
        });
        crate::msg::string_text(&description)
    }
}

impl reims_vgpu_core::platform::os::surface::IoSurfaces<MetalPlatform> for MetalSurfaces {
    /// The dictionary's description (the inherent [`MetalSurfaces::describe`]).
    fn describe(&self, spec: &SurfaceSpec) -> String {
        MetalSurfaces::describe(self, spec)
    }

    /// `IOSurfaceCreate((CFDictionaryRef)dictionary)`: over the dictionary
    /// [`surface_dictionary`] builds. NULL is `None`, the caller's `kIOReturnBadArgument`. What a
    /// lend of the surface's bytes needs of the spec is recorded
    /// ([`crate::os::surface_bytes`]).
    fn create(&self, spec: &SurfaceSpec) -> Option<<MetalPlatform as Platform>::Surface> {
        let dictionary = surface_dictionary(spec);
        // SAFETY: a live dictionary (toll-free bridged with CFDictionaryRef); the result is +1
        // or NULL.
        let ptr = unsafe { IOSurfaceCreate(&dictionary) };
        if let Some(p) = NonNull::new(ptr) {
            // SAFETY: IOSurfaceCreate's +1 reference, handed over.
            let made = unsafe { MetalSurface::from_retained(p) };
            let id = unsafe { iosurface_get_id(made.as_iosurface_ref()) };
            remove_fallback_ranges(id, None);
            crate::os::surface_bytes::record(&made, Some(spec));
            return Some(made);
        }
        // Fallback on x86_64 macOS hosts where IOSurfaceCreate refuses kIOSurfaceClientAddressRanges:
        // create a host-backed IOSurface with the same geometry/format and copy initial guest bytes.
        if let Some(ranges) = &spec.client_address_ranges {
            let mut fallback = spec.clone();
            fallback.client_address_ranges = None;
            fallback.client_direction = None;
            let dict = surface_dictionary(&fallback);
            let ptr = unsafe { IOSurfaceCreate(&dict) };
            let made = NonNull::new(ptr).map(|p| unsafe { MetalSurface::from_retained(p) })?;
            unsafe {
                if IOSurfaceLock(made.as_iosurface_ref(), 0, std::ptr::null_mut()) == 0 {
                    let base = IOSurfaceGetBaseAddress(made.as_iosurface_ref()) as *mut u8;
                    let alloc_size = IOSurfaceGetAllocSize(made.as_iosurface_ref());
                    if !base.is_null() && alloc_size > 0 {
                        let skip = (spec.offset as usize).min(alloc_size);
                        let cap = alloc_size - skip;
                        let mut src_pos: usize = 0;
                        let mut dst_pos: usize = 0;
                        for r in ranges {
                            let r_len = r.physical_length as usize;
                            let r_end = src_pos.saturating_add(r_len);
                            if r_end > skip && dst_pos < cap {
                                let start_in_r = skip.saturating_sub(src_pos);
                                let avail_in_r = r_len - start_in_r;
                                let n = avail_in_r.min(cap - dst_pos);
                                if r.physical_address != 0 && n > 0 {
                                    let src_ptr = (r.physical_address as usize + start_in_r) as *const u8;
                                    std::ptr::copy_nonoverlapping(src_ptr, base.add(dst_pos), n);
                                }
                                dst_pos += n;
                            }
                            src_pos = r_end;
                            if dst_pos >= cap {
                                break;
                            }
                        }
                    }
                    IOSurfaceUnlock(made.as_iosurface_ref(), 0, std::ptr::null_mut());
                }
            }
            crate::os::surface_bytes::record(&made, Some(&fallback));
            let ro = spec.client_direction.is_some();
            record_fallback_ranges(&made, spec.offset as usize, ranges, ro);
            return Some(made);
        }
        None
    }

    /// `[[IOSurface alloc] initWithProperties:properties]`, not checked for nil. A raise there has
    /// no handler to reach in the contract (`Option`), so it is a death at the send. The record of
    /// a surface gone that had the new one's ID is dropped ([`crate::os::surface_bytes`]).
    fn create_backing(
        &self,
        spec: &BackingSurfaceSpec,
    ) -> Option<<MetalPlatform as Platform>::Surface> {
        let properties = backing_properties(spec);
        let allocated = ManuallyDrop::new(value("alloc", IOSurface::alloc));
        // SAFETY (D34): the closure owns only a `ManuallyDrop` (no drop glue) and borrows the
        // properties; `initWithProperties:` consumes the allocation.
        let surface: Option<Retained<IOSurface>> = fatal_send("initWithProperties:", || {
            IOSurface::initWithProperties(ManuallyDrop::into_inner(allocated), &properties)
        });
        let raw = Retained::into_raw(surface?);
        // SAFETY: an `IOSurface *` is toll-free bridged with `IOSurfaceRef`; `into_raw` hands
        // over the init's +1 reference.
        let made = NonNull::new(raw.cast::<IOSurfaceRef>())
            .map(|p| unsafe { MetalSurface::from_retained(p) })?;
        crate::os::surface_bytes::record(&made, None);
        Some(made)
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use objc2::runtime::AnyObject;
    use reims_vgpu_core::platform::os::surface::{IoSurfaces, Surface, SurfaceComponentSpec};
    use reims_vgpu_core::platform::os::vm::HostVm;

    const BGRA: u32 = u32::from_be_bytes(*b"BGRA");

    /// A 16x16 BGRA host-only surface spec (no planes, no client memory).
    fn host_only() -> SurfaceSpec {
        SurfaceSpec {
            pixel_format: BGRA,
            alloc_size: 16 * 64,
            width: 16,
            height: 16,
            bytes_per_element: 4,
            bytes_per_row: 64,
            element_width: 1,
            element_height: 1,
            ..SurfaceSpec::default()
        }
    }

    /// The number at `key`. (Its `objCType` does not show the constructor: Foundation stores small
    /// values of every unsigned constructor as `q`.)
    fn number(d: &NSDictionary<NSString, AnyObject>, key: &NSString) -> u64 {
        let v = d.objectForKey(key).unwrap();
        v.downcast_ref::<NSNumber>()
            .unwrap()
            .unsignedLongLongValue()
    }

    /// An object known to be a dictionary of NSString keys (every one these tests build).
    fn as_dict(o: &AnyObject) -> &NSDictionary<NSString, AnyObject> {
        let d = o.downcast_ref::<NSDictionary>().unwrap();
        // SAFETY: the dictionaries under test are built with NSString keys.
        unsafe { &*std::ptr::from_ref(d).cast::<NSDictionary<NSString, AnyObject>>() }
    }

    fn has(d: &NSDictionary<NSString, AnyObject>, key: &NSString) -> bool {
        d.objectForKey(key).is_some()
    }

    mod surface_dictionary {
        use super::*;

        /// The surface-mapping-failure debug line's description is the dictionary's
        /// `-description`, keys by their CFString names.
        #[test]
        fn describe_is_the_dictionary_description() {
            let spec = host_only();
            let text = MetalSurfaces::new().describe(&spec);
            use objc2::runtime::NSObjectProtocol;
            let d = surface_dictionary(&spec);
            // SAFETY: `-description` returns an NSString.
            let want: Retained<NSString> = unsafe { Retained::cast_unchecked(d.description()) };
            assert_eq!(text, want.to_string());
            assert!(text.starts_with('{'), "{text}");
            assert!(
                text.contains("IOSurfacePixelFormat = 1111970369;"),
                "{text}"
            );
            assert!(text.contains("IOSurfaceWidth = 16;"), "{text}");
        }

        /// The surface keys and their values
        #[test]
        fn surface_keys_and_number_types() {
            let spec = SurfaceSpec {
                offset: 0x40,
                address_format: 3,
                compression_type: 4,
                extended_pixels_on_left: 5,
                extended_pixels_on_top: 6,
                extended_pixels_on_right: 7,
                extended_pixels_on_bottom: 8,
                protection_options: 0x1_0000_0001,
                element_width: 2,
                element_height: 1 << 3,
                ..host_only()
            };
            let d = surface_dictionary(&spec);
            // SAFETY: IOSurface's exported constants.
            unsafe {
                assert_eq!(number(&d, kIOSurfacePixelFormat), u64::from(BGRA));
                assert_eq!(number(&d, kIOSurfaceOffset), 0x40);
                assert_eq!(number(&d, kIOSurfaceAllocSize), 1024);
                assert_eq!(number(&d, kIOSurfaceWidth), 16);
                assert_eq!(number(&d, kIOSurfaceHeight), 16);
                assert_eq!(number(&d, kIOSurfaceBytesPerElement), 4);
                assert_eq!(number(&d, kIOSurfaceBytesPerRow), 64);
                assert_eq!(number(&d, kIOSurfaceElementWidth), 2);
                assert_eq!(number(&d, kIOSurfaceElementHeight), 8);
                assert_eq!(number(&d, kIOSurfaceAddressFormat), 3);
                assert_eq!(number(&d, kIOSurfacePlaneCompressionType), 4);
                assert_eq!(number(&d, kIOSurfacePlaneExtendedPixelsOnLeft), 5);
                assert_eq!(number(&d, kIOSurfacePlaneExtendedPixelsOnTop), 6);
                assert_eq!(number(&d, kIOSurfacePlaneExtendedPixelsOnRight), 7);
                assert_eq!(number(&d, kIOSurfacePlaneExtendedPixelsOnBottom), 8);
                assert_eq!(number(&d, kIOSurfaceProtectionOptions), 0x1_0000_0001);
                // A host-only, read-write surface with no planes: none of the optional keys.
                assert!(!has(&d, kIOSurfacePlaneInfo));
                assert!(!has(&d, kIOSurfaceClientDirection));
                assert!(!has(&d, kIOSurfaceClientAddressRanges));
                assert_eq!(d.count(), 16);
            }
        }

        /// The private keys link with IOSurface's values
        #[test]
        fn private_keys_link() {
            // SAFETY: IOSurface's exported constants.
            unsafe {
                assert_eq!(
                    kIOSurfaceClientAddressRanges.to_string(),
                    "IOSurfaceAddressRanges"
                );
                assert_eq!(kIOSurfaceClientDirection.to_string(), "IOSurfaceDirection");
                assert_eq!(
                    kIOSurfaceAddressFormat.to_string(),
                    "IOSurfaceAddressFormat"
                );
                assert_eq!(
                    kIOSurfaceProtectionOptions.to_string(),
                    "IOSurfaceProtectionOptions"
                );
                for k in [
                    kIOSurfacePlaneCompressionFootprint,
                    kIOSurfacePlaneCompressionType,
                    kIOSurfacePlaneExtendedPixelsOnBottom,
                    kIOSurfacePlaneExtendedPixelsOnLeft,
                    kIOSurfacePlaneExtendedPixelsOnRight,
                    kIOSurfacePlaneExtendedPixelsOnTop,
                ] {
                    assert!(!k.to_string().is_empty());
                }
            }
        }

        /// readOnly sets kIOSurfaceClientDirection = 2
        #[test]
        fn read_only_direction() {
            let spec = SurfaceSpec {
                client_direction: Some(2),
                ..host_only()
            };
            let d = surface_dictionary(&spec);
            // SAFETY: IOSurface's exported constant.
            assert_eq!(unsafe { number(&d, kIOSurfaceClientDirection) }, 2);
        }

        /// The client ranges are NSData of {address, length} pairs, empty included
        #[test]
        fn client_address_ranges_data() {
            let ranges = vec![
                PhysicalMemoryRange {
                    physical_address: 0x1_2345_c000,
                    physical_length: 0x4000,
                },
                PhysicalMemoryRange {
                    physical_address: 0x2_0000_0000,
                    physical_length: 0x4000,
                },
            ];
            for rs in [ranges, Vec::new()] {
                let spec = SurfaceSpec {
                    client_address_ranges: Some(rs.clone()),
                    ..host_only()
                };
                let d = surface_dictionary(&spec);
                // SAFETY: IOSurface's exported constant.
                let v = d
                    .objectForKey(unsafe { kIOSurfaceClientAddressRanges })
                    .unwrap();
                let data = v.downcast_ref::<NSMutableData>().unwrap();
                assert_eq!(data.to_vec(), range_bytes(&rs));
                assert_eq!(data.length(), rs.len() * 16);
            }
            assert_eq!(
                range_bytes(&[PhysicalMemoryRange {
                    physical_address: 1,
                    physical_length: 2
                }]),
                [1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]
            );
        }
    }

    mod plane_dictionary {
        use super::*;

        fn plane(components: usize) -> SurfacePlaneSpec {
            SurfacePlaneSpec {
                base: 1,
                offset: 2,
                width: 3,
                height: 4,
                size: 5,
                bytes_per_row: 6,
                bytes_per_element: 7,
                element_width: 8,
                element_height: 9,
                compression_footprint: 10,
                address_format: 11,
                compression_type: 12,
                extended_pixels_on_left: 13,
                extended_pixels_on_top: 14,
                extended_pixels_on_right: 15,
                extended_pixels_on_bottom: 16,
                components: (0..components)
                    .map(|i| {
                        let i = u8::try_from(i).unwrap();
                        SurfaceComponentSpec {
                            bit_depth: 8 + i,
                            bit_offset: 8 * i,
                            name: 1 + i,
                            type_: 2 + i,
                            range: 3 + i,
                        }
                    })
                    .collect(),
            }
        }

        /// A plane's keys and number types, in order, under kIOSurfacePlaneInfo
        #[test]
        fn plane_keys() {
            let spec = SurfaceSpec {
                planes: Some(vec![plane(0), plane(4)]),
                ..host_only()
            };
            let d = surface_dictionary(&spec);
            // SAFETY: IOSurface's exported constants.
            unsafe {
                let planes = d.objectForKey(kIOSurfacePlaneInfo).unwrap();
                let planes = planes.downcast_ref::<NSMutableArray<AnyObject>>().unwrap();
                assert_eq!(planes.count(), 2);
                let p0 = planes.objectAtIndex(0);
                let p0 = as_dict(&p0);
                let expect: [(Key, u64); 16] = [
                    (kIOSurfacePlaneBase, 1),
                    (kIOSurfacePlaneOffset, 2),
                    (kIOSurfacePlaneWidth, 3),
                    (kIOSurfacePlaneHeight, 4),
                    (kIOSurfacePlaneSize, 5),
                    (kIOSurfacePlaneBytesPerRow, 6),
                    (kIOSurfacePlaneBytesPerElement, 7),
                    (kIOSurfacePlaneElementWidth, 8),
                    (kIOSurfacePlaneElementHeight, 9),
                    (kIOSurfacePlaneCompressionFootprint, 10),
                    (kIOSurfaceAddressFormat, 11),
                    (kIOSurfacePlaneCompressionType, 12),
                    (kIOSurfacePlaneExtendedPixelsOnLeft, 13),
                    (kIOSurfacePlaneExtendedPixelsOnTop, 14),
                    (kIOSurfacePlaneExtendedPixelsOnRight, 15),
                    (kIOSurfacePlaneExtendedPixelsOnBottom, 16),
                ];
                for (k, v) in expect {
                    assert_eq!(number(p0, k), v, "{k}");
                }
                // No components: none of the five arrays.
                assert_eq!(p0.count(), 16);
                assert!(!has(p0, kIOSurfacePlaneComponentBitDepths));

                let p1 = planes.objectAtIndex(1);
                let p1 = as_dict(&p1);
                assert_eq!(p1.count(), 21);
                let arrays: [(Key, [u8; 4]); 5] = [
                    (kIOSurfacePlaneComponentBitDepths, [8, 9, 10, 11]),
                    (kIOSurfacePlaneComponentBitOffsets, [0, 8, 16, 24]),
                    (kIOSurfacePlaneComponentNames, [1, 2, 3, 4]),
                    (kIOSurfacePlaneComponentTypes, [2, 3, 4, 5]),
                    (kIOSurfacePlaneComponentRanges, [3, 4, 5, 6]),
                ];
                for (k, want) in arrays {
                    let a = p1.objectForKey(k).unwrap();
                    let a = a.downcast_ref::<NSMutableArray<AnyObject>>().unwrap();
                    assert_eq!(a.count(), 4);
                    for (i, w) in want.iter().enumerate() {
                        let n = a.objectAtIndex(i);
                        let n = n.downcast_ref::<NSNumber>().unwrap();
                        assert_eq!(n.unsignedCharValue(), *w);
                    }
                }
            }
        }
    }

    mod create {
        use super::*;

        /// IOSurfaceCreate gives one reference and the getters read the surface
        #[test]
        fn host_only_surface_and_getters() {
            let s = MetalSurfaces::new().create(&host_only()).unwrap();
            assert_eq!(s.retain_count(), 1);
            assert_eq!(s.pixel_format(), BGRA);
            assert_eq!(s.width(), 16);
            assert_eq!(s.height(), 16);
            assert_eq!(s.bytes_per_element(), 4);
            assert_eq!(s.bytes_per_row(), 64);
            assert_eq!(s.plane_count(), 0);
            assert!(s.alloc_size() >= 1024);
            assert_eq!(s.protection_options(), 0);
            let _ = s.allows_pixel_size_casting();
            assert_eq!(s.id().0, s.ptr.as_ptr().addr().to_u64());
        }

        /// retained() is one CFRetain, drop one CFRelease (the count is guest-visible)
        #[test]
        fn retain_and_release_count() {
            let s = MetalSurfaces::new().create(&host_only()).unwrap();
            let t = s.clone_ref();
            assert_eq!(s.id(), t.id());
            assert_eq!(s.retain_count(), 2);
            drop(t);
            assert_eq!(s.retain_count(), 1);
        }

        /// lookup_by_port is another object over the same surface, with a retain count of its
        /// own: what holds it never counts on the original
        #[test]
        fn a_port_lookup_is_another_object() {
            let s = MetalSurfaces::new().create(&host_only()).unwrap();
            let t = s.lookup_by_port().unwrap();
            assert_ne!(s.id(), t.id());
            let held = t.clone_ref();
            assert_eq!((s.retain_count(), t.retain_count()), (1, 2));
            assert_eq!(s.base_address(), t.base_address());
            assert_eq!(t.alloc_size(), s.alloc_size());
            drop((t, held));
            assert_eq!(s.retain_count(), 1);
        }

        /// A reference an isolated task's death unwinds past, or that the release of a task that
        /// died drops, is leaked, as every platform handle of the task's is; one the task's work
        /// drops is released
        #[test]
        fn a_dead_tasks_unwind_leaks_its_surface_references() {
            use reims_vgpu_core::raise::death::{DeathKind, DeathSite};
            use reims_vgpu_core::tasks::isolation::TaskLife;

            let s = MetalSurfaces::new().create(&host_only()).unwrap();
            let life = TaskLife::new();
            assert_eq!(life.run(|| drop(s.clone_ref())), Some(()));
            assert_eq!(s.retain_count(), 1);
            let r: Option<()> = life.run(|| {
                let _held = s.clone_ref();
                reims_vgpu_core::fatal!(DeathSite {
                    kind: DeathKind::Abort,
                    file: "iosurface.test",
                    line: 0,
                })
            });
            assert_eq!(r, None);
            assert_eq!(s.retain_count(), 2);
            assert_eq!(life.releasing(|| drop(s.clone_ref())), Some(()));
            assert_eq!(s.retain_count(), 3);
        }

        /// IOSurfaceLock/Unlock and the test pattern writes through the base address
        #[test]
        fn lock_base_address_unlock() {
            let s = MetalSurfaces::new().create(&host_only()).unwrap();
            assert_eq!(s.lock(0), KernReturn::SUCCESS);
            let base = s.base_address();
            assert!(!base.is_null());
            // The test pattern on the first word. SAFETY: the locked surface's own memory, at least
            // alloc_size bytes.
            unsafe { base.as_ptr::<u64>().write_volatile(0x1122) };
            assert_eq!(unsafe { base.as_ptr::<u64>().read_volatile() }, 0x1122);
            assert_eq!(s.unlock(0), KernReturn::SUCCESS);
        }

        /// A dictionary IOSurface refuses is NULL, None (the caller's BadArgument)
        #[test]
        fn refused_dictionary_is_none() {
            let spec = SurfaceSpec {
                width: u64::MAX,
                height: u64::MAX,
                ..host_only()
            };
            assert!(MetalSurfaces::new().create(&spec).is_none());
        }

        /// A surface over client memory (kIOSurfaceClientAddressRanges) aliases it
        #[test]
        fn client_memory_surface_aliases_the_pages() {
            let vm = crate::os::vm::MetalVm::new();
            let page = vm.page_size();
            let mem = vm.allocate_anywhere(page).unwrap();
            let spec = SurfaceSpec {
                alloc_size: page,
                width: 16,
                height: 16,
                client_address_ranges: Some(vec![PhysicalMemoryRange {
                    physical_address: mem.addr().to_u64(),
                    physical_length: page,
                }]),
                ..host_only()
            };
            let s = MetalSurfaces::new().create(&spec).unwrap();
            assert_eq!(s.retain_count(), 1);
            assert_eq!(s.lock(0), KernReturn::SUCCESS);
            let base = s.base_address();
            // SAFETY: the locked surface's memory, one page.
            unsafe { base.as_ptr::<u8>().write_volatile(0x5a) };
            assert_eq!(s.unlock(0), KernReturn::SUCCESS);
            // SAFETY: the test's own page.
            assert_eq!(unsafe { mem.as_ptr::<u8>().read_volatile() }, 0x5a);
            drop(s);
            vm.deallocate(mem, page);
        }
    }

    mod create_backing {
        use super::*;

        fn backing() -> BackingSurfaceSpec {
            BackingSurfaceSpec {
                pixel_format: BGRA,
                planes: vec![BackingPlaneSpec {
                    width: 16,
                    height: 8,
                    bytes_per_element: 4,
                    bytes_per_row: 64,
                    base: 0,
                    offset: 0,
                }],
                width: 16,
                height: 8,
            }
        }

        /// The properties literal's keys and values
        #[test]
        fn properties_literal() {
            let d = backing_properties(&backing());
            // SAFETY: IOSurface's exported constants.
            unsafe {
                assert_eq!(d.count(), 4);
                assert_eq!(number(&d, IOSurfacePropertyKeyPixelFormat), u64::from(BGRA));
                assert_eq!(number(&d, IOSurfacePropertyKeyWidth), 16);
                assert_eq!(number(&d, IOSurfacePropertyKeyHeight), 8);
                let planes = d.objectForKey(IOSurfacePropertyKeyPlaneInfo).unwrap();
                let planes = planes.downcast_ref::<NSArray<AnyObject>>().unwrap();
                assert_eq!(planes.count(), 1);
                let p = planes.objectAtIndex(0);
                let p = as_dict(&p);
                assert_eq!(p.count(), 6);
                assert_eq!(number(p, IOSurfacePropertyKeyPlaneWidth), 16);
                assert_eq!(number(p, IOSurfacePropertyKeyPlaneHeight), 8);
                assert_eq!(number(p, IOSurfacePropertyKeyPlaneBytesPerElement), 4);
                assert_eq!(number(p, IOSurfacePropertyKeyPlaneBytesPerRow), 64);
                assert_eq!(number(p, IOSurfacePropertyKeyPlaneBase), 0);
                assert_eq!(number(p, IOSurfacePropertyKeyPlaneOffset), 0);
            }
        }

        /// [[IOSurface alloc] initWithProperties:] gives one reference to a planar surface
        #[test]
        fn backing_surface() {
            let s = MetalSurfaces::new().create_backing(&backing()).unwrap();
            assert_eq!(s.retain_count(), 1);
            assert_eq!(s.pixel_format(), BGRA);
            assert_eq!(s.width(), 16);
            assert_eq!(s.height(), 8);
            assert_eq!(s.plane_count(), 1);
        }

        /// Properties IOSurface refuses are nil (not checked)
        #[test]
        fn refused_properties_are_nil() {
            let spec = BackingSurfaceSpec {
                width: u32::MAX,
                height: u32::MAX,
                planes: vec![BackingPlaneSpec {
                    width: u32::MAX,
                    height: u32::MAX,
                    bytes_per_element: 4,
                    bytes_per_row: 64,
                    base: 0,
                    offset: 0,
                }],
                ..backing()
            };
            assert!(MetalSurfaces::new().create_backing(&spec).is_none());
        }
    }
}


const MAX_FALLBACK_WRITEBACK_BYTES: usize = 64 * 1024 * 1024;

/// 4096-bit lock-free atomic pointer bloom filter (512 bytes, fits in L1 cache).
/// Guarantees zero false negatives: every pointer inserted via `insert()` is always
/// reported by `maybe_contains()`. Used to skip global libobjc `objc_getAssociatedObject`
/// locks for the ~99% of Metal textures that carry no fallback/shadow metadata.
pub(crate) struct PtrBloom {
    bits: [std::sync::atomic::AtomicU64; 64],
}

impl PtrBloom {
    pub(crate) const fn new() -> Self {
        Self {
            bits: [const { std::sync::atomic::AtomicU64::new(0) }; 64],
        }
    }

    #[inline]
    fn hashes(ptr: usize) -> (usize, u64, usize, u64) {
        let mut x = (ptr as u64).wrapping_shr(4);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        let b1 = (x & 4095) as usize;
        let b2 = ((x >> 12) & 4095) as usize;
        (b1 >> 6, 1u64 << (b1 & 63), b2 >> 6, 1u64 << (b2 & 63))
    }

    #[inline]
    pub(crate) fn insert(&self, ptr: usize) {
        let (w1, m1, w2, m2) = Self::hashes(ptr);
        self.bits[w1].fetch_or(m1, std::sync::atomic::Ordering::Release);
        self.bits[w2].fetch_or(m2, std::sync::atomic::Ordering::Release);
    }

    #[inline]
    pub(crate) fn maybe_contains(&self, ptr: usize) -> bool {
        let (w1, m1, w2, m2) = Self::hashes(ptr);
        (self.bits[w1].load(std::sync::atomic::Ordering::Relaxed) & m1) != 0
            && (self.bits[w2].load(std::sync::atomic::Ordering::Relaxed) & m2) != 0
    }
}

struct FallbackEntry {
    owner_ptr: usize,
    skip: usize,
    ranges: Vec<PhysicalMemoryRange>,
    in_flight_writes: std::sync::atomic::AtomicU32,
    read_only: bool,
    last_synced_epoch: std::sync::atomic::AtomicU64,
}

static FALLBACK_RANGES: std::sync::OnceLock<
    std::sync::RwLock<std::collections::HashMap<u32, FallbackEntry>>,
> = std::sync::OnceLock::new();
static FALLBACK_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

static PENDING_WRITEBACK: std::sync::OnceLock<
    reims_vgpu_core::sync::Mutex<std::collections::HashMap<usize, Vec<MetalSurface>>>,
> = std::sync::OnceLock::new();
static PENDING_WB_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

static ENCODER_CB_MAP: std::sync::OnceLock<
    std::sync::RwLock<std::collections::HashMap<usize, usize>>,
> = std::sync::OnceLock::new();

static ASSOCIATED_SURFACE_BLOOM: PtrBloom = PtrBloom::new();
static ASSOCIATED_SURFACE_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

static SYNC_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub(crate) fn sync_epoch() -> u64 {
    SYNC_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

pub(crate) fn bump_sync_epoch() {
    SYNC_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

pub(crate) unsafe fn lock_readonly(s: &IOSurfaceRef) -> bool {
    unsafe { IOSurfaceLock(s, 1, std::ptr::null_mut()) == 0 }
}

pub(crate) unsafe fn unlock_readonly(s: &IOSurfaceRef) {
    unsafe {
        IOSurfaceUnlock(s, 1, std::ptr::null_mut());
    }
}

pub(crate) unsafe fn lock_readwrite(s: &IOSurfaceRef) -> bool {
    unsafe { IOSurfaceLock(s, 0, std::ptr::null_mut()) == 0 }
}

pub(crate) unsafe fn unlock_readwrite(s: &IOSurfaceRef) {
    unsafe {
        IOSurfaceUnlock(s, 0, std::ptr::null_mut());
    }
}

pub(crate) unsafe fn surface_plane_info_mut(
    s: &IOSurfaceRef,
    plane: usize,
) -> (*mut u8, usize, usize, usize) {
    unsafe {
        if IOSurfaceGetPlaneCount(s) == 0 {
            if plane > 0 {
                return (std::ptr::null_mut(), 0, 0, 0);
            }
            (
                IOSurfaceGetBaseAddress(s).cast::<u8>(),
                IOSurfaceGetBytesPerRow(s),
                IOSurfaceGetWidth(s),
                IOSurfaceGetHeight(s),
            )
        } else {
            (
                IOSurfaceGetBaseAddressOfPlane(s, plane).cast::<u8>(),
                IOSurfaceGetBytesPerRowOfPlane(s, plane),
                IOSurfaceGetWidthOfPlane(s, plane),
                IOSurfaceGetHeightOfPlane(s, plane),
            )
        }
    }
}

pub(crate) unsafe fn surface_plane_count(s: &IOSurfaceRef) -> usize {
    unsafe { IOSurfaceGetPlaneCount(s) }
}

pub(crate) unsafe fn surface_pixel_format(s: &IOSurfaceRef) -> u32 {
    unsafe { IOSurfaceGetPixelFormat(s) }
}


pub(crate) unsafe fn surface_alloc_size(s: &IOSurfaceRef) -> usize {
    unsafe { IOSurfaceGetAllocSize(s) }
}

pub(crate) unsafe fn surface_seed(s: &IOSurfaceRef) -> u32 {
    unsafe { IOSurfaceGetSeed(s) }
}

pub(crate) unsafe fn surface_plane_info(
    s: &IOSurfaceRef,
    plane: usize,
) -> (*const u8, usize, usize, usize) {
    unsafe {
        if IOSurfaceGetPlaneCount(s) == 0 {
            if plane > 0 {
                return (std::ptr::null(), 0, 0, 0);
            }
            (
                IOSurfaceGetBaseAddress(s).cast::<u8>(),
                IOSurfaceGetBytesPerRow(s),
                IOSurfaceGetWidth(s),
                IOSurfaceGetHeight(s),
            )
        } else {
            (
                IOSurfaceGetBaseAddressOfPlane(s, plane).cast::<u8>(),
                IOSurfaceGetBytesPerRowOfPlane(s, plane),
                IOSurfaceGetWidthOfPlane(s, plane),
                IOSurfaceGetHeightOfPlane(s, plane),
            )
        }
    }
}

pub(crate) fn register_encoder_cb(enc_ptr: usize, cb_key: usize) {
    let map = ENCODER_CB_MAP
        .get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()));
    if let Ok(mut guard) = map.write() {
        guard.insert(enc_ptr, cb_key);
    }
}

pub(crate) fn lookup_encoder_cb(enc_ptr: usize) -> Option<usize> {
    ENCODER_CB_MAP.get()?.read().ok()?.get(&enc_ptr).copied()
}

pub(crate) fn unregister_encoder_cb(enc_ptr: usize) {
    if let Some(map) = ENCODER_CB_MAP.get() {
        if let Ok(mut guard) = map.write() {
            guard.remove(&enc_ptr);
        }
    }
}

pub(crate) fn resolve_texture_surface(
    tex: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLTexture>,
) -> *mut IOSurfaceRef {
    let assoc = associated_surface(tex as *const _ as *const std::ffi::c_void);
    if !assoc.is_null() {
        return assoc;
    }
    let direct = crate::spi::methods::TextureSpi::iosurface(tex);
    if !direct.is_null() {
        return direct;
    }
    crate::gpu::xr10::associated_decode_surface(tex)
}

pub(crate) fn is_fallback_surface(ios: *mut IOSurfaceRef) -> bool {
    if FALLBACK_COUNT.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return false;
    }
    let Some(ios_ref) = (unsafe { ios.as_ref() }) else {
        return false;
    };
    let Some(map) = FALLBACK_RANGES.get() else {
        return false;
    };
    let id = unsafe { iosurface_get_id(ios_ref) };
    map.read().is_ok_and(|g| g.contains_key(&id))
}

#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    #[link_name = "IOSurfaceGetID"]
    fn iosurface_get_id(buffer: &IOSurfaceRef) -> u32;
}

fn record_fallback_ranges(
    made: &MetalSurface,
    offset: usize,
    ranges: &[PhysicalMemoryRange],
    read_only: bool,
) {
    let ios_ref = made.as_iosurface_ref();
    let id = unsafe { iosurface_get_id(ios_ref) };
    let owner_ptr = ios_ref as *const IOSurfaceRef as usize;
    let map = FALLBACK_RANGES
        .get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()));
    if let Ok(mut guard) = map.write() {
        let existed = guard
            .insert(
                id,
                FallbackEntry {
                    owner_ptr,
                    skip: offset,
                    ranges: ranges.to_vec(),
                    in_flight_writes: std::sync::atomic::AtomicU32::new(0),
                    read_only,
                    last_synced_epoch: std::sync::atomic::AtomicU64::new(0),
                },
            )
            .is_some();
        if !existed {
            FALLBACK_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }
}

fn remove_fallback_ranges(id: u32, owner_ptr: Option<usize>) {
    if FALLBACK_COUNT.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return;
    }
    let Some(map) = FALLBACK_RANGES.get() else {
        return;
    };
    if let Ok(mut guard) = map.write() {
        let matches = match (guard.get(&id), owner_ptr) {
            (Some(_), None) => true,
            (Some(e), Some(addr)) => e.owner_ptr == addr,
            (None, _) => false,
        };
        if matches && guard.remove(&id).is_some() {
            FALLBACK_COUNT.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        }
    }
}

fn writeback_fallback_surface_on_unlock(surface: &MetalSurface) {
    if FALLBACK_COUNT.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return;
    }
    let Some(map) = FALLBACK_RANGES.get() else {
        return;
    };
    let ios_ref = surface.as_iosurface_ref();
    let alloc_size = unsafe { IOSurfaceGetAllocSize(ios_ref) };
    if alloc_size == 0 || alloc_size > MAX_FALLBACK_WRITEBACK_BYTES {
        return;
    }
    let id = unsafe { iosurface_get_id(ios_ref) };
    let cloned = map.read().ok().and_then(|guard| {
        guard
            .get(&id)
            .filter(|e| {
                !e.read_only
                    && e.in_flight_writes.load(std::sync::atomic::Ordering::Acquire) == 0
            })
            .map(|e| (e.skip, e.ranges.clone()))
    });
    if let Some((skip, ranges)) = cloned {
        copy_surface_to_guest_ranges_ref(ios_ref, skip, &ranges);
        if let Ok(guard) = map.read() {
            if let Some(entry) = guard.get(&id) {
                entry
                    .last_synced_epoch
                    .store(0, std::sync::atomic::Ordering::Release);
            }
        }
        bump_sync_epoch();
    }
}

fn copy_guest_ranges_to_surface_ref(
    surface: &IOSurfaceRef,
    skip: usize,
    ranges: &[PhysicalMemoryRange],
) -> bool {
    unsafe {
        let mut dirty = false;
        if IOSurfaceLock(surface, 1, std::ptr::null_mut()) == 0 {
            let base = IOSurfaceGetBaseAddress(surface) as *const u8;
            let alloc_size = IOSurfaceGetAllocSize(surface);
            if !base.is_null() && alloc_size > 0 {
                let skip = skip.min(alloc_size);
                let cap = alloc_size - skip;
                let mut src_pos: usize = 0;
                let mut dst_pos: usize = 0;
                for r in ranges {
                    let r_len = r.physical_length as usize;
                    let r_end = src_pos.saturating_add(r_len);
                    if r_end > skip && dst_pos < cap {
                        let start_in_r = skip.saturating_sub(src_pos);
                        let avail_in_r = r_len - start_in_r;
                        let n = avail_in_r.min(cap - dst_pos);
                        if r.physical_address != 0 && n > 0 {
                            let src_slice = std::slice::from_raw_parts(
                                (r.physical_address as usize + start_in_r) as *const u8,
                                n,
                            );
                            let dst_slice = std::slice::from_raw_parts(base.add(dst_pos), n);
                            if src_slice != dst_slice {
                                dirty = true;
                                break;
                            }
                        }
                        dst_pos += n;
                    }
                    src_pos = r_end;
                    if dst_pos >= cap {
                        break;
                    }
                }
            }
            IOSurfaceUnlock(surface, 1, std::ptr::null_mut());
        } else {
            dirty = true;
        }
        if !dirty {
            return false;
        }
        if IOSurfaceLock(surface, 0, std::ptr::null_mut()) == 0 {
            let base = IOSurfaceGetBaseAddress(surface) as *mut u8;
            let alloc_size = IOSurfaceGetAllocSize(surface);
            if !base.is_null() && alloc_size > 0 {
                let skip = skip.min(alloc_size);
                let cap = alloc_size - skip;
                let mut src_pos: usize = 0;
                let mut dst_pos: usize = 0;
                for r in ranges {
                    let r_len = r.physical_length as usize;
                    let r_end = src_pos.saturating_add(r_len);
                    if r_end > skip && dst_pos < cap {
                        let start_in_r = skip.saturating_sub(src_pos);
                        let avail_in_r = r_len - start_in_r;
                        let n = avail_in_r.min(cap - dst_pos);
                        if r.physical_address != 0 && n > 0 {
                            let src_slice = std::slice::from_raw_parts(
                                (r.physical_address as usize + start_in_r) as *const u8,
                                n,
                            );
                            let dst_slice = std::slice::from_raw_parts_mut(base.add(dst_pos), n);
                            const CHUNK: usize = 4096;
                            let mut off = 0usize;
                            while off < n {
                                let end = (off + CHUNK).min(n);
                                if src_slice[off..end] != dst_slice[off..end] {
                                    dst_slice[off..end].copy_from_slice(&src_slice[off..end]);
                                }
                                off = end;
                            }
                        }
                        dst_pos += n;
                    }
                    src_pos = r_end;
                    if dst_pos >= cap {
                        break;
                    }
                }
            }
            IOSurfaceUnlock(surface, 0, std::ptr::null_mut());
            return true;
        }
        false
    }
}

fn copy_surface_to_guest_ranges_ref(
    surface: &IOSurfaceRef,
    skip: usize,
    ranges: &[PhysicalMemoryRange],
) {
    unsafe {
        if IOSurfaceLock(surface, 1, std::ptr::null_mut()) == 0 {
            let base = IOSurfaceGetBaseAddress(surface) as *const u8;
            let alloc_size = IOSurfaceGetAllocSize(surface);
            if !base.is_null() && alloc_size > 0 && alloc_size <= MAX_FALLBACK_WRITEBACK_BYTES {
                let skip = skip.min(alloc_size);
                let cap = alloc_size - skip;
                let mut dst_pos: usize = 0;
                let mut src_pos: usize = 0;
                for r in ranges {
                    let r_len = r.physical_length as usize;
                    let r_end = dst_pos.saturating_add(r_len);
                    if r_end > skip && src_pos < cap {
                        let start_in_r = skip.saturating_sub(dst_pos);
                        let avail_in_r = r_len - start_in_r;
                        let n = avail_in_r.min(cap - src_pos);
                        if r.physical_address != 0 && n > 0 {
                            let src_slice = std::slice::from_raw_parts(base.add(src_pos), n);
                            let dst_slice = std::slice::from_raw_parts_mut(
                                (r.physical_address as usize + start_in_r) as *mut u8,
                                n,
                            );
                            const CHUNK: usize = 4096;
                            let mut off = 0usize;
                            while off < n {
                                let end = (off + CHUNK).min(n);
                                if src_slice[off..end] != dst_slice[off..end] {
                                    dst_slice[off..end].copy_from_slice(&src_slice[off..end]);
                                }
                                off = end;
                            }
                        }
                        src_pos += n;
                    }
                    dst_pos = r_end;
                    if src_pos >= cap {
                        break;
                    }
                }
            }
            IOSurfaceUnlock(surface, 1, std::ptr::null_mut());
        }
    }
}

pub(crate) fn mark_fallback_surface_gpu_written(_ios: *mut IOSurfaceRef) {
    // Tracked balanced 1-for-1 via in_flight_writes in queue_fallback_writeback / run_fallback_writebacks.
}

pub(crate) fn queue_fallback_writeback(cb_key: usize, ios: *mut IOSurfaceRef) {
    if FALLBACK_COUNT.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return;
    }
    let Some(nn) = NonNull::new(ios) else {
        return;
    };
    let ios_ref = unsafe { nn.as_ref() };
    let alloc_size = unsafe { IOSurfaceGetAllocSize(ios_ref) };
    if alloc_size == 0 || alloc_size > MAX_FALLBACK_WRITEBACK_BYTES {
        return;
    }
    let Some(map) = FALLBACK_RANGES.get() else {
        return;
    };
    let id = unsafe { iosurface_get_id(ios_ref) };
    let eligible = map
        .read()
        .is_ok_and(|guard| matches!(guard.get(&id), Some(e) if !e.read_only));
    if !eligible {
        return;
    }
    let retained = unsafe { MetalSurface::retain(nn) };
    let pending = PENDING_WRITEBACK
        .get_or_init(|| reims_vgpu_core::sync::Mutex::new(std::collections::HashMap::new()));
    let added = {
        let mut guard = pending.lock();
        let list = guard.entry(cb_key).or_default();
        if !list
            .iter()
            .any(|s| unsafe { iosurface_get_id(s.as_iosurface_ref()) } == id)
        {
            list.push(retained);
            PENDING_WB_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
            true
        } else {
            false
        }
    };
    if added {
        if let Ok(guard) = map.read() {
            if let Some(entry) = guard.get(&id) {
                entry
                    .in_flight_writes
                    .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            }
        }
    }
}

pub(crate) fn has_fallback_writebacks(cb_key: usize) -> bool {
    if PENDING_WB_COUNT.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return false;
    }
    let Some(pending) = PENDING_WRITEBACK.get() else {
        return false;
    };
    pending
        .lock()
        .get(&cb_key)
        .is_some_and(|v| !v.is_empty())
}

pub(crate) fn take_fallback_writebacks(cb_key: usize) -> Vec<MetalSurface> {
    if PENDING_WB_COUNT.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return Vec::new();
    }
    let Some(pending) = PENDING_WRITEBACK.get() else {
        return Vec::new();
    };
    let removed = pending.lock().remove(&cb_key).unwrap_or_default();
    if !removed.is_empty() {
        PENDING_WB_COUNT.fetch_sub(removed.len(), std::sync::atomic::Ordering::AcqRel);
    }
    removed
}

pub(crate) fn run_fallback_writebacks(surfaces: &[MetalSurface]) {
    let Some(map) = FALLBACK_RANGES.get() else {
        return;
    };
    for surface in surfaces {
        let ios_ref = surface.as_iosurface_ref();
        let id = unsafe { iosurface_get_id(ios_ref) };
        let cloned = map.read().ok().and_then(|guard| {
            guard
                .get(&id)
                .filter(|e| !e.read_only)
                .map(|e| (e.skip, e.ranges.clone()))
        });
        if let Some((skip, ranges)) = cloned {
            copy_surface_to_guest_ranges_ref(ios_ref, skip, &ranges);
        }
        if let Ok(guard) = map.read() {
            if let Some(entry) = guard.get(&id) {
                let _ = entry.in_flight_writes.try_update(
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Relaxed,
                    |v| Some(v.saturating_sub(1)),
                );
                entry
                    .last_synced_epoch
                    .store(0, std::sync::atomic::Ordering::Release);
            }
        }
    }
    bump_sync_epoch();
}

pub(crate) fn flush_cb_writebacks(cb_key: usize) {
    crate::gpu::xr10::flush_xr10_writebacks(cb_key);
    let wbs = take_fallback_writebacks(cb_key);
    if !wbs.is_empty() {
        run_fallback_writebacks(&wbs);
    }
}

pub(crate) fn writeback_fallback_surface_ref_now(ios: *mut IOSurfaceRef) {
    if FALLBACK_COUNT.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return;
    }
    let Some(ios_ref) = (unsafe { ios.as_ref() }) else {
        return;
    };
    let alloc_size = unsafe { IOSurfaceGetAllocSize(ios_ref) };
    if alloc_size == 0 || alloc_size > MAX_FALLBACK_WRITEBACK_BYTES {
        return;
    }
    let Some(map) = FALLBACK_RANGES.get() else {
        return;
    };
    let id = unsafe { iosurface_get_id(ios_ref) };
    let cloned = map.read().ok().and_then(|guard| {
        guard
            .get(&id)
            .filter(|e| {
                !e.read_only
                    && e.in_flight_writes.load(std::sync::atomic::Ordering::Acquire) == 0
            })
            .map(|e| (e.skip, e.ranges.clone()))
    });
    if let Some((skip, ranges)) = cloned {
        copy_surface_to_guest_ranges_ref(ios_ref, skip, &ranges);
        if let Ok(guard) = map.read() {
            if let Some(entry) = guard.get(&id) {
                entry
                    .last_synced_epoch
                    .store(0, std::sync::atomic::Ordering::Release);
            }
        }
        bump_sync_epoch();
    }
}

pub(crate) fn sync_fallback_surface_ref(ios: *mut IOSurfaceRef) -> (bool, bool) {
    if FALLBACK_COUNT.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return (false, false);
    }
    let Some(ios_ref) = (unsafe { ios.as_ref() }) else {
        return (false, false);
    };
    let Some(map) = FALLBACK_RANGES.get() else {
        return (false, false);
    };
    let id = unsafe { iosurface_get_id(ios_ref) };
    let epoch = sync_epoch();
    let (is_fallback, cloned) = match map.read() {
        Ok(guard) => match guard.get(&id) {
            Some(entry) => {
                if entry.in_flight_writes.load(std::sync::atomic::Ordering::Acquire) == 0
                    && entry.last_synced_epoch.load(std::sync::atomic::Ordering::Relaxed) != epoch
                    && entry
                        .last_synced_epoch
                        .swap(epoch, std::sync::atomic::Ordering::AcqRel)
                        != epoch
                {
                    (true, Some((entry.skip, entry.ranges.clone())))
                } else {
                    (true, None)
                }
            }
            None => (false, None),
        },
        Err(_) => (false, None),
    };
    if let Some((skip, ranges)) = cloned {
        let changed = copy_guest_ranges_to_surface_ref(ios_ref, skip, &ranges);
        (true, changed)
    } else {
        (is_fallback, false)
    }
}

pub(crate) fn sync_fallback_surface(surface: &MetalSurface, _is_gpu_write: bool) {
    let ptr = surface.as_iosurface_ref() as *const IOSurfaceRef as *mut IOSurfaceRef;
    let _ = sync_fallback_surface_ref(ptr);
}

static ASSOCIATED_SURFACE_KEY: u8 = 0;

unsafe extern "C" {
    fn objc_setAssociatedObject(
        object: *const std::ffi::c_void,
        key: *const std::ffi::c_void,
        value: *const std::ffi::c_void,
        policy: usize,
    );
    fn objc_getAssociatedObject(
        object: *const std::ffi::c_void,
        key: *const std::ffi::c_void,
    ) -> *mut std::ffi::c_void;
}

/// Associates an `IOSurfaceRef` with a fallback `MTLTexture` when Metal refused direct
/// `newTextureWithDescriptor:iosurface:plane:` creation, so `MetalTexture::iosurface()` still
/// reports the original surface identity to `reims-vgpu-core` on release.
pub(crate) fn attach_associated_surface(tex_ptr: *const std::ffi::c_void, surf: &MetalSurface) {
    let surf_ptr = surf.as_iosurface_ref() as *const IOSurfaceRef as *const std::ffi::c_void;
    ASSOCIATED_SURFACE_BLOOM.insert(tex_ptr as usize);
    ASSOCIATED_SURFACE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
    unsafe {
        objc_setAssociatedObject(
            tex_ptr,
            &ASSOCIATED_SURFACE_KEY as *const u8 as *const std::ffi::c_void,
            surf_ptr,
            1, // OBJC_ASSOCIATION_RETAIN_NONATOMIC
        );
    }
}

#[inline]
pub(crate) fn associated_surface(tex_ptr: *const std::ffi::c_void) -> *mut IOSurfaceRef {
    if ASSOCIATED_SURFACE_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0
        || !ASSOCIATED_SURFACE_BLOOM.maybe_contains(tex_ptr as usize)
    {
        return std::ptr::null_mut();
    }
    unsafe {
        objc_getAssociatedObject(
            tex_ptr,
            &ASSOCIATED_SURFACE_KEY as *const u8 as *const std::ffi::c_void,
        )
        .cast::<IOSurfaceRef>()
    }
}

pub(crate) fn propagate_associated_surface(
    parent_ptr: *const std::ffi::c_void,
    view_ptr: *const std::ffi::c_void,
) {
    let surf_ptr = associated_surface(parent_ptr);
    if !surf_ptr.is_null() {
        ASSOCIATED_SURFACE_BLOOM.insert(view_ptr as usize);
        ASSOCIATED_SURFACE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
        unsafe {
            objc_setAssociatedObject(
                view_ptr,
                &ASSOCIATED_SURFACE_KEY as *const u8 as *const std::ffi::c_void,
                surf_ptr.cast::<std::ffi::c_void>(),
                1, // OBJC_ASSOCIATION_RETAIN_NONATOMIC
            );
        }
    }
}

#[cfg(test)]
mod ptr_bloom_tests {
    use super::PtrBloom;

    #[test]
    fn ptr_bloom_has_zero_false_negatives_and_low_false_positives() {
        let bloom = PtrBloom::new();
        for i in 1..=256usize {
            bloom.insert(0x6000_0000_0000 + i * 64);
        }
        for i in 1..=256usize {
            assert!(
                bloom.maybe_contains(0x6000_0000_0000 + i * 64),
                "false negative for inserted pointer {i}"
            );
        }
        let mut fp = 0usize;
        for i in 10_000..11_000usize {
            if bloom.maybe_contains(0x7000_0000_0000 + i * 64) {
                fp += 1;
            }
        }
        assert!(fp < 100, "unexpectedly high false positive count: {fp}/1000");
    }
}
