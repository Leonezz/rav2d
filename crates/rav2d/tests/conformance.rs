//! Bit-exact conformance harness: decode a clip with the dav2d C reference (via
//! the rav2d-sys FFI bindings) and with rav2d, and compare the output planes
//! frame-by-frame.
//!
//! This is the acceptance gate reused by every reconstruction milestone. Run
//! under the dav2d shared library, per CLAUDE.md:
//!
//!   DYLD_LIBRARY_PATH=$PWD/dav2d/build/src cargo test -p rav2d --test conformance
//!
//! The full bit-exact comparison (`bit_exact_*`) is `#[ignore]`d until rav2d
//! reconstruction produces pixels; the un-ignored test validates the reference
//! decode path and the harness itself.

use std::path::PathBuf;

/// One decoded frame's planes, with stride padding stripped (tightly packed
/// rows), so two decoders' outputs are directly comparable regardless of stride.
#[derive(Clone, PartialEq, Eq)]
pub struct FramePlanes {
    pub w: i32,
    pub h: i32,
    pub bpc: i32,
    pub layout: i32,
    /// Y, U, V (U/V empty for monochrome). Bytes, row-packed.
    pub planes: [Vec<u8>; 3],
}

fn media(name: &str) -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/media")).join(name)
}

/// Locally-staged test vectors (NOT in the pristine dav2d submodule). Holds the
/// high-bit-depth `.obu` streams generated with the avm reference encoder.
fn data(name: &str) -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data")).join(name)
}

/// Chroma subsampling (ss_hor, ss_ver) for a dav2d pixel layout.
/// I400=0, I420=1, I422=2, I444=3.
fn ss(layout: i32) -> (i32, i32) {
    match layout {
        1 => (1, 1), // I420
        2 => (1, 0), // I422
        3 => (0, 0), // I444
        _ => (0, 0), // I400 (no chroma)
    }
}

// ---------------------------------------------------------------------------
// dav2d C reference decode (in-process via rav2d-sys)
// ---------------------------------------------------------------------------

// EAGAIN on Darwin is 35; dav2d returns DAV2D_ERR(e) = -e. (Linux would be -11.)
#[cfg(target_os = "macos")]
const EAGAIN: i32 = -35;
#[cfg(not(target_os = "macos"))]
const EAGAIN: i32 = -11;

unsafe fn extract_planes(pic: &rav2d_sys::Dav2dPicture) -> FramePlanes {
    let w = pic.p.w;
    let h = pic.p.h;
    let bpc = pic.p.bpc;
    let layout = pic.p.layout as i32;
    let bytes_per_sample = if bpc > 8 { 2usize } else { 1usize };
    let (ssh, ssv) = ss(layout);

    let mut planes: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (pl, plane) in planes.iter_mut().enumerate() {
        if pl > 0 && layout == 0 {
            break; // monochrome: no chroma
        }
        let pw = if pl == 0 { w } else { (w + ssh) >> ssh };
        let ph = if pl == 0 { h } else { (h + ssv) >> ssv };
        let stride = pic.stride[if pl == 0 { 0 } else { 1 }];
        let base = pic.data[pl] as *const u8;
        if base.is_null() {
            continue;
        }
        let row_bytes = pw as usize * bytes_per_sample;
        let mut buf = Vec::with_capacity(row_bytes * ph as usize);
        for y in 0..ph as isize {
            let row = unsafe { base.offset(y * stride) };
            let slice = unsafe { std::slice::from_raw_parts(row, row_bytes) };
            buf.extend_from_slice(slice);
        }
        *plane = buf;
    }

    FramePlanes {
        w,
        h,
        bpc,
        layout,
        planes,
    }
}

/// Decode the way a player would: film grain applied, every in-loop filter on,
/// and only the frames the bitstream asks to show, in display order.
///
/// This is deliberately not what the bit-exactness gates use — those ask for
/// invisible frames too, so they can check every coded frame's reconstruction.
/// Here the visibility and ordering decisions are exactly what is under test.
pub fn rav2d_decode_display(path: &PathBuf) -> Vec<FramePlanes> {
    decode_threaded_output(path, 1, true, false)
}

/// MD5, so the decoder output can be checked against the reference hashes that
/// ship next to the vectors. Test-only and deliberately dependency-free: it is
/// ~50 lines and pulling a crate in for it would be the larger cost. The
/// implementation is pinned by `md5_matches_known_vectors` below.
#[derive(Clone)]
struct Md5 {
    state: [u32; 4],
    buf: [u8; 64],
    buffered: usize,
    total: u64,
}

impl Md5 {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];

    fn new() -> Self {
        Self {
            state: [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476],
            buf: [0; 64],
            buffered: 0,
            total: 0,
        }
    }

    fn k(i: usize) -> u32 {
        // floor(|sin(i + 1)| * 2^32), the standard constants.
        const K: [u32; 64] = [
            0xd76a_a478,
            0xe8c7_b756,
            0x2420_70db,
            0xc1bd_ceee,
            0xf57c_0faf,
            0x4787_c62a,
            0xa830_4613,
            0xfd46_9501,
            0x6980_98d8,
            0x8b44_f7af,
            0xffff_5bb1,
            0x895c_d7be,
            0x6b90_1122,
            0xfd98_7193,
            0xa679_438e,
            0x49b4_0821,
            0xf61e_2562,
            0xc040_b340,
            0x265e_5a51,
            0xe9b6_c7aa,
            0xd62f_105d,
            0x0244_1453,
            0xd8a1_e681,
            0xe7d3_fbc8,
            0x21e1_cde6,
            0xc337_07d6,
            0xf4d5_0d87,
            0x455a_14ed,
            0xa9e3_e905,
            0xfcef_a3f8,
            0x676f_02d9,
            0x8d2a_4c8a,
            0xfffa_3942,
            0x8771_f681,
            0x6d9d_6122,
            0xfde5_380c,
            0xa4be_ea44,
            0x4bde_cfa9,
            0xf6bb_4b60,
            0xbebf_bc70,
            0x289b_7ec6,
            0xeaa1_27fa,
            0xd4ef_3085,
            0x0488_1d05,
            0xd9d4_d039,
            0xe6db_99e5,
            0x1fa2_7cf8,
            0xc4ac_5665,
            0xf429_2244,
            0x432a_ff97,
            0xab94_23a7,
            0xfc93_a039,
            0x655b_59c3,
            0x8f0c_cc92,
            0xffef_f47d,
            0x8584_5dd1,
            0x6fa8_7e4f,
            0xfe2c_e6e0,
            0xa301_4314,
            0x4e08_11a1,
            0xf753_7e82,
            0xbd3a_f235,
            0x2ad7_d2bb,
            0xeb86_d391,
        ];
        K[i]
    }

    fn block(&mut self, chunk: &[u8]) {
        let mut m = [0u32; 16];
        for (i, w) in m.iter_mut().enumerate() {
            *w = u32::from_le_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        let [mut a, mut b, mut c, mut d] = self.state;
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let tmp = d;
            d = c;
            c = b;
            let sum = a
                .wrapping_add(f)
                .wrapping_add(Self::k(i))
                .wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(Self::S[i]));
            a = tmp;
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total += data.len() as u64;
        if self.buffered > 0 {
            let want = (64 - self.buffered).min(data.len());
            self.buf[self.buffered..self.buffered + want].copy_from_slice(&data[..want]);
            self.buffered += want;
            data = &data[want..];
            if self.buffered < 64 {
                // Still a partial block, and `data` is spent — returning here
                // matters: the tail below assigns `buffered` unconditionally.
                return;
            }
            let chunk = self.buf;
            self.block(&chunk);
            self.buffered = 0;
        }
        while data.len() >= 64 {
            let (chunk, rest) = data.split_at(64);
            self.block(chunk);
            data = rest;
        }
        self.buf[..data.len()].copy_from_slice(data);
        self.buffered = data.len();
    }

    fn finish(mut self) -> String {
        let bits = self.total.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buffered != 56 {
            self.update(&[0x00]);
        }
        // `update` counts these bytes too; the length was captured above.
        let chunk = {
            let mut c = self.buf;
            c[56..64].copy_from_slice(&bits.to_le_bytes());
            c
        };
        self.block(&chunk);
        self.state
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}

#[test]
fn md5_matches_known_vectors() {
    let hash = |s: &str| {
        let mut h = Md5::new();
        h.update(s.as_bytes());
        h.finish()
    };
    assert_eq!(hash(""), "d41d8cd98f00b204e9800998ecf8427e");
    assert_eq!(hash("abc"), "900150983cd24fb0d6963f7d28e17f72");
    assert_eq!(
        hash("The quick brown fox jumps over the lazy dog"),
        "9e107d9d372bb6826bd81d3542a419d6"
    );
    // Longer than one block, and not a block multiple, so the buffering path
    // and the length padding both get exercised.
    assert_eq!(hash(&"a".repeat(1000)), "cabe45dcc9ae5b66ba86600cca6b8ba8");
}

/// Check the decoded output against **avmdec**, the AOM reference decoder.
///
/// Every vector in `tests/data/media` ships with the md5 avmdec produces for
/// it, and
/// dav2d gates on those hashes in its own CI (`tests/test-md5.sh`). Until now
/// rav2d only ever compared itself to dav2d, which cannot catch a bug rav2d
/// faithfully reproduced from the C — both decoders agree and the gate stays
/// green. This one is independent of dav2d entirely.
///
/// It also covers what the bit-exactness gates structurally cannot: they match
/// frames by content and ignore order, and they ask for invisible frames. A
/// hash over the visible frames in display order pins how many frames come out,
/// which ones, and in what sequence — what a player actually consumes.
#[test]
fn bit_exact_avm_reference_md5() {
    let dir = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/media"));
    let Ok(entries) = std::fs::read_dir(&dir) else {
        eprintln!("skip: {dir:?} not found");
        return;
    };
    let mut clips: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "obu"))
        .collect();
    clips.sort();

    let mut checked = 0;
    let mut failures = Vec::new();
    for clip in clips {
        let md5_path = PathBuf::from(format!("{}.md5", clip.display()));
        let Ok(expected) = std::fs::read_to_string(&md5_path) else {
            continue;
        };
        let expected = expected.trim().to_string();
        let name = clip.file_name().unwrap().to_string_lossy().to_string();

        let mut hasher = Md5::new();
        let frames = rav2d_decode_display(&clip);
        for f in &frames {
            for plane in &f.planes {
                hasher.update(plane);
            }
        }
        let got = hasher.finish();
        if got == expected {
            checked += 1;
            eprintln!("{name}: {got} ({} frames)", frames.len());
        } else {
            failures.push(format!(
                "{name}: avmdec={expected} rav2d={got} ({} frames decoded)",
                frames.len()
            ));
        }
    }

    assert!(
        checked > 0 || !failures.is_empty(),
        "no vectors with hashes"
    );
    if !failures.is_empty() {
        panic!(
            "output does not match the AOM reference decoder:\n  {}",
            failures.join("\n  ")
        );
    }
    eprintln!("bit_exact_avm_reference_md5: {checked} vectors match avmdec");
}

/// DAV2D_INLOOPFILTER_ALL (deblock | cdef | ccso | wiener | gdf).
const DAV2D_INLOOPFILTER_ALL: u32 = 31;

/// Decode a clip with the dav2d C reference library, with in-loop filters off
/// (pure reconstruction). Returns one `FramePlanes` per output frame.
pub fn dav2d_decode(path: &PathBuf) -> Vec<FramePlanes> {
    dav2d_decode_filters(path, 0)
}

/// All reconstructions in coding order, with filters and grain off.
pub fn dav2d_decode_invisible(path: &PathBuf) -> Vec<FramePlanes> {
    dav2d_coded(path, 0, false)
}

/// Decode a clip with the dav2d C reference library at the given in-loop-filter
/// flag word (0 = none, 31 = all). Single-threaded, film grain off.
pub fn dav2d_decode_filters(path: &PathBuf, inloop_filters: u32) -> Vec<FramePlanes> {
    use rav2d_sys as sys;
    let data = std::fs::read(path).expect("read clip");
    let mut frames = Vec::new();

    unsafe {
        let mut settings: sys::Dav2dSettings = std::mem::zeroed();
        sys::dav2d_default_settings(&mut settings);
        // Deterministic single-threaded reference. Film grain off so only the
        // in-loop filters differ between the pure-recon and filtered harnesses.
        settings.n_threads = 1;
        settings.apply_grain = 0;
        settings.inloop_filters = inloop_filters;

        let mut ctx: *mut sys::Dav2dContext = std::ptr::null_mut();
        let r = sys::dav2d_open(&mut ctx, &settings);
        assert_eq!(r, 0, "dav2d_open failed: {r}");

        // dav2d-owned data buffer.
        let mut d: sys::Dav2dData = std::mem::zeroed();
        let buf = sys::dav2d_data_create(&mut d, data.len());
        assert!(!buf.is_null(), "dav2d_data_create failed");
        std::ptr::copy_nonoverlapping(data.as_ptr(), buf, data.len());

        let mut drained = false;
        loop {
            // Drain all currently-available pictures.
            loop {
                let mut pic: sys::Dav2dPicture = std::mem::zeroed();
                let pr = sys::dav2d_get_picture(ctx, &mut pic);
                if pr == EAGAIN {
                    break;
                }
                if pr < 0 {
                    break;
                }
                frames.push(extract_planes(&pic));
                sys::dav2d_picture_unref(&mut pic);
            }

            if d.sz > 0 {
                let sr = sys::dav2d_send_data(ctx, &mut d);
                if sr < 0 && sr != EAGAIN {
                    panic!("dav2d_send_data failed: {sr}");
                }
            } else if !drained {
                drained = true;
                // signal end-of-stream
                sys::dav2d_send_data(ctx, std::ptr::null_mut());
            } else {
                // final drain pass already done above with no new pictures
                let mut pic: sys::Dav2dPicture = std::mem::zeroed();
                let pr = sys::dav2d_get_picture(ctx, &mut pic);
                if pr == 0 {
                    frames.push(extract_planes(&pic));
                    sys::dav2d_picture_unref(&mut pic);
                } else {
                    break;
                }
            }
        }

        sys::dav2d_close(&mut ctx);
    }

    frames
}

/// Coding order with selected filters and no film grain.
pub fn dav2d_decode_filters_invisible(path: &PathBuf, inloop_filters: u32) -> Vec<FramePlanes> {
    dav2d_coded(path, inloop_filters, false)
}

/// Coding order with every filter and film grain applied.
pub fn dav2d_decode_grain(path: &PathBuf) -> Vec<FramePlanes> {
    dav2d_coded(path, DAV2D_INLOOPFILTER_ALL, true)
}

fn dav2d_coded(path: &PathBuf, inloop_filters: u32, grain: bool) -> Vec<FramePlanes> {
    use rav2d_sys as sys;
    let data = std::fs::read(path).expect("read clip");
    let mut frames = Vec::new();

    unsafe {
        let mut settings: sys::Dav2dSettings = std::mem::zeroed();
        sys::dav2d_default_settings(&mut settings);
        settings.n_threads = 1;
        settings.apply_grain = i32::from(grain);
        settings.inloop_filters = inloop_filters;
        settings.output_invisible_frames = 1;

        let mut ctx: *mut sys::Dav2dContext = std::ptr::null_mut();
        let r = sys::dav2d_open(&mut ctx, &settings);
        assert_eq!(r, 0, "dav2d_open failed: {r}");

        let mut d: sys::Dav2dData = std::mem::zeroed();
        let buf = sys::dav2d_data_create(&mut d, data.len());
        assert!(!buf.is_null(), "dav2d_data_create failed");
        std::ptr::copy_nonoverlapping(data.as_ptr(), buf, data.len());

        // With n_threads=1, dav2d returns each reconstruction synchronously
        // in invisible mode. lib.c also runs queue_flush on drain, replaying
        // implicit pictures it already returned. Verify every such copy,
        // but count only the actual coding-order outputs in the oracle.
        let mut draining = false;
        loop {
            let mut pic: sys::Dav2dPicture = std::mem::zeroed();
            let pr = sys::dav2d_get_picture(ctx, &mut pic);
            if pr == 0 {
                let planes = extract_planes(&pic);
                sys::dav2d_picture_unref(&mut pic);
                if draining {
                    assert!(
                        frames.contains(&planes),
                        "unexpected new dav2d picture at EOF: {path:?}"
                    );
                } else {
                    frames.push(planes);
                }
            } else if d.sz > 0 {
                let sr = sys::dav2d_send_data(ctx, &mut d);
                if sr < 0 && sr != EAGAIN {
                    panic!("dav2d_send_data failed: {sr}");
                }
            } else if !draining {
                draining = true;
                sys::dav2d_send_data(ctx, std::ptr::null_mut());
            } else {
                break;
            }
        }
        sys::dav2d_close(&mut ctx);
    }

    frames
}

// ---------------------------------------------------------------------------
// rav2d decode
// ---------------------------------------------------------------------------

/// Decode a clip with rav2d, in-loop filters off (pure reconstruction). Returns
/// one `FramePlanes` per output frame.
pub fn rav2d_decode(path: &PathBuf) -> Vec<FramePlanes> {
    rav2d_decode_filters(path, rav2d::InloopFilterType::None)
}

/// Decode with rav2d with film grain APPLIED (`apply_grain=true`) and in-loop
/// filters on. Counterpart of `dav2d_decode_grain` for the grain-applied oracle.
pub fn rav2d_decode_grain(path: &PathBuf) -> Vec<FramePlanes> {
    use rav2d::{Data, Decoder, Settings};
    let bytes = std::fs::read(path).expect("read clip");
    let s = Settings {
        n_threads: 1,
        apply_grain: true,
        run_decode: true,
        inloop_filters: rav2d::InloopFilterType::All,
        // Paired with `dav2d_decode_grain`, which also asks for them: the
        // bit-exactness gates compare every coded frame's reconstruction, not
        // what a player would show. Display order and visibility are gated
        // separately, by `bit_exact_avm_reference_md5`.
        output_invisible_frames: true,
        ..Settings::default()
    };
    let mut dec = Decoder::open(&s).expect("open");

    let mut frames = Vec::new();
    let mut sent = false;
    loop {
        if !sent {
            match dec.send_data(Some(Data::wrap(bytes.clone()))) {
                Ok(()) => sent = true,
                Err(rav2d::Rav2dError::Again) => {}
                Err(_) => break,
            }
        }
        match dec.get_picture() {
            Ok(pic) => frames.push(rav2d_picture_planes(&pic)),
            Err(rav2d::Rav2dError::Again) => {
                if sent {
                    let _ = dec.send_data(None);
                } else {
                    break;
                }
            }
            Err(_) => break,
        }
        if frames.len() > 4096 {
            break; // safety
        }
    }
    frames
}

/// Decode a clip with rav2d using an explicit thread count and the full
/// in-loop filter pipeline + film grain. Used by `mt_matches_single_thread` to
/// prove that multi-threaded decode is byte-identical to single-threaded.
pub fn rav2d_decode_threads(path: &PathBuf, n_threads: u32, apply_grain: bool) -> Vec<FramePlanes> {
    decode_threaded_output(path, n_threads, apply_grain, true)
}

fn decode_threaded_output(
    path: &PathBuf,
    n_threads: u32,
    apply_grain: bool,
    output_invisible_frames: bool,
) -> Vec<FramePlanes> {
    use rav2d::{Data, Decoder, Settings};
    let bytes = std::fs::read(path).expect("read clip");
    let s = Settings {
        n_threads,
        apply_grain,
        run_decode: true,
        inloop_filters: rav2d::InloopFilterType::All,
        output_invisible_frames,
        ..Settings::default()
    };
    let mut dec = Decoder::open(&s).expect("open");

    let mut frames = Vec::new();
    let mut sent = false;
    loop {
        if !sent {
            match dec.send_data(Some(Data::wrap(bytes.clone()))) {
                Ok(()) => sent = true,
                Err(rav2d::Rav2dError::Again) => {}
                Err(_) => break,
            }
        }
        match dec.get_picture() {
            Ok(pic) => frames.push(rav2d_picture_planes(&pic)),
            Err(rav2d::Rav2dError::Again) => {
                if sent {
                    let _ = dec.send_data(None);
                } else {
                    break;
                }
            }
            Err(_) => break,
        }
        if frames.len() > 4096 {
            break; // safety
        }
    }
    frames
}

/// Decode a clip with rav2d at the given in-loop filter setting.
pub fn rav2d_decode_filters(
    path: &PathBuf,
    inloop_filters: rav2d::InloopFilterType,
) -> Vec<FramePlanes> {
    decode_filtered(path, inloop_filters, true)
}

fn decode_filtered(
    path: &PathBuf,
    inloop_filters: rav2d::InloopFilterType,
    output_invisible_frames: bool,
) -> Vec<FramePlanes> {
    use rav2d::{Data, Decoder, Settings};
    let bytes = std::fs::read(path).expect("read clip");
    let s = Settings {
        n_threads: 1,
        apply_grain: false,
        run_decode: true,
        inloop_filters,
        output_invisible_frames,
        ..Settings::default()
    };
    let mut dec = Decoder::open(&s).expect("open");

    let mut frames = Vec::new();
    let mut sent = false;
    loop {
        if !sent {
            match dec.send_data(Some(Data::wrap(bytes.clone()))) {
                Ok(()) => sent = true,
                Err(rav2d::Rav2dError::Again) => {}
                Err(_) => break,
            }
        }
        match dec.get_picture() {
            Ok(pic) => frames.push(rav2d_picture_planes(&pic)),
            Err(rav2d::Rav2dError::Again) => {
                if sent {
                    let _ = dec.send_data(None);
                } else {
                    break;
                }
            }
            Err(_) => break,
        }
        if frames.len() > 4096 {
            break; // safety
        }
    }
    frames
}

fn rav2d_picture_planes(pic: &rav2d::Picture) -> FramePlanes {
    let mut planes: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (pl, plane) in planes.iter_mut().enumerate() {
        let Some((pw, ph)) = pic.plane_dimensions(pl) else {
            continue;
        };
        plane.reserve(pw * ph * pic.bytes_per_sample());
        for row in pic.plane_rows_bytes(pl) {
            plane.extend_from_slice(row);
        }
    }

    FramePlanes {
        w: pic.p.w,
        h: pic.p.h,
        bpc: pic.p.bpc,
        layout: pic.p.layout as i32,
        planes,
    }
}

/// Assert two decode results are byte-identical, plane by plane.
pub fn assert_bit_exact(reference: &[FramePlanes], got: &[FramePlanes], clip: &str) {
    assert_eq!(
        reference.len(),
        got.len(),
        "{clip}: frame count mismatch (dav2d={}, rav2d={})",
        reference.len(),
        got.len()
    );
    for (i, (r, g)) in reference.iter().zip(got.iter()).enumerate() {
        assert_eq!(
            (r.w, r.h, r.bpc, r.layout),
            (g.w, g.h, g.bpc, g.layout),
            "{clip}: frame {i} params differ"
        );
        for pl in 0..3 {
            assert_eq!(
                r.planes[pl], g.planes[pl],
                "{clip}: frame {i} plane {pl} bytes differ"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

/// Validates the dav2d C reference decode path and the harness extraction.
/// (Does not exercise rav2d reconstruction yet.)
#[test]
fn dav2d_reference_decodes_keyframe_clip() {
    let path = media("avm-v14.1.0-bus.64x64.l5.obu");
    if !path.exists() {
        eprintln!("skip: {path:?} not found");
        return;
    }
    let frames = dav2d_decode(&path);
    assert!(!frames.is_empty(), "dav2d reference produced no frames");
    let f0 = &frames[0];
    assert_eq!((f0.w, f0.h), (64, 64), "unexpected dims");
    assert!(f0.bpc == 8 || f0.bpc == 10, "unexpected bpc {}", f0.bpc);
    assert!(!f0.planes[0].is_empty(), "empty luma plane");
}

/// M1 gate: frame-0 LUMA must match the dav2d reference (in-loop filters off,
/// so pure reconstruction). Chroma + later frames + filters are follow-ups.
#[test]
fn bit_exact_keyframe_luma() {
    let path = media("avm-v14.1.0-bus.64x64.l5.obu");
    if !path.exists() {
        eprintln!("skip: {path:?} not found");
        return;
    }
    let reference = dav2d_decode(&path);
    let got = rav2d_decode(&path);
    assert!(!got.is_empty(), "rav2d produced no frames");
    assert!(!reference.is_empty(), "dav2d produced no frames");
    assert_eq!(
        (reference[0].w, reference[0].h),
        (got[0].w, got[0].h),
        "frame 0 dims differ"
    );

    let r = &reference[0].planes[0];
    let g = &got[0].planes[0];
    assert_eq!(r.len(), g.len(), "frame 0 luma size differs");
    let diff = r.iter().zip(g.iter()).filter(|(a, b)| a != b).count();
    if diff != 0 {
        let first = r.iter().zip(g.iter()).position(|(a, b)| a != b).unwrap();
        let stride = reference[0].w as usize;
        panic!(
            "frame 0 luma differs in {diff}/{} bytes; first @ ({},{}) ref={} got={}",
            r.len(),
            first % stride,
            first / stride,
            r[first],
            g[first]
        );
    }
}

/// M1b gate: frame-0 ALL PLANES (Y+U+V) must match the dav2d reference
/// (in-loop filters off, film grain off), validating intra chroma reconstruction
/// including CfL (explicit/implicit/MHCCP) and CCTX.
#[test]
fn bit_exact_keyframe_allplanes() {
    let path = media("avm-v14.1.0-bus.64x64.l5.obu");
    if !path.exists() {
        eprintln!("skip: {path:?} not found");
        return;
    }
    let reference = dav2d_decode(&path);
    let got = rav2d_decode(&path);
    assert!(!got.is_empty(), "rav2d produced no frames");
    assert!(!reference.is_empty(), "dav2d produced no frames");
    assert_eq!(
        (reference[0].w, reference[0].h),
        (got[0].w, got[0].h),
        "frame 0 dims differ"
    );

    let (ssh, ssv) = ss(reference[0].layout);
    let plane_names = ["luma", "U", "V"];
    let mut failures = Vec::new();
    for (pl, plane_name) in plane_names.iter().enumerate() {
        let r = &reference[0].planes[pl];
        let g = &got[0].planes[pl];
        assert_eq!(
            r.len(),
            g.len(),
            "frame 0 plane {} size differs",
            plane_name
        );
        let diff = r.iter().zip(g.iter()).filter(|(a, b)| a != b).count();
        if diff != 0 {
            let first = r.iter().zip(g.iter()).position(|(a, b)| a != b).unwrap();
            let stride = if pl == 0 {
                reference[0].w as usize
            } else {
                ((reference[0].w + ssh) >> ssh) as usize
            };
            let _ = ssv;
            failures.push(format!(
                "plane {} differs in {diff}/{} bytes; first @ ({},{}) ref={} got={}",
                plane_name,
                r.len(),
                first % stride,
                first / stride,
                r[first],
                g[first]
            ));
        }
    }
    if !failures.is_empty() {
        panic!("frame 0 not bit-exact:\n  {}", failures.join("\n  "));
    }
}

/// Full bit-exact comparison rav2d vs dav2d (all planes, all frames, filters on).
/// Enabled once chroma recon + post-filters + inter support land.
#[test]
#[ignore = "enabled later: needs chroma recon + post-filters + inter + filters-on"]
fn bit_exact_keyframe_clip() {
    let path = media("avm-v14.1.0-bus.64x64.l5.obu");
    let reference = dav2d_decode(&path);
    let got = rav2d_decode(&path);
    assert_bit_exact(&reference, &got, "bus.64x64.l5");
}

/// M2 gate: frame-0 ALL PLANES must match the dav2d reference WITH in-loop
/// filters ON (both decoders run deblock + CDEF (+CCSO) + loop restoration). The
/// bus.64x64.l5 keyframe exercises CDEF (chroma strength 1), so this validates
/// the per-superblock-row post-filter pipeline. Film grain stays off (M4).
#[test]
fn bit_exact_keyframe_filtered() {
    let path = media("avm-v14.1.0-bus.64x64.l5.obu");
    if !path.exists() {
        eprintln!("skip: {path:?} not found");
        return;
    }
    let reference = dav2d_decode_filters(&path, DAV2D_INLOOPFILTER_ALL);
    let got = rav2d_decode_filters(&path, rav2d::InloopFilterType::All);
    assert!(!got.is_empty(), "rav2d produced no frames");
    assert!(!reference.is_empty(), "dav2d produced no frames");
    assert_eq!(
        (reference[0].w, reference[0].h),
        (got[0].w, got[0].h),
        "frame 0 dims differ"
    );

    let (ssh, _ssv) = ss(reference[0].layout);
    let plane_names = ["luma", "U", "V"];
    let mut failures = Vec::new();
    for (pl, plane_name) in plane_names.iter().enumerate() {
        let r = &reference[0].planes[pl];
        let g = &got[0].planes[pl];
        assert_eq!(
            r.len(),
            g.len(),
            "frame 0 plane {} size differs",
            plane_name
        );
        let diff = r.iter().zip(g.iter()).filter(|(a, b)| a != b).count();
        if diff != 0 {
            let first = r.iter().zip(g.iter()).position(|(a, b)| a != b).unwrap();
            let stride = if pl == 0 {
                reference[0].w as usize
            } else {
                ((reference[0].w + ssh) >> ssh) as usize
            };
            failures.push(format!(
                "plane {} differs in {diff}/{} bytes; first @ ({},{}) ref={} got={}",
                plane_name,
                r.len(),
                first % stride,
                first / stride,
                r[first],
                g[first]
            ));
        }
    }
    if !failures.is_empty() {
        panic!(
            "frame 0 not bit-exact (filters on):\n  {}",
            failures.join("\n  ")
        );
    }
}

/// Informational frame-0 (keyframe, all-intra) sweep across the media clips:
/// for each, compare rav2d's first frame's planes to dav2d (filters/grain off).
/// Catches panics per clip so one failure doesn't mask the rest. Prints a table;
/// run with `--ignored --nocapture`. Flushes the intra bug surface across
/// sdp/lossless/deltaq/seg/partial-lossless features.
#[test]
#[ignore = "intra frame-0 conformance sweep (run with --ignored --nocapture)"]
fn intra_frame0_sweep() {
    let clips = [
        "avm-v14.1.0-bus.64x64.l5.obu",
        "avm-v14.1.0-bus.64x64.l1.sdp0.obu",
        "avm-v14.1.0-bus.64x64.l1.sdp1.obu",
        "avm-v14.1.0-bus.64x64.l5.lossless.obu",
        "avm-v14.1.0-bus.64x64.l5.opfl0-refinemv0.obu",
        "avm-v14.1.0-bus.352x288.l1.partial_lossless.obu",
        "avm-v14.1.0-bus.352x288.l10.deltaq1.obu",
        "avm-v14.1.0-bus.352x288.l5.seg1.obu",
        "avm-v14.1.0-hm.64x64.l5.filmgrain.obu",
    ];
    let mut summary = Vec::new();
    for clip in clips {
        let path = media(clip);
        if !path.exists() {
            summary.push(format!("{clip}: MISSING"));
            continue;
        }
        // Emit invisible frames so a non-shown keyframe (e.g. delta-q clips)
        // appears in dav2d's coding-order output and can be matched to rav2d's.
        let reference = dav2d_decode_invisible(&path);
        let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rav2d_decode(&path)));
        let got = match got {
            Ok(g) => g,
            Err(_) => {
                summary.push(format!("{clip}: rav2d PANIC"));
                continue;
            }
        };
        if reference.is_empty() {
            summary.push(format!("{clip}: dav2d no frames"));
            continue;
        }
        if got.is_empty() {
            summary.push(format!("{clip}: rav2d NO FRAMES"));
            continue;
        }
        // rav2d emits frames in DECODE order without visibility filtering, so
        // got[0] is always the keyframe (the all-intra frame this sweep targets).
        // dav2d emits in DISPLAY order honouring show_frame, so a non-shown
        // keyframe lands at a different output index (or is re-shown later). Pick
        // the dav2d output frame whose pixels best match rav2d's keyframe; for a
        // correct decoder that is the same keyframe content, so a residual diff
        // here is a real reconstruction bug rather than an output-ordering quirk.
        let g = &got[0];
        let r = reference
            .iter()
            .filter(|r| (r.w, r.h) == (g.w, g.h))
            .min_by_key(|r| {
                (0..3)
                    .map(|pl| {
                        r.planes[pl]
                            .iter()
                            .zip(g.planes[pl].iter())
                            .filter(|(a, b)| a != b)
                            .count()
                    })
                    .sum::<usize>()
            });
        let r = match r {
            Some(r) => r,
            None => {
                summary.push(format!(
                    "{clip}: no dav2d frame matches dims {}x{}",
                    g.w, g.h
                ));
                continue;
            }
        };
        let mut diffs = [0usize; 3];
        let mut total = [0usize; 3];
        for pl in 0..3 {
            total[pl] = r.planes[pl].len();
            diffs[pl] = r.planes[pl]
                .iter()
                .zip(g.planes[pl].iter())
                .filter(|(a, b)| a != b)
                .count();
        }
        if diffs == [0, 0, 0] {
            summary.push(format!("{clip}: BIT-EXACT ({}x{})", r.w, r.h));
        } else {
            summary.push(format!(
                "{clip}: DIFF Y={}/{} U={}/{} V={}/{}",
                diffs[0], total[0], diffs[1], total[1], diffs[2], total[2]
            ));
        }
    }
    eprintln!("\n=== intra frame-0 sweep ===\n{}", summary.join("\n"));
}

/// M2 acceptance gate: for each clip whose keyframe is already intra-bit-exact
/// (filters off), decode frame-0 with BOTH decoders' in-loop filters fully ON
/// (deblock + CDEF + CCSO + Wiener/GDF) and assert all planes are bit-exact.
///
/// dav2d emits invisible frames so a non-shown keyframe appears in coding order;
/// rav2d emits coding order too, so got[0] is the keyframe. We pick the dav2d
/// frame whose dims match and whose pixels best match rav2d's keyframe (the
/// best-match-keyframe approach used by the intra sweep), then require zero diff.
///
/// Film grain stays off (M4). All listed clips' keyframes must be bit-exact with
/// filters on; this is the in-loop-filter done-condition. All listed clips'
/// keyframes are bit-exact with deblock + CDEF + CCSO + loop-restoration on.
#[test]
fn bit_exact_filtered_sweep() {
    let clips = [
        "avm-v14.1.0-bus.64x64.l5.obu",
        "avm-v14.1.0-bus.64x64.l5.lossless.obu",
        "avm-v14.1.0-bus.64x64.l5.opfl0-refinemv0.obu",
        "avm-v14.1.0-bus.64x64.l1.sdp0.obu",
        "avm-v14.1.0-bus.64x64.l1.sdp1.obu",
        "avm-v14.1.0-bus.352x288.l5.seg1.obu",
        "avm-v14.1.0-bus.352x288.l10.deltaq1.obu",
        "avm-v14.1.0-bus.352x288.l1.partial_lossless.obu",
        "avm-v14.1.0-hm.64x64.l5.filmgrain.obu",
    ];
    let plane_names = ["luma", "U", "V"];
    let mut failures = Vec::new();
    let mut summary = Vec::new();
    for clip in clips {
        let path = media(clip);
        if !path.exists() {
            summary.push(format!("{clip}: MISSING"));
            continue;
        }
        let reference = dav2d_decode_filters_invisible(&path, DAV2D_INLOOPFILTER_ALL);
        let got = rav2d_decode_filters(&path, rav2d::InloopFilterType::All);
        if got.is_empty() {
            failures.push(format!("{clip}: rav2d produced no frames"));
            continue;
        }
        if reference.is_empty() {
            failures.push(format!("{clip}: dav2d produced no frames"));
            continue;
        }
        let g = &got[0];
        // Best-match the dav2d coding-order keyframe by pixel similarity.
        let r = reference
            .iter()
            .filter(|r| (r.w, r.h, r.bpc, r.layout) == (g.w, g.h, g.bpc, g.layout))
            .min_by_key(|r| {
                (0..3)
                    .map(|pl| {
                        r.planes[pl]
                            .iter()
                            .zip(g.planes[pl].iter())
                            .filter(|(a, b)| a != b)
                            .count()
                    })
                    .sum::<usize>()
            });
        let r = match r {
            Some(r) => r,
            None => {
                failures.push(format!("{clip}: no dav2d frame matches {}x{}", g.w, g.h));
                continue;
            }
        };
        let (ssh, _) = ss(r.layout);
        let mut clip_fail = Vec::new();
        for (pl, plane_name) in plane_names.iter().enumerate() {
            if r.planes[pl].len() != g.planes[pl].len() {
                clip_fail.push(format!(
                    "plane {} size differs ({} vs {})",
                    plane_name,
                    r.planes[pl].len(),
                    g.planes[pl].len()
                ));
                continue;
            }
            let diff = r.planes[pl]
                .iter()
                .zip(g.planes[pl].iter())
                .filter(|(a, b)| a != b)
                .count();
            if diff != 0 {
                let first = r.planes[pl]
                    .iter()
                    .zip(g.planes[pl].iter())
                    .position(|(a, b)| a != b)
                    .unwrap();
                let stride = if pl == 0 {
                    r.w as usize
                } else {
                    ((r.w + ssh) >> ssh) as usize
                };
                clip_fail.push(format!(
                    "plane {} differs in {diff}/{} bytes; first @ ({},{}) ref={} got={}",
                    plane_name,
                    r.planes[pl].len(),
                    first % stride,
                    first / stride,
                    r.planes[pl][first],
                    g.planes[pl][first]
                ));
            }
        }
        if clip_fail.is_empty() {
            summary.push(format!("{clip}: BIT-EXACT ({}x{})", r.w, r.h));
        } else {
            summary.push(format!("{clip}: DIFF"));
            failures.push(format!("{clip}:\n    {}", clip_fail.join("\n    ")));
        }
    }
    eprintln!("\n=== filtered frame-0 sweep ===\n{}", summary.join("\n"));
    if !failures.is_empty() {
        panic!(
            "filtered frame-0 not bit-exact:\n  {}",
            failures.join("\n  ")
        );
    }
}

/// Debug helper: bisect which filter stage diverges for CLIP, over the whole
/// clip, by decoding both decoders with the same cumulative filter mask: none,
/// deblock, +cdef, +ccso, +wiener, all. `CLIP` is looked up like in
/// `full_clip_report`.
#[test]
#[ignore = "filter bisect harness"]
fn filter_bisect() {
    let clip = std::env::var("CLIP").expect("set CLIP");
    let path = [media(&clip), data(&clip), data("avmenc").join(&clip)]
        .into_iter()
        .find(|p| p.exists())
        .expect("CLIP not found under tests/data");
    let combos: [(u32, &str); 7] = [
        (0, "none"),
        (1, "deblock"),
        (3, "deblock+cdef"),
        (5, "deblock+ccso"),
        (7, "deblock+cdef+ccso"),
        (15, "deblock+cdef+ccso+wiener"),
        (31, "all"),
    ];
    for (bits, name) in combos {
        let failures = full_clip_mask_failures(&path, bits);
        eprintln!("{name}: {} failing planes", failures.len());
        for f in failures.iter().take(3) {
            eprintln!("    {f}");
        }
    }
}

/// Debug helper: decode one clip (env CLIP) with both decoders so RAV2D_TRACE
/// emits matched LUMATX/CHROMATX traces to stderr.
#[test]
#[ignore = "debug trace harness"]
fn trace_clip() {
    let clip =
        std::env::var("CLIP").unwrap_or_else(|_| "avm-v14.1.0-bus.64x64.l5.lossless.obu".into());
    let path = media(&clip);
    let which = std::env::var("WHICH").unwrap_or_else(|_| "both".into());
    // FILTERS env: bit word (dav2d DAV2D_INLOOPFILTER_*); default 0 (off).
    let filt: u32 = std::env::var("FILTERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let rav_filt = match filt {
        0 => rav2d::InloopFilterType::None,
        1 => rav2d::InloopFilterType::Deblock,
        3 => rav2d::InloopFilterType::Cdef,
        7 => rav2d::InloopFilterType::Restoration,
        15 => rav2d::InloopFilterType::Wiener,
        _ => rav2d::InloopFilterType::All,
    };
    if which == "dav2d" || which == "both" {
        eprintln!("@@@DAV2D@@@");
        let _ = dav2d_decode_filters_invisible(&path, filt);
    }
    if which == "rav2d" || which == "both" {
        eprintln!("@@@RAV2D@@@");
        let _ = rav2d_decode_filters(&path, rav_filt);
    }
}

/// Debug helper: print the bounding box / first coordinates of per-plane diffs
/// for frame 0 of CLIP (rav2d vs dav2d).
#[test]
#[ignore = "debug diff-location harness"]
fn diff_loc() {
    let clip = std::env::var("CLIP").unwrap();
    let path = media(&clip);
    let r = dav2d_decode(&path);
    let g = rav2d_decode(&path);
    let (r, g) = (&r[0], &g[0]);
    for pl in 0..3 {
        let (ssh, _ssv) = ss(r.layout);
        let pw = if pl == 0 { r.w } else { (r.w + ssh) >> ssh } as usize;
        let mut coords = Vec::new();
        for (i, (a, b)) in r.planes[pl].iter().zip(g.planes[pl].iter()).enumerate() {
            if a != b {
                coords.push((i % pw, i / pw, *a, *b));
            }
        }
        if coords.is_empty() {
            eprintln!("plane {pl}: EXACT");
        } else {
            let minx = coords.iter().map(|c| c.0).min().unwrap();
            let maxx = coords.iter().map(|c| c.0).max().unwrap();
            let miny = coords.iter().map(|c| c.1).min().unwrap();
            let maxy = coords.iter().map(|c| c.1).max().unwrap();
            eprintln!(
                "plane {pl}: {} diffs, bbox x[{minx}..{maxx}] y[{miny}..{maxy}], first 6: {:?}",
                coords.len(),
                &coords[..coords.len().min(6)]
            );
            if std::env::var("GRID").is_ok() {
                let ph = r.planes[pl].len() / pw;
                let cell = std::env::var("CELL")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(16);
                let gw = pw.div_ceil(cell);
                let gh = ph.div_ceil(cell);
                let mut grid = vec![0usize; gw * gh];
                for c in &coords {
                    grid[(c.1 / cell) * gw + (c.0 / cell)] += 1;
                }
                eprintln!("plane {pl} grid (cell={cell}, {gw}x{gh}):");
                for gy in 0..gh {
                    let mut row = String::new();
                    for gx in 0..gw {
                        let n = grid[gy * gw + gx];
                        row.push(if n == 0 {
                            '.'
                        } else if n < cell {
                            '+'
                        } else {
                            '#'
                        });
                    }
                    eprintln!("  {row}");
                }
            }
        }
    }
}

/// Diagnostic: for CLIP, match each rav2d (decode-order) frame to the
/// best-matching dav2d (display-order) output frame and report per-frame,
/// per-plane diff counts. Reveals output-ordering mismatches.
#[test]
#[ignore = "frame-alignment diagnostic"]
fn frame_align() {
    let clip = std::env::var("CLIP").unwrap();
    let path = media(&clip);
    let d = dav2d_decode(&path);
    let r = rav2d_decode(&path);
    eprintln!("rav2d frames={} dav2d frames={}", r.len(), d.len());
    for (ri, rf) in r.iter().enumerate() {
        let mut best = (usize::MAX, usize::MAX);
        for (di, df) in d.iter().enumerate() {
            if (rf.w, rf.h) != (df.w, df.h) {
                continue;
            }
            let diff: usize = (0..3)
                .map(|pl| {
                    rf.planes[pl]
                        .iter()
                        .zip(df.planes[pl].iter())
                        .filter(|(a, b)| a != b)
                        .count()
                })
                .sum();
            if diff < best.1 {
                best = (di, diff);
            }
        }
        eprintln!(
            "rav2d[{ri}] best-match dav2d[{}] totaldiff={}",
            best.0, best.1
        );
    }
}

/// Diagnostic: rav2d emits frames in DECODE order (no POC reorder yet) while
/// dav2d emits in DISPLAY order. For the first inter frame (rav2d decode index
/// 1) find the closest-matching dav2d output frame and report per-plane diffs.
///
/// Run with `--ignored --nocapture`.
#[test]
#[ignore = "block-grid diff map for first inter frame"]
fn inter_frame1_blockmap() {
    let path = media("avm-v14.1.0-bus.64x64.l5.obu");
    let reference = dav2d_decode(&path);
    let got = rav2d_decode(&path);
    let g = &got[1];
    let r = reference.last().unwrap();
    let w = r.w as usize;
    let h = r.h as usize;
    for pl in 0..3 {
        let (ssh, ssv) = ss(r.layout);
        let (ssh, ssv) = (ssh as usize, ssv as usize);
        let pw = if pl == 0 { w } else { (w + ssh) >> ssh };
        let ph = if pl == 0 { h } else { (h + ssv) >> ssv };
        let rp = &r.planes[pl];
        let gp = &g.planes[pl];
        eprintln!("== plane {pl} {pw}x{ph} ==");
        // 8x8 grid of diff counts
        let mut total = 0;
        for by in (0..ph).step_by(8) {
            let mut row = String::new();
            for bx in (0..pw).step_by(8) {
                let mut c = 0;
                for y in by..(by + 8).min(ph) {
                    for x in bx..(bx + 8).min(pw) {
                        if rp[y * pw + x] != gp[y * pw + x] {
                            c += 1;
                        }
                    }
                }
                total += c;
                row.push_str(&format!("{c:3} "));
            }
            eprintln!("y={by:3}: {row}");
        }
        eprintln!("plane {pl} total diffs {total}");
        if pl == 0 {
            eprintln!("block(0,4) cols16-31 rows0-3 REF then GOT:");
            for y in 0..4 {
                let mut rs = String::from("R");
                let mut gs = String::from("G");
                for x in 16..32 {
                    rs.push_str(&format!(" {}", rp[y * pw + x]));
                    gs.push_str(&format!(" {}", gp[y * pw + x]));
                }
                eprintln!("{rs}");
                eprintln!("{gs}");
            }
        }
    }
}

#[test]
#[ignore = "first-inter-frame diff diagnostic"]
fn inter_frame1_diag() {
    let path = media("avm-v14.1.0-bus.64x64.l5.obu");
    let reference = dav2d_decode(&path);
    let got = rav2d_decode(&path);
    eprintln!(
        "dav2d frames={} rav2d frames={}",
        reference.len(),
        got.len()
    );
    let g = &got[1]; // rav2d decode order: [key, inter(poc4), ...]
    let mut best = (usize::MAX, [0usize; 3], [0usize; 3]);
    for (ri, r) in reference.iter().enumerate() {
        if (r.w, r.h) != (g.w, g.h) {
            continue;
        }
        let mut diffs = [0usize; 3];
        let mut total = [0usize; 3];
        for pl in 0..3 {
            total[pl] = r.planes[pl].len().min(g.planes[pl].len());
            diffs[pl] = r.planes[pl]
                .iter()
                .zip(g.planes[pl].iter())
                .filter(|(a, b)| a != b)
                .count();
        }
        let sum: usize = diffs.iter().sum();
        if sum < best.0 {
            best = (sum, diffs, total);
        }
        eprintln!(
            "  vs dav2d[{ri}]: Y={}/{} U={}/{} V={}/{}",
            diffs[0], total[0], diffs[1], total[1], diffs[2], total[2]
        );
    }
    eprintln!(
        "BEST: total_diff={} Y={}/{} U={}/{} V={}/{}",
        best.0, best.1[0], best.2[0], best.1[1], best.2[1], best.1[2], best.2[2]
    );
}

/// M3 gate: the FIRST inter frame of bus.64x64.l5 (decode order index 1,
/// poc=4) must reconstruct bit-exact vs dav2d (filters off). rav2d emits in
/// decode order; the matching dav2d output frame is poc=4, the last output
/// frame for this clip's display order.
///
/// All planes (Y/U/V) are bit-exact: single-ref + same-ref compound MC,
/// warp-affine / warp-delta / warp-extend, inter-intra blend, sub-8x8 chroma
/// MC and the inter-chroma CCTX residual all match the C decoder.
#[test]
fn bit_exact_first_inter_frame() {
    let path = media("avm-v14.1.0-bus.64x64.l5.obu");
    if !path.exists() {
        eprintln!("skip: {path:?} not found");
        return;
    }
    let reference = dav2d_decode(&path);
    let got = rav2d_decode(&path);
    assert!(got.len() > 1, "rav2d produced too few frames");
    let g = &got[1];
    // dav2d display order: poc=4 is the last output frame for this clip.
    let r = reference.last().expect("dav2d frames");
    assert_eq!((r.w, r.h), (g.w, g.h), "first inter frame dims differ");

    let plane_names = ["luma", "U", "V"];
    let (ssh, _ssv) = ss(r.layout);
    let mut failures = Vec::new();
    for (pl, plane_name) in plane_names.iter().enumerate() {
        let rp = &r.planes[pl];
        let gp = &g.planes[pl];
        assert_eq!(rp.len(), gp.len(), "plane {} size differs", plane_name);
        let diff = rp.iter().zip(gp.iter()).filter(|(a, b)| a != b).count();
        if diff != 0 {
            let first = rp.iter().zip(gp.iter()).position(|(a, b)| a != b).unwrap();
            let stride = if pl == 0 { r.w } else { (r.w + ssh) >> ssh } as usize;
            failures.push(format!(
                "{} differs in {diff}/{} bytes; first @ ({},{}) ref={} got={}",
                plane_name,
                rp.len(),
                first % stride,
                first / stride,
                rp[first],
                gp[first]
            ));
        }
    }
    if !failures.is_empty() {
        panic!(
            "first inter frame not bit-exact:\n  {}",
            failures.join("\n  ")
        );
    }
}

/// Full-clip gate: EVERY coding-order frame of bus.64x64.l5 must reconstruct
/// bit-exact vs dav2d (in-loop filters off on both decoders). The clip is a
/// keyframe (poc0) plus four inter frames (poc4 single-ref, then poc2/poc1/poc3
/// which use cross-reference compound + temporal-interpolated-prediction blocks).
///
/// rav2d emits in DECODE order without visibility filtering; dav2d is run with
/// `output_invisible_frames` so its non-shown reference frames are emitted in
/// coding order too. The two frame lists therefore contain the same set of
/// reconstructed frames but in different orders, so each rav2d frame is matched
/// to the dav2d frame with identical dimensions and the fewest pixel diffs (for
/// a correct decoder that is its true counterpart, diff 0) before the bit-exact
/// assertion. A residual diff is a real reconstruction bug, not a reorder.
#[test]
fn bit_exact_full_clip_bus64() {
    let path = media("avm-v14.1.0-bus.64x64.l5.obu");
    if !path.exists() {
        eprintln!("skip: {path:?} not found");
        return;
    }
    let reference = dav2d_decode_invisible(&path);
    let got = rav2d_decode(&path);
    assert!(!reference.is_empty(), "dav2d produced no frames");
    assert_eq!(
        got.len(),
        reference.len(),
        "frame count mismatch (rav2d={}, dav2d={})",
        got.len(),
        reference.len()
    );

    let mut used = vec![false; reference.len()];
    let mut failures = Vec::new();
    for (gi, g) in got.iter().enumerate() {
        // Pick the unused dav2d frame of matching dims with the fewest diffs.
        let mut best: Option<(usize, usize)> = None; // (ref_index, total_diff)
        for (ri, r) in reference.iter().enumerate() {
            if used[ri] || (r.w, r.h, r.bpc, r.layout) != (g.w, g.h, g.bpc, g.layout) {
                continue;
            }
            let diff: usize = (0..3)
                .map(|pl| {
                    r.planes[pl]
                        .iter()
                        .zip(g.planes[pl].iter())
                        .filter(|(a, b)| a != b)
                        .count()
                })
                .sum();
            if best.is_none_or(|(_, bd)| diff < bd) {
                best = Some((ri, diff));
            }
        }
        let (ri, _) = best.unwrap_or_else(|| panic!("rav2d frame {gi}: no dav2d match"));
        used[ri] = true;
        let r = &reference[ri];
        let (ssh, _ssv) = ss(r.layout);
        for pl in 0..3 {
            let rp = &r.planes[pl];
            let gp = &g.planes[pl];
            if rp.len() != gp.len() {
                failures.push(format!(
                    "rav2d[{gi}]~dav2d[{ri}] plane {pl} size differs ({} vs {})",
                    rp.len(),
                    gp.len()
                ));
                continue;
            }
            let diff = rp.iter().zip(gp.iter()).filter(|(a, b)| a != b).count();
            if diff != 0 {
                let first = rp.iter().zip(gp.iter()).position(|(a, b)| a != b).unwrap();
                let stride = if pl == 0 { r.w } else { (r.w + ssh) >> ssh } as usize;
                failures.push(format!(
                    "rav2d[{gi}]~dav2d[{ri}] plane {pl}: {diff}/{} bytes differ; first @ ({},{}) ref={} got={}",
                    rp.len(),
                    first % stride,
                    first / stride,
                    rp[first],
                    gp[first]
                ));
            }
        }
    }
    if !failures.is_empty() {
        panic!("full clip not bit-exact:\n  {}", failures.join("\n  "));
    }
}

/// Full-clip gate for the multi-superblock-row 352x288 inter clip
/// `avm-v14.1.0-bus.352x288.l5.seg1.obu`: EVERY coding-order frame must
/// reconstruct bit-exact vs dav2d (in-loop filters off on both decoders).
///
/// Same harness as `bit_exact_full_clip_bus64`: rav2d emits in DECODE order;
/// dav2d runs with `output_invisible_frames` so its non-shown reference frames
/// are emitted in coding order too. Each rav2d frame is matched to the dav2d
/// frame with identical dimensions and fewest pixel diffs before the bit-exact
/// assertion.
///
/// All six coding-order frames are bit-exact: the keyframe (poc0), the first
/// inter frame (poc4 — single-ref MC, warp-affine, OBMC/interintra,
/// segmentation), and the three frame_mode=2 whole-frame TIP frames (poc2/1/3).
/// The TIP frames carry no entropy data; each superblock is reconstructed from a
/// synthesized skip_txfm TIP block (`tip_frame_recon_sb`, decode.c:4381) driven
/// by the projected temporal-MV grid, which is reprojected per superblock row.
#[test]
fn bit_exact_full_clip_seg1() {
    let path = media("avm-v14.1.0-bus.352x288.l5.seg1.obu");
    if !path.exists() {
        eprintln!("skip: {path:?} not found");
        return;
    }
    let reference = dav2d_decode_invisible(&path);
    let got = rav2d_decode(&path);
    assert!(!reference.is_empty(), "dav2d produced no frames");
    assert_eq!(
        got.len(),
        reference.len(),
        "frame count mismatch (rav2d={}, dav2d={})",
        got.len(),
        reference.len()
    );

    let mut used = vec![false; reference.len()];
    let mut failures = Vec::new();
    for (gi, g) in got.iter().enumerate() {
        let mut best: Option<(usize, usize)> = None;
        for (ri, r) in reference.iter().enumerate() {
            if used[ri] || (r.w, r.h, r.bpc, r.layout) != (g.w, g.h, g.bpc, g.layout) {
                continue;
            }
            let diff: usize = (0..3)
                .map(|pl| {
                    r.planes[pl]
                        .iter()
                        .zip(g.planes[pl].iter())
                        .filter(|(a, b)| a != b)
                        .count()
                })
                .sum();
            if best.is_none_or(|(_, bd)| diff < bd) {
                best = Some((ri, diff));
            }
        }
        let (ri, _) = best.unwrap_or_else(|| panic!("rav2d frame {gi}: no dav2d match"));
        used[ri] = true;
        let r = &reference[ri];
        let (ssh, _ssv) = ss(r.layout);
        for pl in 0..3 {
            let rp = &r.planes[pl];
            let gp = &g.planes[pl];
            if rp.len() != gp.len() {
                failures.push(format!(
                    "rav2d[{gi}]~dav2d[{ri}] plane {pl} size differs ({} vs {})",
                    rp.len(),
                    gp.len()
                ));
                continue;
            }
            let diff = rp.iter().zip(gp.iter()).filter(|(a, b)| a != b).count();
            if diff != 0 {
                let first = rp.iter().zip(gp.iter()).position(|(a, b)| a != b).unwrap();
                let stride = if pl == 0 { r.w } else { (r.w + ssh) >> ssh } as usize;
                failures.push(format!(
                    "rav2d[{gi}]~dav2d[{ri}] plane {pl}: {diff}/{} bytes differ; first @ ({},{}) ref={} got={}",
                    rp.len(),
                    first % stride,
                    first / stride,
                    rp[first],
                    gp[first]
                ));
            }
        }
    }
    if !failures.is_empty() {
        panic!("seg1 full clip not bit-exact:\n  {}", failures.join("\n  "));
    }
}

/// Full-clip gate for the delta-q inter clip `avm-v14.1.0-bus.352x288.l10.deltaq1.obu`:
/// EVERY coding-order frame must reconstruct bit-exact vs dav2d (in-loop filters
/// off on both decoders).
///
/// Same harness as `bit_exact_full_clip_seg1`: rav2d emits in DECODE order;
/// dav2d runs with `output_invisible_frames` so its non-shown reference frames
/// are emitted in coding order too. Each rav2d frame is matched to the dav2d
/// frame with identical dimensions and fewest pixel diffs before the bit-exact
/// assertion.
///
/// This is the deeper GOP (12 coding-order frames) and exercises per-superblock
/// delta-q on inter frames across multiple superblock rows, plus the chroma
/// read/recon staging (`cbs_stage`) of >64px inter blocks: the chroma
/// coefficients are read with the first luma 64x64 sub-block but the chroma MC
/// and residual are applied with the last, so OPFL/refine-mv/BACP chroma
/// prediction sees the spatial refmvs grid in its final state.
#[test]
fn bit_exact_full_clip_deltaq1() {
    let path = media("avm-v14.1.0-bus.352x288.l10.deltaq1.obu");
    if !path.exists() {
        eprintln!("skip: {path:?} not found");
        return;
    }
    let reference = dav2d_decode_invisible(&path);
    let got = rav2d_decode(&path);
    assert!(!reference.is_empty(), "dav2d produced no frames");
    assert_eq!(
        got.len(),
        reference.len(),
        "frame count mismatch (rav2d={}, dav2d={})",
        got.len(),
        reference.len()
    );

    let mut used = vec![false; reference.len()];
    let mut failures = Vec::new();
    for (gi, g) in got.iter().enumerate() {
        let mut best: Option<(usize, usize)> = None;
        for (ri, r) in reference.iter().enumerate() {
            if used[ri] || (r.w, r.h, r.bpc, r.layout) != (g.w, g.h, g.bpc, g.layout) {
                continue;
            }
            let diff: usize = (0..3)
                .map(|pl| {
                    r.planes[pl]
                        .iter()
                        .zip(g.planes[pl].iter())
                        .filter(|(a, b)| a != b)
                        .count()
                })
                .sum();
            if best.is_none_or(|(_, bd)| diff < bd) {
                best = Some((ri, diff));
            }
        }
        let (ri, _) = best.unwrap_or_else(|| panic!("rav2d frame {gi}: no dav2d match"));
        used[ri] = true;
        let r = &reference[ri];
        let (ssh, _ssv) = ss(r.layout);
        for pl in 0..3 {
            let rp = &r.planes[pl];
            let gp = &g.planes[pl];
            if rp.len() != gp.len() {
                failures.push(format!(
                    "rav2d[{gi}]~dav2d[{ri}] plane {pl} size differs ({} vs {})",
                    rp.len(),
                    gp.len()
                ));
                continue;
            }
            let diff = rp.iter().zip(gp.iter()).filter(|(a, b)| a != b).count();
            if diff != 0 {
                let first = rp.iter().zip(gp.iter()).position(|(a, b)| a != b).unwrap();
                let stride = if pl == 0 { r.w } else { (r.w + ssh) >> ssh } as usize;
                failures.push(format!(
                    "rav2d[{gi}]~dav2d[{ri}] plane {pl}: {diff}/{} bytes differ; first @ ({},{}) ref={} got={}",
                    rp.len(),
                    first % stride,
                    first / stride,
                    rp[first],
                    gp[first]
                ));
            }
        }
    }
    if !failures.is_empty() {
        panic!(
            "deltaq1 full clip not bit-exact:\n  {}",
            failures.join("\n  ")
        );
    }
}

/// Full-clip gate for the inter clip `avm-v14.1.0-hm.64x64.l5.filmgrain.obu`:
/// EVERY coding-order frame must reconstruct bit-exact vs dav2d (in-loop filters
/// AND film grain off on both decoders).
///
/// Film grain is intentionally disabled (`apply_grain=false`/0) on both decoders:
/// this gate validates inter RECONSTRUCTION, not grain synthesis (grain params
/// are parsed but never applied). Same matching harness as the other full-clip
/// oracles.
#[test]
fn bit_exact_full_clip_filmgrain() {
    let path = media("avm-v14.1.0-hm.64x64.l5.filmgrain.obu");
    if !path.exists() {
        eprintln!("skip: {path:?} not found");
        return;
    }
    let reference = dav2d_decode_invisible(&path);
    let got = rav2d_decode(&path);
    assert!(!reference.is_empty(), "dav2d produced no frames");
    assert_eq!(
        got.len(),
        reference.len(),
        "frame count mismatch (rav2d={}, dav2d={})",
        got.len(),
        reference.len()
    );

    let mut used = vec![false; reference.len()];
    let mut failures = Vec::new();
    for (gi, g) in got.iter().enumerate() {
        let mut best: Option<(usize, usize)> = None;
        for (ri, r) in reference.iter().enumerate() {
            if used[ri] || (r.w, r.h, r.bpc, r.layout) != (g.w, g.h, g.bpc, g.layout) {
                continue;
            }
            let diff: usize = (0..3)
                .map(|pl| {
                    r.planes[pl]
                        .iter()
                        .zip(g.planes[pl].iter())
                        .filter(|(a, b)| a != b)
                        .count()
                })
                .sum();
            if best.is_none_or(|(_, bd)| diff < bd) {
                best = Some((ri, diff));
            }
        }
        let (ri, _) = best.unwrap_or_else(|| panic!("rav2d frame {gi}: no dav2d match"));
        used[ri] = true;
        let r = &reference[ri];
        let (ssh, _ssv) = ss(r.layout);
        for pl in 0..3 {
            let rp = &r.planes[pl];
            let gp = &g.planes[pl];
            if rp.len() != gp.len() {
                failures.push(format!(
                    "rav2d[{gi}]~dav2d[{ri}] plane {pl} size differs ({} vs {})",
                    rp.len(),
                    gp.len()
                ));
                continue;
            }
            let diff = rp.iter().zip(gp.iter()).filter(|(a, b)| a != b).count();
            if diff != 0 {
                let first = rp.iter().zip(gp.iter()).position(|(a, b)| a != b).unwrap();
                let stride = if pl == 0 { r.w } else { (r.w + ssh) >> ssh } as usize;
                failures.push(format!(
                    "rav2d[{gi}]~dav2d[{ri}] plane {pl}: {diff}/{} bytes differ; first @ ({},{}) ref={} got={}",
                    rp.len(),
                    first % stride,
                    first / stride,
                    rp[first],
                    gp[first]
                ));
            }
        }
    }
    if !failures.is_empty() {
        panic!(
            "filmgrain full clip not bit-exact:\n  {}",
            failures.join("\n  ")
        );
    }
}

/// Film-grain APPLICATION gate for `avm-v14.1.0-hm.64x64.l5.filmgrain.obu`:
/// decode with grain synthesis turned ON in BOTH decoders (rav2d
/// `apply_grain=true`, dav2d `apply_grain=1`) and in-loop filters on, then
/// require every coding-order frame to be byte-identical across all planes.
///
/// This validates the full output path: reconstruction + filters + film-grain
/// synthesis written to a display copy. Both decoders run with
/// `output_invisible_frames` so non-shown frames are emitted in coding order;
/// rav2d emits coding order natively, so frames are best-matched by dimensions
/// then fewest diffs (zero for a correct decoder) before the bit-exact check.
#[test]
fn bit_exact_filmgrain_applied() {
    let path = media("avm-v14.1.0-hm.64x64.l5.filmgrain.obu");
    if !path.exists() {
        eprintln!("skip: {path:?} not found");
        return;
    }
    let reference = dav2d_decode_grain(&path);
    let got = rav2d_decode_grain(&path);
    assert!(!reference.is_empty(), "dav2d produced no frames");
    assert_eq!(
        got.len(),
        reference.len(),
        "frame count mismatch (rav2d={}, dav2d={})",
        got.len(),
        reference.len()
    );

    let mut used = vec![false; reference.len()];
    let mut failures = Vec::new();
    for (gi, g) in got.iter().enumerate() {
        let mut best: Option<(usize, usize)> = None;
        for (ri, r) in reference.iter().enumerate() {
            if used[ri] || (r.w, r.h, r.bpc, r.layout) != (g.w, g.h, g.bpc, g.layout) {
                continue;
            }
            let diff: usize = (0..3)
                .map(|pl| {
                    r.planes[pl]
                        .iter()
                        .zip(g.planes[pl].iter())
                        .filter(|(a, b)| a != b)
                        .count()
                })
                .sum();
            if best.is_none_or(|(_, bd)| diff < bd) {
                best = Some((ri, diff));
            }
        }
        let (ri, _) = best.unwrap_or_else(|| panic!("rav2d frame {gi}: no dav2d match"));
        used[ri] = true;
        let r = &reference[ri];
        let (ssh, _ssv) = ss(r.layout);
        for pl in 0..3 {
            let rp = &r.planes[pl];
            let gp = &g.planes[pl];
            if rp.len() != gp.len() {
                failures.push(format!(
                    "rav2d[{gi}]~dav2d[{ri}] plane {pl} size differs ({} vs {})",
                    rp.len(),
                    gp.len()
                ));
                continue;
            }
            let diff = rp.iter().zip(gp.iter()).filter(|(a, b)| a != b).count();
            if diff != 0 {
                let first = rp.iter().zip(gp.iter()).position(|(a, b)| a != b).unwrap();
                let stride = if pl == 0 { r.w } else { (r.w + ssh) >> ssh } as usize;
                failures.push(format!(
                    "rav2d[{gi}]~dav2d[{ri}] plane {pl}: {diff}/{} bytes differ; first @ ({},{}) ref={} got={}",
                    rp.len(),
                    first % stride,
                    first / stride,
                    rp[first],
                    gp[first]
                ));
            }
        }
    }
    if !failures.is_empty() {
        panic!(
            "filmgrain-applied output not bit-exact:\n  {}",
            failures.join("\n  ")
        );
    }
}

/// Reconstruct-and-compare a full clip (in-loop filters off on both decoders);
/// returns one failure string per non-bit-exact plane. Same coding-order
/// best-match harness as the per-clip `bit_exact_full_clip_*` gates.
fn full_clip_failures(path: &PathBuf) -> Vec<String> {
    let reference = dav2d_decode_invisible(path);
    let got = rav2d_decode(path);
    let mut failures = Vec::new();
    if reference.is_empty() {
        failures.push("dav2d produced no frames".into());
        return failures;
    }
    // A short decode still compares the frames it produced: where the first
    // of them diverges is what points at the bug.
    if got.len() != reference.len() {
        failures.push(format!(
            "frame count mismatch (rav2d={}, dav2d={})",
            got.len(),
            reference.len()
        ));
    }
    let mut used = vec![false; reference.len()];
    for (gi, g) in got.iter().enumerate() {
        let mut best: Option<(usize, usize)> = None;
        for (ri, r) in reference.iter().enumerate() {
            if used[ri] || (r.w, r.h, r.bpc, r.layout) != (g.w, g.h, g.bpc, g.layout) {
                continue;
            }
            let diff: usize = (0..3)
                .map(|pl| {
                    r.planes[pl]
                        .iter()
                        .zip(g.planes[pl].iter())
                        .filter(|(a, b)| a != b)
                        .count()
                })
                .sum();
            if best.is_none_or(|(_, bd)| diff < bd) {
                best = Some((ri, diff));
            }
        }
        let Some((ri, _)) = best else {
            failures.push(format!("rav2d frame {gi}: no dav2d match"));
            continue;
        };
        used[ri] = true;
        let r = &reference[ri];
        let (ssh, _ssv) = ss(r.layout);
        for pl in 0..3 {
            let rp = &r.planes[pl];
            let gp = &g.planes[pl];
            if rp.len() != gp.len() {
                failures.push(format!(
                    "frame[{gi}] plane {pl} size differs ({} vs {})",
                    rp.len(),
                    gp.len()
                ));
                continue;
            }
            let diff = rp.iter().zip(gp.iter()).filter(|(a, b)| a != b).count();
            if diff != 0 {
                let first = rp.iter().zip(gp.iter()).position(|(a, b)| a != b).unwrap();
                let stride = if pl == 0 { r.w } else { (r.w + ssh) >> ssh } as usize;
                failures.push(format!(
                    "frame[{gi}] plane {pl}: {diff}/{} bytes differ; first @ ({},{}) ref={} got={}",
                    rp.len(),
                    first % stride,
                    first / stride,
                    rp[first],
                    gp[first]
                ));
            }
        }
    }
    failures
}

/// Vectors made by `tools/vectors/generate.sh`: one avmenc option each, so
/// every coding tool and header path the option turns on appears in a stream.
/// The `.md5` next to each is avmdec's, over the displayed frames.
fn avmenc_vectors() -> Vec<PathBuf> {
    let dir = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/avmenc"));
    let mut v: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map(|entries| {
            entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "obu"))
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

/// Vectors checked against avmdec, without the coding-order comparison
/// against dav2d. Resize and tiled output also have per-plane AVM checks.
const AVMENC_AVMDEC_ONLY: &[(&str, &str)] = &[
    ("avmenc-resize.obu", "dav2d hangs on scaled references here"),
    (
        "avmenc-tilesnolf.obu",
        "dav2d cannot decode multi-tile streams",
    ),
    (
        "avmenc-unitsb.obu",
        "dav2d reads the GDF adaptive bit only for frames over 128px; avm counts units",
    ),
    // dav2d cannot decode streams with more than one tile: it fails to parse
    // avmenc-tiles and stops after a frame or two of the others.
    ("avmenc-tiles.obu", "dav2d cannot decode multi-tile streams"),
    // dav2d stops 4:4:4 at the sequence header (profile 4) and never had the
    // 4:4:4 MHCCP, thin-compound and chroma-tree rules.
    ("avmenc-i444.obu", "dav2d does not decode 4:4:4"),
    ("avmenc-i422.obu", "dav2d does not decode 4:2:2"),
    (
        "avmenc-i400.obu",
        "dav2d drops the 4:2:0 chroma grouping for 4:0:0; avm keeps it",
    ),
    (
        "avmenc-tilecols.obu",
        "dav2d cannot decode multi-tile streams",
    ),
    (
        "avmenc-tilerows.obu",
        "dav2d cannot decode multi-tile streams",
    ),
];

/// rav2d's displayed frames against avmdec's md5 in `<clip>.md5`.
fn avmdec_md5_failures(path: &PathBuf) -> Vec<String> {
    let mut failures = Vec::new();
    let expected = std::fs::read_to_string(format!("{}.md5", path.display()))
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    let mut hasher = Md5::new();
    let frames = rav2d_decode_display(path);
    for f in &frames {
        for plane in &f.planes {
            hasher.update(plane);
        }
    }
    let got = hasher.finish();
    if got != expected {
        failures.push(format!(
            "avmdec={expected} rav2d={got} ({} frames)",
            frames.len()
        ));
    }
    failures
}

fn avmenc_failures(path: &PathBuf) -> Vec<String> {
    let mut failures = avmdec_md5_failures(path);
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if AVMENC_AVMDEC_ONLY.iter().any(|(n, _)| *n == name) {
        return failures;
    }
    failures.extend(full_clip_failures(path));
    failures.extend(
        full_clip_filtered_failures(path)
            .into_iter()
            .map(|f| format!("filters on: {f}")),
    );
    failures
}

/// Every avmenc vector matches avmdec's md5 and is
/// bit-exact against dav2d on every coding-order frame (except AVMENC_AVMDEC_ONLY).
#[test]
fn avmenc_vectors_bit_exact() {
    let vectors = avmenc_vectors();
    assert!(!vectors.is_empty(), "no avmenc vectors found");
    let mut all = Vec::new();
    for path in &vectors {
        let name = path.file_name().unwrap().to_string_lossy();
        for f in avmenc_failures(path) {
            all.push(format!("{name}: {f}"));
        }
    }
    if !all.is_empty() {
        panic!("avmenc vectors not bit-exact:\n  {}", all.join("\n  "));
    }
}

/// AVM v1.0.0 (966a7d7c), unmodified: `avmdec --threads=1 --rawvideo clip.obu`.
/// Split each displayed 8-bit I420 frame into packed Y, U and V, rounding
/// both chroma dimensions up (the resize vector displays 43x43). Hash each
/// plane separately in output order, including the final delayed pictures.
/// These streams have no reliable dav2d comparison.
#[test]
fn bit_exact_avm_resize_and_tiles() {
    fn check(clip: &str, w: i32, h: i32, expected: &[[&str; 3]]) {
        let path = data(clip);
        for threads in [1, 4] {
            let frames = decode_threaded_output(&path, threads, true, false);
            assert_eq!(frames.len(), expected.len(), "{clip}, {threads} threads");
            for (i, (frame, planes)) in frames.iter().zip(expected).enumerate() {
                assert_eq!(
                    (frame.w, frame.h, frame.bpc, frame.layout),
                    (w, h, 8, rav2d::PixelLayout::I420 as i32),
                    "{clip}, {threads} threads, display {i}"
                );
                for (pl, (plane, &digest)) in frame.planes.iter().zip(planes).enumerate() {
                    let mut hash = Md5::new();
                    hash.update(plane);
                    assert_eq!(
                        hash.finish(),
                        digest,
                        "{clip}, {threads} threads, display {i}, plane {pl}"
                    );
                }
            }
        }
    }

    check(
        "avmenc/avmenc-resize.obu",
        43,
        43,
        &[
            [
                "4468876a2bc2ba0e2537d4e3f4939161",
                "5814a2cfe4ec682440c87576ad30bfb8",
                "3954f4226d1a6e378036e687e1576b52",
            ],
            [
                "0ddb00baaf7e88d84c0f0ac1f8fe4701",
                "460c82f27615256b74d244c5b426eef6",
                "27f0ec43d27fba27e46f907251589fe5",
            ],
            [
                "3e5d62a90af950320744561db1131606",
                "eefeb8956ae08787eca8cb62cab251f9",
                "a496d5992c0578cb45b62f6847690d73",
            ],
            [
                "4490ac40ba475baafeab8d14edad7a81",
                "f66e3074699e28c9b9c39429ac54b878",
                "e6d83ec811c9bf083ac3fc7bb44e96ce",
            ],
            [
                "6fda995bb23483295fd166f44ccefe55",
                "48cd7b03f758377ae33928bf7f3e5080",
                "39a3480b1d311089b8dfdb11c9bad8f6",
            ],
            [
                "06def8b218675c10f0a957cfd72effa8",
                "475a1194e4297c9cfffedc1b241cbb81",
                "7f93cf8f9e6d9f508e61e542164a7421",
            ],
            [
                "aa19b60279b81473feb881318311b551",
                "0da890597ddb6f049b779b33f694edd1",
                "fb693661fee3ef9cf118d897d9efb50a",
            ],
            [
                "303e43c99c360b7d2315896d9c0d8974",
                "c2dd666b096db6451a11e62836ce40a0",
                "02d97b38b3b67d2efa8c44d1a6490e34",
            ],
            [
                "e5ac60dfb17cd3990cb81fd4519030d3",
                "7b5a4f7688032f7c791d14204db5fcd1",
                "3d9b5c415b184f51b580368609ef0942",
            ],
            [
                "0688aaea25bbb20d997da01e376a3789",
                "7cfe5f3401de2071c0115030ff9ecb40",
                "52c298350efc915cef5a06dcc054afa9",
            ],
        ],
    );
    check(
        "avmenc/avmenc-tilesnolf.obu",
        128,
        128,
        &[
            [
                "4a2e9bf8378f486c9383b5fed74a22d1",
                "32a8861db6c1a7a5ea2c9fa2ad6141e5",
                "9582a37880878453bb0884f7d82274da",
            ],
            [
                "4d2236e9aa6a37d0a5d42b14ad1d3c74",
                "be763026e4487451cadfd7aa413c74ec",
                "c7d1996cdb22cdafd7a72fbd158765fd",
            ],
            [
                "b82ddad4cd5554b22f20296380514de3",
                "7f637e65332e75cb67702b15104925e4",
                "08f55f653061857ea6cd5a069b047b3f",
            ],
            [
                "8d064031e39cf10cd0cdd678bfe2c3cb",
                "a7573ab85baa788d55c15fce90a62732",
                "08fae8c3ae0857afa063fbb946399ebc",
            ],
        ],
    );
    check(
        "cov-multitile-416x240.obu",
        416,
        240,
        &[
            [
                "b03353382a4d4ba32217c40bc14711d2",
                "d80c1dcf60b0034c3229fabcbc11d249",
                "1185dd6a6a2075f453d1c8c92d890327",
            ],
            [
                "9b74bad9eba8e09b2d7a0ea505682451",
                "7023154250fcf6071ccfa272dca61477",
                "3e94ff4e261c7357bb11e1f4eb728990",
            ],
            [
                "55d3c13e0f6366dc5b366ec139f2e9a4",
                "62b6cd891dcf783eaf613415ce8358c6",
                "52b93d0a52393442d2295f4cde9439bc",
            ],
            [
                "aa58f941a25ecb960224f55e571e8a37",
                "1a312ad85b4bfdb108ae893805ab7b02",
                "7b6d6ee1ec56c1b3cdc94adbd3f297d6",
            ],
        ],
    );
}

/// Debug helper: the full-clip comparison against dav2d for one clip, printed
/// instead of asserted. `CLIP` names a file under `tests/data/media`,
/// `tests/data` or `tests/data/avmenc`.
#[test]
#[ignore = "debug report, run with CLIP=<file> --ignored --nocapture"]
fn full_clip_report() {
    let clip = std::env::var("CLIP").expect("set CLIP");
    let path = [media(&clip), data(&clip), data("avmenc").join(&clip)]
        .into_iter()
        .find(|p| p.exists())
        .expect("CLIP not found under tests/data");
    let failures = full_clip_failures(&path);
    if failures.is_empty() {
        eprintln!("{clip}: full clip bit-exact");
    }
    for f in failures {
        eprintln!("{clip}: {f}");
    }
    let failures = full_clip_filtered_failures(&path);
    if failures.is_empty() {
        eprintln!("{clip}: full clip filtered bit-exact");
    }
    for f in failures {
        eprintln!("{clip}: filters on: {f}");
    }
}

/// Full-corpus reconstruction gate (in-loop filters off): EVERY coding-order
/// frame of EVERY shipped conformance clip must reconstruct bit-exact vs dav2d.
/// The dedicated `bit_exact_full_clip_*` gates above pin individual multi-frame
/// inter clips; this sweep guarantees the whole corpus stays bit-exact end to
/// end (intra + inter: single-ref/compound MC, warp, OBMC/interintra, TIP,
/// opfl_pred, delta-q, segmentation, lossless, palette, multi-superblock-row).
/// Every shipped clip must be full-clip bit-exact across every coding-order frame.
#[test]
fn bit_exact_full_clip_sweep() {
    let clips = [
        "avm-v14.1.0-bus.64x64.l5.obu",
        "avm-v14.1.0-bus.64x64.l5.lossless.obu",
        "avm-v14.1.0-bus.64x64.l5.opfl0-refinemv0.obu",
        "avm-v14.1.0-bus.64x64.l1.sdp0.obu",
        "avm-v14.1.0-bus.64x64.l1.sdp1.obu",
        "avm-v14.1.0-bus.352x288.l5.seg1.obu",
        "avm-v14.1.0-bus.352x288.l10.deltaq1.obu",
        "avm-v14.1.0-bus.352x288.l1.partial_lossless.obu",
        "avm-v14.1.0-hm.64x64.l5.filmgrain.obu",
        "avm-v15.0.0-hm.64x64.l5.filmgrain.obu",
        "avm.bus.64x64.l17.qm1.obu",
    ];
    let mut all = Vec::new();
    for clip in clips {
        let path = media(clip);
        if !path.exists() {
            eprintln!("skip: {path:?} not found");
            continue;
        }
        let failures = full_clip_failures(&path);
        if failures.is_empty() {
            eprintln!("{clip}: full clip bit-exact");
        } else {
            for f in &failures {
                all.push(format!("{clip}: {f}"));
            }
        }
    }
    if !all.is_empty() {
        panic!("full-clip sweep not bit-exact:\n  {}", all.join("\n  "));
    }
}

/// Coverage gate for a decode path the shipped corpus never exercises. The whole
/// conformance corpus is 4:2:0; monochrome (4:0:0) reconstruction was previously
/// unverified end to end. `cov-monochrome-128x128.obu` (luma-only, no chroma
/// planes, generated with the avm encoder) closes that gap. It was first
/// checked against dav2d frame by frame, but dav2d drops avm's 4:2:0 chroma
/// grouping for 4:0:0, so its displayed frames are now checked
/// against avmdec's md5 (`cov-monochrome-128x128.obu.md5`) instead.
///
/// This caught a real reconstruction bug: IntraBC luma/chroma residual incorrectly
/// applied the inter-DDT transform mask. dav2d gates that mask on `!b->intra`, but
/// an IntraBC block has `b->intra == 1`, so it must NOT take the DDT branch. The
/// 4:2:0 corpus happened to mask the bug (its IntraBC blocks paired with CfL/cctx
/// that overwrote the affected transform type); the monochrome vector exposes it.
///
/// The 4:2:0 vector (`cov-420-128x128.obu`) is gated here too. Its inter frames
/// used to diverge, which cost two blocks of frame 2: an IntraBC block leaves no
/// temporal motion, so its footprint in the temporal MV grid has to be marked
/// invalid, and rav2d was leaving it at the buffer's zero fill — which reads
/// back as a valid candidate pointing at reference 0. A later frame then picked
/// that up as its highest-weighted candidate and predicted from the wrong place.
///
/// The multi-tile vector is checked against AVM in
/// `bit_exact_avm_resize_and_tiles`.
#[test]
fn bit_exact_coverage_sweep() {
    let mut checked = 0;
    for (clip, what) in [
        ("cov-monochrome-128x128.obu", "4:0:0 monochrome"),
        ("cov-420-128x128.obu", "4:2:0 intra + inter"),
    ] {
        let path = data(clip);
        if !path.exists() {
            eprintln!("skip: {path:?} not found");
            continue;
        }
        // dav2d drops avm's 4:2:0 chroma grouping for 4:0:0 (which forces
        // some 4xN blocks inter and keeps them out of TIP), so the
        // monochrome clip is checked against avmdec only.
        let failures = if clip.starts_with("cov-monochrome") {
            avmdec_md5_failures(&path)
        } else {
            full_clip_failures(&path)
        };
        if !failures.is_empty() {
            panic!(
                "{what} coverage clip not bit-exact:\n  {}",
                failures
                    .iter()
                    .map(|f| format!("{clip}: {f}"))
                    .collect::<Vec<_>>()
                    .join("\n  ")
            );
        }
        eprintln!("{clip}: full clip bit-exact ({what})");
        checked += 1;
    }
    assert!(checked > 0, "no coverage vectors available");
}

/// Smoke gate: all coverage vectors must produce a frame of the correct
/// geometry and layout. I400 must carry no chroma planes.
#[test]
fn coverage_decode_no_panic() {
    // (clip, expected width, height, dav2d pixel layout: 0=I400, 1=I420)
    let cases = [
        ("cov-420-128x128.obu", 128, 128, 1),
        ("cov-monochrome-128x128.obu", 128, 128, 0),
        ("cov-multitile-416x240.obu", 416, 240, 1),
    ];
    let mut checked = 0usize;
    for (clip, w, h, layout) in cases {
        let path = data(clip);
        if !path.exists() {
            eprintln!("skip: {path:?} not found");
            continue;
        }
        checked += 1;
        // rav2d_decode must return (no panic) for every vector.
        let got = rav2d_decode(&path);
        assert!(!got.is_empty(), "{clip}: rav2d produced no frames");
        let f0 = &got[0];
        assert_eq!(
            (f0.w, f0.h, f0.layout),
            (w, h, layout),
            "{clip}: frame 0 geometry/layout"
        );
        if layout == 0 {
            assert!(
                f0.planes[1].is_empty() && f0.planes[2].is_empty(),
                "{clip}: I400 must have no chroma planes"
            );
        }
    }
    assert!(
        checked > 0,
        "coverage_decode_no_panic: no vectors available"
    );
}

/// Diagnostic for the separate dav2d comparison. Its single-pass decoder
/// loses entropy sync on the multi-tile keyframe and its threaded output
/// can vary. The independent AVM display-order gate runs unconditionally.
#[test]
#[ignore = "dav2d is non-deterministic on cov-multitile"]
fn coverage_known_limitations() {
    for clip in ["cov-multitile-416x240.obu"] {
        let path = data(clip);
        if !path.exists() {
            continue;
        }
        let failures = full_clip_failures(&path);
        assert!(failures.is_empty(), "{clip}: {}", failures.join("; "));
    }
}

/// Reconstruct-and-compare a full clip with the FULL in-loop filter pipeline on
/// both decoders (deblock + CDEF + CCSO + loop-restoration); returns one failure
/// string per non-bit-exact plane. Same coding-order best-match harness as
/// `full_clip_failures`, but passes the filter flags through
/// `rav2d_decode_filters`/`dav2d_decode_filters_invisible`.
fn full_clip_filtered_failures(path: &PathBuf) -> Vec<String> {
    full_clip_mask_failures(path, DAV2D_INLOOPFILTER_ALL)
}

/// `full_clip_filtered_failures` for any DAV2D_INLOOPFILTER_* mask. rav2d gets
/// the same mask through RAV2D_FILT_OVERRIDE, since the public
/// InloopFilterType only exposes single filters and All.
fn full_clip_mask_failures(path: &PathBuf, bits: u32) -> Vec<String> {
    let reference = dav2d_decode_filters_invisible(path, bits);
    let got = if bits == DAV2D_INLOOPFILTER_ALL {
        rav2d_decode_filters(path, rav2d::InloopFilterType::All)
    } else {
        // SAFETY: the override is read once per decode; callers that pass a
        // partial mask are single-clip debug harnesses.
        unsafe { std::env::set_var("RAV2D_FILT_OVERRIDE", bits.to_string()) };
        let got = rav2d_decode_filters(path, rav2d::InloopFilterType::All);
        unsafe { std::env::remove_var("RAV2D_FILT_OVERRIDE") };
        got
    };
    let mut failures = Vec::new();
    if reference.is_empty() {
        failures.push("dav2d produced no frames".into());
        return failures;
    }
    if got.len() != reference.len() {
        failures.push(format!(
            "frame count mismatch (rav2d={}, dav2d={})",
            got.len(),
            reference.len()
        ));
        return failures;
    }
    let mut used = vec![false; reference.len()];
    for (gi, g) in got.iter().enumerate() {
        let mut best: Option<(usize, usize)> = None;
        for (ri, r) in reference.iter().enumerate() {
            if used[ri] || (r.w, r.h, r.bpc, r.layout) != (g.w, g.h, g.bpc, g.layout) {
                continue;
            }
            let diff: usize = (0..3)
                .map(|pl| {
                    r.planes[pl]
                        .iter()
                        .zip(g.planes[pl].iter())
                        .filter(|(a, b)| a != b)
                        .count()
                })
                .sum();
            if best.is_none_or(|(_, bd)| diff < bd) {
                best = Some((ri, diff));
            }
        }
        let Some((ri, _)) = best else {
            failures.push(format!("rav2d frame {gi}: no dav2d match"));
            continue;
        };
        used[ri] = true;
        let r = &reference[ri];
        let (ssh, _ssv) = ss(r.layout);
        for pl in 0..3 {
            let rp = &r.planes[pl];
            let gp = &g.planes[pl];
            if rp.len() != gp.len() {
                failures.push(format!(
                    "frame[{gi}] plane {pl} size differs ({} vs {})",
                    rp.len(),
                    gp.len()
                ));
                continue;
            }
            let diff = rp.iter().zip(gp.iter()).filter(|(a, b)| a != b).count();
            if diff != 0 {
                let first = rp.iter().zip(gp.iter()).position(|(a, b)| a != b).unwrap();
                let stride = if pl == 0 { r.w } else { (r.w + ssh) >> ssh } as usize;
                failures.push(format!(
                    "frame[{gi}] plane {pl}: {diff}/{} bytes differ; first @ ({},{}) ref={} got={}",
                    rp.len(),
                    first % stride,
                    first / stride,
                    rp[first],
                    gp[first]
                ));
            }
        }
    }
    failures
}

/// Full-corpus FILTERED gate: EVERY coding-order frame of EVERY shipped clip must
/// reconstruct bit-exact vs dav2d with the FULL in-loop filter pipeline on
/// (deblock + CDEF + CCSO + Wiener/PC-Wiener/GDF loop-restoration). Film grain
/// off on both. Keyframes are already covered by `bit_exact_filtered_sweep`; this
/// extends that guarantee to inter frames, which build deblock masks from inter
/// block tx-size/skip/mv/ref and exercise filter paths keyframes never reach.
#[test]
fn bit_exact_full_clip_filtered_sweep() {
    let clips = [
        "avm-v14.1.0-bus.64x64.l5.obu",
        "avm-v14.1.0-bus.64x64.l5.lossless.obu",
        "avm-v14.1.0-bus.64x64.l5.opfl0-refinemv0.obu",
        "avm-v14.1.0-bus.64x64.l1.sdp0.obu",
        "avm-v14.1.0-bus.64x64.l1.sdp1.obu",
        "avm-v14.1.0-bus.352x288.l5.seg1.obu",
        "avm-v14.1.0-bus.352x288.l10.deltaq1.obu",
        "avm-v14.1.0-bus.352x288.l1.partial_lossless.obu",
        "avm-v14.1.0-hm.64x64.l5.filmgrain.obu",
    ];
    let mut all = Vec::new();
    for clip in clips {
        let path = media(clip);
        if !path.exists() {
            eprintln!("skip: {path:?} not found");
            continue;
        }
        let failures = full_clip_filtered_failures(&path);
        if failures.is_empty() {
            eprintln!("{clip}: full clip filtered bit-exact");
        } else {
            for f in &failures {
                all.push(format!("{clip}: {f}"));
            }
        }
    }
    if !all.is_empty() {
        panic!(
            "full-clip filtered sweep not bit-exact:\n  {}",
            all.join("\n  ")
        );
    }
}

// ---------------------------------------------------------------------------
// High-bit-depth (10-bit, 16bpc storage) oracle.
// ---------------------------------------------------------------------------

/// Locate the first differing sample between two byte-packed (`bpc>8` → 2 bytes/
/// sample) plane sets, returning `(plane, sample_index, dav2d_val, rav2d_val)`.
fn first_hbd_divergence(r: &FramePlanes, g: &FramePlanes) -> Option<(usize, usize, u16, u16)> {
    let bytes = if r.bpc > 8 { 2usize } else { 1 };
    for pl in 0..3 {
        let rp = &r.planes[pl];
        let gp = &g.planes[pl];
        let n = rp.len().min(gp.len());
        let mut i = 0;
        while i + bytes <= n {
            if rp[i..i + bytes] != gp[i..i + bytes] {
                let rv = if bytes == 2 {
                    u16::from_le_bytes([rp[i], rp[i + 1]])
                } else {
                    rp[i] as u16
                };
                let gv = if bytes == 2 {
                    u16::from_le_bytes([gp[i], gp[i + 1]])
                } else {
                    gp[i] as u16
                };
                return Some((pl, i / bytes, rv, gv));
            }
            i += bytes;
        }
        if rp.len() != gp.len() {
            return Some((pl, n / bytes, 0, 0));
        }
    }
    None
}

/// AV2 §§7.13.3.14, 7.13.3.20 require extended warp on scaled references.
/// dav2d fddbc1b's warp_affine (src/recon_tmpl.c) selects its ordinary 8x8
/// affine kernel by size and shear alone. Its ext_warp fallback also assumes
/// unscaled coordinates and clips to the current picture's dimensions.
/// Its first difference here is coding picture 2, Y[1] = 115 instead of 117.
///
/// Both oracles use AVM v1.0.0 (966a7d7c), with the displayed MD5 taken from
/// the unmodified decoder: `avmdec --codec=av2 --i420 --threads=1
/// --output-bit-depth=10 -o out.yuv resize-10bit-superres.obu`.
///
/// For the unfiltered Y/U/V MD5s, instrument av2_decode_tg_tiles_and_wrapup
/// in av2/decoder/decodeframe.c. Just before deblocking, hash each plane of
/// `cm->cur_frame->buf` in coding order, using cropped rows of little-endian
/// u16 samples without stride padding. Bypass all in-loop filters up to
/// `if (!pbi->dcb.corrupted)` so references also stay unfiltered.
#[test]
fn bit_exact_scaled_ref_sweep() {
    const UNFILTERED: [[&str; 3]; 11] = [
        [
            "0c2ca0d6a8c896dc0f937d302761516b",
            "940ba8b2e2e8cbee828087a63a3101d3",
            "0393f2c3990330e82198d3df4177344c",
        ],
        [
            "a25aee43d39e650c49b13d81d5e04b52",
            "37dd3536712dd5beb31934bb68b9d672",
            "fa44b98dfee6fe9f1b85b16644cf954a",
        ],
        [
            "ba138a70f3817fbc8fa0df49380cba14",
            "00fd660af73b9e83b5fb7725131bceaa",
            "95e8f2f7edbe0ef42fae0e1c21885a95",
        ],
        [
            "5e9dd8d089b13dcd411a120a4906aa94",
            "f6c5eadeba4612b4606c98c146e3de74",
            "82bdd1ddb295646739d166414653655d",
        ],
        [
            "008baa8d8d49446102b0e4622ec37c77",
            "00fd660af73b9e83b5fb7725131bceaa",
            "95e8f2f7edbe0ef42fae0e1c21885a95",
        ],
        [
            "1eb260cd95352aab960245a8d85f4ee5",
            "8edcf06c5906622bbd0f0c55578b61b2",
            "9840e16ea7f4c7f815dd393e25a36bf0",
        ],
        [
            "025b6a5985ab66b0cb559611ad08ae52",
            "8de047b24a478924bf50b7d4fe2221d6",
            "b83a4bfa64ccc19bb5e8c056c5a536c4",
        ],
        [
            "a19e7e28cdb794bb2e9fe22b0e3bc38f",
            "4e1ecbc09ff4eea52f95d5c65a0a13d0",
            "f17f903355946349b9e9e9f3995b58a2",
        ],
        [
            "c2834c24c348f4768817822767395c97",
            "1f67c3ed1063514bdf1b893385018ef3",
            "e4d8fc914bb19cd66438f875f7d4dbd0",
        ],
        [
            "2c9a3daeeb2dc821e52f7dc6ccd83f06",
            "fa1fdf76e8c41241e2d4e15a7a275e16",
            "b3d9f338f5fe42189a0ac2f27e7ab75b",
        ],
        [
            "9891e936a5f0a12390c486f9e5a2cd82",
            "2af79bcd77d2634a830a0162b95fb2e1",
            "e70b9872e9bdb9884bf2057c66b40630",
        ],
    ];
    const DISPLAYED: &str = "1453479ace82d13c68801fd528d76dca";
    let path = data("resize-10bit-superres.obu");
    let check_layout = |i: usize, frame: &FramePlanes, side: i32| {
        assert_eq!(
            (frame.w, frame.h, frame.bpc, frame.layout),
            (side, side, 10, rav2d::PixelLayout::I420 as i32),
            "frame {i}"
        );
        let y = (side * side) as usize * 2;
        assert_eq!(
            frame.planes.each_ref().map(Vec::len),
            [y, y / 4, y / 4],
            "frame {i}"
        );
    };

    let coded = rav2d_decode(&path);
    assert_eq!(coded.len(), UNFILTERED.len());
    for (i, (frame, expected)) in coded.iter().zip(UNFILTERED).enumerate() {
        check_layout(i, frame, if i == 0 { 128 } else { 64 });
        for (pl, (plane, digest)) in frame.planes.iter().zip(expected).enumerate() {
            let mut hash = Md5::new();
            hash.update(plane);
            assert_eq!(hash.finish(), digest, "coding picture {i}, plane {pl}");
        }
    }

    // Coding picture 2 has display hint 9 and implicit_output_picture=1.
    // It is the last picture in display order, but occurs only once in
    // coding order. There is no explicit SEF OBU.
    let raw_display = decode_filtered(&path, rav2d::InloopFilterType::None, false);
    assert_eq!(raw_display.len(), 10);
    let deferred = &raw_display[9];
    check_layout(9, deferred, 64);
    assert_eq!(
        first_hbd_divergence(&coded[2], deferred),
        None,
        "last display must show coding picture 2"
    );

    let displayed = rav2d_decode_display(&path);
    assert_eq!(displayed.len(), 10);
    let mut output = Md5::new();
    for (i, frame) in displayed.iter().enumerate() {
        check_layout(i, frame, 64);
        for plane in &frame.planes {
            output.update(plane);
        }
    }
    assert_eq!(output.finish(), DISPLAYED, "filtered display order");
}

/// Bit-exact reconstruction for 10-bit (HBD) streams. Decodes the locally-staged
/// 10-bit vectors with both dav2d and rav2d (in-loop filters and film grain off,
/// invisible frames emitted in coding order) and asserts every plane of every
/// frame is byte-identical — the 16bpc analogue of the 8bpc full-clip sweep.
#[test]
fn bit_exact_hbd_sweep() {
    let clips = [
        "hbd-10bit-128x128-intra.obu",
        "hbd-10bit-128x128-8f.obu",
        "hbd-10bit-128x128-filters.obu",
        "hbd-10bit-128x128-grain.obu",
    ];
    let mut all = Vec::new();
    for clip in clips {
        let path = data(clip);
        if !path.exists() {
            eprintln!("skip: {path:?} not found");
            continue;
        }
        let reference = dav2d_decode_invisible(&path);
        let got = rav2d_decode(&path);
        assert!(!reference.is_empty(), "{clip}: dav2d produced no frames");
        assert_eq!(reference[0].bpc, 10, "{clip}: expected 10-bit dav2d output");

        if got.len() != reference.len() {
            all.push(format!(
                "{clip}: frame count mismatch (dav2d={}, rav2d={})",
                reference.len(),
                got.len()
            ));
            continue;
        }
        let mut clip_ok = true;
        for (fi, (r, g)) in reference.iter().zip(got.iter()).enumerate() {
            if (r.w, r.h, r.bpc, r.layout) != (g.w, g.h, g.bpc, g.layout) {
                all.push(format!("{clip} frame {fi}: dims/bpc mismatch"));
                clip_ok = false;
                continue;
            }
            if let Some((pl, idx, rv, gv)) = first_hbd_divergence(r, g) {
                all.push(format!(
                    "{clip} frame {fi}: first diff plane {pl} sample {idx} dav2d={rv} rav2d={gv}"
                ));
                clip_ok = false;
            }
        }
        if clip_ok {
            eprintln!("{clip}: HBD bit-exact ({} frames)", got.len());
        }
    }
    if !all.is_empty() {
        panic!("HBD sweep not bit-exact:\n  {}", all.join("\n  "));
    }
}

/// Bit-exact HBD reconstruction with a SINGLE in-loop filter enabled on both
/// decoders, once per filter. Slices the HBD filter port so each ported stage
/// is validated in isolation against dav2d at 10-bit. On the staged vectors
/// CDEF, CCSO and GDF actually engage; deblock and Wiener are no-ops there
/// (levels off in the streams) but still assert the stages do not corrupt.
#[test]
fn bit_exact_hbd_perfilter_sweep() {
    let clips = [
        "hbd-10bit-128x128-intra.obu",
        "hbd-10bit-128x128-8f.obu",
        "hbd-10bit-128x128-filters.obu",
        "hbd-10bit-128x128-grain.obu",
    ];
    // (dav2d DAV2D_INLOOPFILTER_* bit, matching rav2d setting)
    let filters = [
        ("deblock", 1u32, rav2d::InloopFilterType::Deblock),
        ("cdef", 2, rav2d::InloopFilterType::Cdef),
        ("ccso", 4, rav2d::InloopFilterType::Restoration),
        ("wiener", 8, rav2d::InloopFilterType::Wiener),
        ("gdf", 16, rav2d::InloopFilterType::Gdf),
    ];
    let mut all = Vec::new();
    for clip in clips {
        let path = data(clip);
        if !path.exists() {
            eprintln!("skip: {path:?} not found");
            continue;
        }
        for (name, dav_mask, rav_filter) in filters {
            let reference = dav2d_decode_filters_invisible(&path, dav_mask);
            let got = rav2d_decode_filters(&path, rav_filter);
            assert!(!reference.is_empty(), "{clip}: dav2d produced no frames");

            if got.len() != reference.len() {
                all.push(format!(
                    "{clip} [{name}]: frame count mismatch (dav2d={}, rav2d={})",
                    reference.len(),
                    got.len()
                ));
                continue;
            }
            for (fi, (r, g)) in reference.iter().zip(got.iter()).enumerate() {
                if let Some((pl, idx, rv, gv)) = first_hbd_divergence(r, g) {
                    all.push(format!(
                        "{clip} [{name}] frame {fi}: first diff plane {pl} sample {idx} dav2d={rv} rav2d={gv}"
                    ));
                }
            }
        }
    }
    if !all.is_empty() {
        panic!(
            "HBD per-filter sweep not bit-exact:\n  {}",
            all.join("\n  ")
        );
    }
}

/// Bit-exact reconstruction for 10-bit (HBD) streams with the full in-loop
/// filter pipeline ON (film grain off). The HBD analogue of
/// `bit_exact_full_clip_filtered_sweep`: proves deblock/CDEF/CCSO/LR run for
/// `BitDepth16` and match dav2d byte-for-byte.
#[test]
fn bit_exact_hbd_filtered_sweep() {
    let clips = [
        "hbd-10bit-128x128-intra.obu",
        "hbd-10bit-128x128-8f.obu",
        "hbd-10bit-128x128-filters.obu",
        "hbd-10bit-128x128-grain.obu",
    ];
    let mut all = Vec::new();
    for clip in clips {
        let path = data(clip);
        if !path.exists() {
            eprintln!("skip: {path:?} not found");
            continue;
        }
        let reference = dav2d_decode_filters_invisible(&path, DAV2D_INLOOPFILTER_ALL);
        let got = rav2d_decode_filters(&path, rav2d::InloopFilterType::All);
        assert!(!reference.is_empty(), "{clip}: dav2d produced no frames");
        assert_eq!(reference[0].bpc, 10, "{clip}: expected 10-bit dav2d output");

        if got.len() != reference.len() {
            all.push(format!(
                "{clip}: frame count mismatch (dav2d={}, rav2d={})",
                reference.len(),
                got.len()
            ));
            continue;
        }
        let mut clip_ok = true;
        for (fi, (r, g)) in reference.iter().zip(got.iter()).enumerate() {
            if (r.w, r.h, r.bpc, r.layout) != (g.w, g.h, g.bpc, g.layout) {
                all.push(format!("{clip} frame {fi}: dims/bpc mismatch"));
                clip_ok = false;
                continue;
            }
            if let Some((pl, idx, rv, gv)) = first_hbd_divergence(r, g) {
                all.push(format!(
                    "{clip} frame {fi}: first diff plane {pl} sample {idx} dav2d={rv} rav2d={gv}"
                ));
                clip_ok = false;
            }
        }
        if clip_ok {
            eprintln!("{clip}: HBD filtered bit-exact ({} frames)", got.len());
        }
    }
    if !all.is_empty() {
        panic!("HBD filtered sweep not bit-exact:\n  {}", all.join("\n  "));
    }
}

/// Film-grain application at 10-bit: decode the avm-encoded grain vector with
/// grain synthesis ON in both decoders (plus full in-loop filters) and require
/// byte-identical output. End-to-end gate for the HBD grain kernels
/// (generate_grain, scaling LUT sized 1<<bitdepth, fgy/fguv at depth).
#[test]
fn bit_exact_hbd_grain_applied() {
    let clip = "hbd-10bit-128x128-grain.obu";
    let path = data(clip);
    if !path.exists() {
        eprintln!("skip: {path:?} not found");
        return;
    }
    let reference = dav2d_decode_grain(&path);
    let got = rav2d_decode_grain(&path);
    assert!(!reference.is_empty(), "{clip}: dav2d produced no frames");
    assert_eq!(reference[0].bpc, 10, "{clip}: expected 10-bit dav2d output");
    assert_eq!(
        got.len(),
        reference.len(),
        "{clip}: frame count mismatch (dav2d={}, rav2d={})",
        reference.len(),
        got.len()
    );
    let mut all = Vec::new();
    for (fi, (r, g)) in reference.iter().zip(got.iter()).enumerate() {
        if let Some((pl, idx, rv, gv)) = first_hbd_divergence(r, g) {
            all.push(format!(
                "{clip} frame {fi}: first diff plane {pl} sample {idx} dav2d={rv} rav2d={gv}"
            ));
        }
    }
    if !all.is_empty() {
        panic!("HBD grain-applied not bit-exact:\n  {}", all.join("\n  "));
    }
}

/// Smoke test: rav2d must *decode* the 10-bit vectors (produce 10-bit output of
/// the right geometry) without panicking, even before the pixels are bit-exact.
/// Unlike the bit-exact oracle this is not `#[ignore]`d, so it guards the HBD
/// plumbing (header parse, allocation, decode loop) against regressions.
#[test]
fn hbd_decode_smoke() {
    for clip in ["hbd-10bit-128x128-intra.obu", "hbd-10bit-128x128-8f.obu"] {
        let path = data(clip);
        if !path.exists() {
            eprintln!("skip: {path:?} not found");
            continue;
        }
        let got = rav2d_decode(&path);
        assert!(!got.is_empty(), "{clip}: rav2d produced no frames");
        for (fi, g) in got.iter().enumerate() {
            assert_eq!(g.bpc, 10, "{clip} frame {fi}: expected 10-bit output");
            assert_eq!(g.w, 128, "{clip} frame {fi}: width");
            assert_eq!(g.h, 128, "{clip} frame {fi}: height");
            // 10-bit Y plane is 128*128 samples * 2 bytes.
            assert_eq!(
                g.planes[0].len(),
                128 * 128 * 2,
                "{clip} frame {fi}: Y plane size"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Multithreading determinism gate.
// ---------------------------------------------------------------------------

/// Assert byte-identical multi-threaded vs single-threaded decode.
///
/// rav2d's single-thread path is the bit-exact reference (validated against
/// dav2d by every `bit_exact_*` oracle). This gate proves the threaded path
/// (`n_threads = 4`) produces output byte-for-byte identical to `n_threads = 1`
/// for every shipped clip — the parallel display passes (output-frame copy,
/// film-grain synthesis over disjoint row bands) must not perturb a single byte.
///
/// Run with full in-loop filters and film grain APPLIED so the parallelised
/// grain path is exercised on the grain clip. Also covers the 10-bit vectors so
/// the HBD output copy threads correctly. Needs no dav2d, so it stands alone as
/// a determinism guard.
#[test]
fn mt_matches_single_thread() {
    // Every vector that decodes correctly, not a hand-picked list: the qm1
    // clip was added after this test and differed between 1 and 4 threads
    // for months without anything noticing.
    let mut clips: Vec<PathBuf> = std::fs::read_dir(media(""))
        .map(|entries| {
            entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "obu"))
                .collect()
        })
        .unwrap_or_default();
    clips.extend(avmenc_vectors());
    clips.sort();
    let data_clips = ["hbd-10bit-128x128-intra.obu", "hbd-10bit-128x128-8f.obu"];

    let mut failures = Vec::new();
    let mut checked = 0usize;

    let mut check = |name: &str, path: &PathBuf| {
        if !path.exists() {
            eprintln!("skip: {path:?} not found");
            return;
        }
        // Film grain applied so the parallel grain kernel is exercised; it is a
        // no-op on non-grain clips (byte-identical copy either way).
        for &apply_grain in &[false, true] {
            let st = rav2d_decode_threads(path, 1, apply_grain);
            let mt = rav2d_decode_threads(path, 4, apply_grain);
            if st.len() != mt.len() {
                failures.push(format!(
                    "{name} (grain={apply_grain}): frame count st={} mt={}",
                    st.len(),
                    mt.len()
                ));
                continue;
            }
            for (i, (s, m)) in st.iter().zip(mt.iter()).enumerate() {
                if (s.w, s.h, s.bpc, s.layout) != (m.w, m.h, m.bpc, m.layout) {
                    failures.push(format!(
                        "{name} (grain={apply_grain}): frame {i} params differ"
                    ));
                    continue;
                }
                for pl in 0..3 {
                    if s.planes[pl] != m.planes[pl] {
                        failures.push(format!(
                            "{name} (grain={apply_grain}): frame {i} plane {pl} bytes differ (mt != st)"
                        ));
                    }
                }
            }
            checked += 1;
        }
    };

    for clip in &clips {
        let name = clip.file_name().unwrap().to_string_lossy().to_string();
        check(&name, clip);
    }
    for clip in data_clips {
        check(clip, &data(clip));
    }

    assert!(
        checked > 0,
        "mt_matches_single_thread: no clips available to check"
    );
    if !failures.is_empty() {
        panic!(
            "multi-threaded decode is NOT byte-identical to single-thread:\n  {}",
            failures.join("\n  ")
        );
    }
    eprintln!(
        "mt_matches_single_thread: {checked} decode configs byte-identical (n_threads 1 vs 4)"
    );
}

// Original 8-bit ramps and moving textures, encoded by AVM 1.0.0 with
// variance AQ segment choices forced at encode time. Whole-stream digests
// from the unmodified avmdec --threads=1 --rawvideo, packed Y, U, V.
// The first three alternate lossless Y cells over lossy chroma with SDP.
// The last two inherit ID 15 and code adjacent temporal predictions,
// respectively. Both include a subsequent picture using the updated state.
#[test]
fn bit_exact_segment_inheritance_prediction_and_lossless_cdef() {
    for (name, side, layout, count, md5) in [
        (
            "cdef-sdp-420.obu",
            16,
            1,
            1,
            "b78c4ca2b09e7773ec991e6349ed2cdc",
        ),
        (
            "cdef-sdp-422.obu",
            16,
            2,
            1,
            "078744f7a94ccb013d98569c6e85adf6",
        ),
        (
            "cdef-sdp-444.obu",
            16,
            3,
            1,
            "4c792719d3e5e26699c37199854c6091",
        ),
        (
            "segmap-inherit-15.obu",
            16,
            1,
            3,
            "ed83bdcfb1d17485a274924c4a16b724",
        ),
        (
            "segpred-cdf.obu",
            16,
            1,
            3,
            "638b5d6e13fcb31062c95b5fd2b9aa26",
        ),
    ] {
        check_square_display(name, side, layout, count, md5);
    }
}

// AVM v1.0.0, 8-bit I420 moving gradients and patterns, --enable-sframe=1,
// distance 2 (QP 116) or 4 (QP 96, lag 10). Repeat the original sequence
// header before each RAS where missing. Stock avmdec gives identical
// display bytes before and after the insertion. The last stream exercises
// projection from frames which themselves referenced restricted slots.
#[test]
fn bit_exact_switch_and_ras_reference_history() {
    for (name, side, count, md5) in [
        (
            "switch-explicit.obu",
            64,
            6,
            "d5ef62af0a09adc4d67abce564b69fd1",
        ),
        (
            "ras-restricted.obu",
            64,
            6,
            "abf38d5403ac92702802634cddf997ef",
        ),
        (
            "ras-unrestricted.obu",
            64,
            6,
            "7e3466b4ee1378435a3e6e300b3298cc",
        ),
        (
            "ras-reordered.obu",
            48,
            11,
            "00b9ed05d6b025caebbe671ccf1a50da",
        ),
    ] {
        check_square_display(name, side, 1, count, md5);
    }
}

// AVM v1.0.0 tiles, repacked with §5.4.1 dependency rows. Two layers
// of 64x64 8-bit I420; the switching clips use --enable-sframe=1,
// --sframe-dist=1, --lag-in-frames=0, --qp=128. Each MD5 covers the
// ordered display planes from avmdec, not a sorted set of frames.
#[test]
fn embedded_and_temporal_layers_keep_their_own_reference_masks() {
    for (name, count, md5) in [
        (
            "mt-direct-dependencies.obu",
            4,
            "0c8fd019a27c120940b4dc3fcc81aa8b",
        ),
        (
            "ras-m7-restricted.obu",
            4,
            "a587d1327cadb8bfe9647e678ffa195b",
        ),
        (
            "switch-empty-intra.obu",
            3,
            "9d177f2f6a23306583c227bbfba39680",
        ),
    ] {
        check_square_display(name, 64, 1, count, md5);
    }
}

#[test]
fn empty_switch_reference_list_cannot_predict_an_inter_block() {
    use rav2d::{Data, Decoder, Rav2dError, Settings};

    // The M1 switch has no self dependency and explicitly signals zero
    // references, but this tile attempts to read one (§6.19.7.11).
    let input = include_bytes!("data/switch-empty-inter.obu");
    let mut decoder = Decoder::open(&Settings::default()).unwrap();
    decoder.send_data(Some(Data::wrap(input.to_vec()))).unwrap();
    decoder.get_picture().unwrap();
    decoder.get_picture().unwrap();
    assert!(matches!(
        decoder.get_picture(),
        Err(Rav2dError::InvalidData)
    ));
}

// AVM 1.0.0, 96x96 two-layer ramp with a 17-frame lookahead. At M1
// hint 3 the two future pictures at hint 8 have distinct layer scores.
#[test]
fn bit_exact_implicit_reference_tie() {
    check_square_display(
        "mt-reference-tie.obu",
        96,
        1,
        20,
        "a612b114b0baec8b5431d6fd6f7dbc64",
    );
}

// AVM 1.0.0 two-layer streams. Reordered TIP, explicit redisplay and
// independent layers with equal hints. Hashes cover avmdec's display order.
#[test]
fn embedded_output_uses_the_hint_and_layer_once_per_producer() {
    for (name, count, digest) in [
        ("mt-delayed-tip.obu", 12, "3afaf1296b0934a9444c08f09e730c11"),
        ("mt-delayed-show.obu", 6, "48f421e1403f2dec1086e147aca5655d"),
        (
            "mt-delayed-switch.obu",
            5,
            "d990c07034ca0048ce45a3931a5be7bb",
        ),
    ] {
        check_square_display(name, 64, 1, count, digest);
    }
}

#[test]
fn delayed_layers_release_on_the_triggering_temporal_unit() {
    use rav2d::{Data, Decoder, Rav2dError, Settings};

    let stream = include_bytes!("data/mt-delayed-tip.obu");
    let offsets = [
        0,
        74,
        88,
        120,
        127,
        134,
        153,
        161,
        169,
        176,
        184,
        191,
        stream.len(),
    ];
    // Independently recorded at AVM's output call for each input TU.
    let counts = [1, 1, 0, 0, 1, 0, 0, 3, 1, 1, 1, 3];
    let mut decoder = Decoder::open(&Settings::default()).unwrap();
    let mut position = 0;
    for (range, n) in offsets.windows(2).zip(counts) {
        decoder
            .send_data(Some(Data::wrap(stream[range[0]..range[1]].to_vec())))
            .unwrap();
        for _ in 0..n {
            let pic = decoder.get_picture().unwrap();
            let h = pic.frame_hdr.as_ref().unwrap();
            assert_eq!(
                (h.display_order_hint, h.mlayer_id),
                (position / 2, (position % 2) as u8)
            );
            position += 1;
        }
        assert!(matches!(decoder.get_picture(), Err(Rav2dError::Again)));
    }
    assert_eq!(position, 12);
    decoder.send_data(None).unwrap();
    assert!(matches!(decoder.get_picture(), Err(Rav2dError::Eof)));

    // Coded-order callers must not receive a second copy on drain,
    // including if the whole packet is submitted immediately before EOF.
    let mut coded = Decoder::open(&Settings {
        output_invisible_frames: true,
        ..Default::default()
    })
    .unwrap();
    coded.send_data(Some(Data::wrap(stream.to_vec()))).unwrap();
    coded.send_data(None).unwrap();
    for _ in 0..12 {
        coded.get_picture().unwrap();
    }
    assert!(matches!(coded.get_picture(), Err(Rav2dError::Eof)));
}

fn check_square_display(name: &str, side: i32, layout: i32, count: usize, md5: &str) {
    for threads in [1, 4] {
        let frames = decode_threaded_output(&data(name), threads, false, false);
        assert_eq!(frames.len(), count, "{name} with {threads} threads");
        let mut output = Md5::new();
        for f in frames {
            assert_eq!(
                (f.w, f.h, f.bpc, f.layout),
                (side, side, 8, layout),
                "{name}"
            );
            for plane in &f.planes {
                output.update(plane);
            }
        }
        assert_eq!(output.finish(), md5, "{name} with {threads} threads");
    }
}

// AVM v1.0.0, --enable-bru=1 --enable-tip=0 --cpu-used=4 --lag-in-frames=0
// --sb-size=64 --end-usage=q --qp=138. All pictures are immediate. Compare
// packed Y/U/V in display order with avmdec --rawvideo --threads=1
// --skip-film-grain --output-bit-depth=10. dav2d skips the use_bru bit.
#[test]
fn bit_exact_bru_inactive_and_following_inter() {
    // A 96x80 grid alternating between two levels. Hints 3 and 4 update
    // different slots without tile data. Hint 5 uses the saved primary CDF.
    let path = data("bru-inactive-10bit.obu");
    for threads in [1, 4] {
        let frames = rav2d_decode_threads(&path, threads, false);
        assert_eq!(frames.len(), 6);
        let mut output = Md5::new();
        for frame in &frames {
            assert_eq!((frame.w, frame.h, frame.bpc, frame.layout), (96, 80, 10, 1));
            for plane in &frame.planes {
                output.update(plane);
            }
        }
        assert_eq!(frames[3].planes, frames[1].planes);
        assert_eq!(frames[4].planes, frames[2].planes);
        assert_eq!(output.finish(), "3c531ce657a23a6c9e70d68a8653f9c4");
    }
}

// Same AVM build and options as above with --tile-columns=1. The first
// three I420 frames have constant Y/U/V 50/78/106 (scaled to depth).
// Hints 3..5 add 45 + (hint-3)*3 in a 28x20 area, hint 5 also adds 24
// everywhere. The rectangle starts at (0,0) or (192,192), respectively.
// The latter stream adds --tile-rows=1 --num-tile-groups=2.
#[test]
fn bit_exact_bru_partial_updates() {
    for (name, size, count, md5) in [
        (
            "bru-tiles-10bit.obu",
            (320, 128, 10, 1),
            6,
            "ca4f28c1eba7c5da661a0dab25d4a2e2",
        ),
        (
            "bru-groups.obu",
            (256, 256, 8, 1),
            6,
            "492dd16c79118983e26d470920baa6df",
        ),
        // A NEWMV at the left edge of the active SB reads the precision
        // context of a support SB. Same flat I420 background as above,
        // one tile, --enable-flex-mvres=1 --enable-adaptive-mvd=0.
        // Relative to x0, add the pattern at x = X - x0 + displacement
        // for X >= x0 and 0 <= x < 64. Y is the luma row. Displacements
        // are 0, 0, 0, 7, 10. Scale to bit depth after adding the pattern.
        // 8-bit: x0=64, (x*Y/64 + 2*x + Y) % 106, --qp=118 --cpu-used=4.
        (
            "bru-motion-8bit.obu",
            (192, 64, 8, 1),
            5,
            "65e52b36877a6788bb1d4ffae4679f31",
        ),
        // 10-bit: x0=128, 2*((7*x + 15*Y) % 53), --qp=126 --cpu-used=8.
        (
            "bru-motion-10bit.obu",
            (256, 64, 10, 1),
            5,
            "b00326845c1ce67654ed58ca603719ab",
        ),
    ] {
        for threads in [1, 4] {
            let frames = rav2d_decode_threads(&data(name), threads, false);
            assert_eq!(frames.len(), count, "{name} at {threads} thread(s)");
            let mut output = Md5::new();
            for frame in &frames {
                assert_eq!((frame.w, frame.h, frame.bpc, frame.layout), size);
                for plane in &frame.planes {
                    output.update(plane);
                }
            }
            assert_eq!(output.finish(), md5);
        }
    }
}

// First three temporal units from AVM 1.0.0 --obu --limit=9 --passes=1
// --cpu-used=9 --threads=1 --lag-in-frames=4 --width=178 --height=84
// --qp=114 --end-usage=q --i444 --bit-depth=10 --input-bit-depth=10.
// Plane p of frame t is (17*x + 67*y + 3*x*y + 191*p + 47*t) & 1023.
// Picture 2 uses NEARMV at (172,64), a clipped 16x4 block. Dropping
// the aligned above candidate changes DRL index 2 from (0,0) to (0,-16).
#[test]
fn bit_exact_rightmost_top_at_superblock_edge() {
    let clip = data("sb-row-right-edge-444-10bit.obu");
    for threads in [1, 4] {
        let frames = decode_threaded_output(&clip, threads, false, false);
        assert_eq!(frames.len(), 3, "{threads} threads");
        let mut output = Md5::new();
        for frame in &frames {
            assert_eq!(
                (frame.w, frame.h, frame.bpc, frame.layout),
                (178, 84, 10, 3)
            );
            for plane in &frame.planes {
                output.update(plane);
            }
        }
        assert_eq!(output.finish(), "5e6d4dbd9fc26f702666bfb5d6e6589e");
    }
}

// AVM 1.0.0 --film-grain-test=1. Per-plane metadata describes the
// visible reconstruction. Hash avmdec --rawvideo with and without
// --skip-film-grain. The 32x32 coded frame has a 29x29 output window
// starting at (2, 1) for I422 and (1, 1) for I444.
#[test]
fn bit_exact_cropped_film_grain() {
    for (name, layout, depth, raw, display) in [
        (
            "grain-crop-422.obu",
            2,
            8,
            "6620e1a4c177e94529bc0e727d3df1e4",
            "5079b1fa7f4fc49ce64902a86e501379",
        ),
        (
            "grain-crop-422-10bit.obu",
            2,
            10,
            "bd70147bca119a6538c22ee206dc64c0",
            "ec556707ca6e2024db325a18478f4e02",
        ),
        (
            "grain-crop-444.obu",
            3,
            8,
            "d81a26e0fff0baed1021a29aed8df827",
            "c23c7489aa0a1aa6b27faf96342662b5",
        ),
        (
            "grain-crop-444-10bit.obu",
            3,
            10,
            "c61270007928cff34deda0e13da23702",
            "5962ea08f2bf418bdc0dfa8da09f274d",
        ),
    ] {
        for threads in [1, 4] {
            let decoded = rav2d_decode_threads(&data(name), threads, false);
            let grained = rav2d_decode_threads(&data(name), threads, true);
            assert_eq!(decoded.len(), grained.len(), "{name}");
            let mut raw_hash = Md5::new();
            let mut display_hash = Md5::new();
            for (a, b) in decoded.iter().zip(&grained) {
                for frame in [a, b] {
                    assert_eq!(
                        (frame.w, frame.h, frame.bpc, frame.layout),
                        (32, 32, depth, layout)
                    );
                }
                for plane in 0..3 {
                    let bps = if depth == 8 { 1 } else { 2 };
                    let sx = usize::from(layout == 2 && plane != 0);
                    let stride = (32 >> sx) * bps;
                    let start = if layout == 2 && plane == 0 {
                        2 * bps
                    } else {
                        bps
                    };
                    let end = start + ((29 + sx) >> sx) * bps;
                    for y in 0..32 {
                        let row = y * stride..(y + 1) * stride;
                        let src = &a.planes[plane][row.clone()];
                        let dst = &b.planes[plane][row];
                        if (1..30).contains(&y) {
                            raw_hash.update(&src[start..end]);
                            display_hash.update(&dst[start..end]);
                            assert_eq!(&src[..start], &dst[..start]);
                            assert_eq!(&src[end..], &dst[end..]);
                        } else {
                            assert_eq!(src, dst);
                        }
                    }
                }
            }
            assert_eq!(raw_hash.finish(), raw, "{name} with {threads} threads");
            assert_eq!(
                display_hash.finish(),
                display,
                "{name} with {threads} threads"
            );
        }
    }
}

// The first coded picture in the 4:2:2 clip uses slot 0. Define an unused
// monochrome model (slot 5), replace it on a later SEF, then reuse slot 0.
// Visible-plane MD5s from AVM 1.0.0 avmdec --rawvideo with/without --skip-film-grain.
#[test]
fn film_grain_slots_are_bound_when_a_frame_or_sef_selects_them() {
    use rav2d::{Data, Decoder, Rav2dError, Settings};

    let clip = include_bytes!("data/grain-crop-422.obu");
    let (prefix, model, key) = (&clip[..28], &clip[28..143], &clip[143..285]);
    let mono = [5, 0x5c, 0x20, 0x40, 0, 0x20];
    let mut fifth = model.to_vec();
    fifth[2] = 1 << 5;
    let mut repeated_point = fifth.clone();
    repeated_point[7] = 1; // second Y increment = 0
    let td = [1, 8];
    // Show reference 0 with grain seed 0x1234, varying the model and hint.
    let sef5 = [6, 0x30, 0xc0, 0x0e, 0x89, 0x1a, 0x40];
    let sef6 = [6, 0x30, 0xc0, 0x0f, 0x09, 0x1a, 0x40];
    let sef0 = [6, 0x30, 0xc0, 0x14, 0x09, 0x1a, 0x40];
    let push = |dec: &mut Decoder, parts: &[&[u8]]| {
        dec.send_data(Some(Data::wrap(parts.concat()))).unwrap();
        dec.get_picture()
    };
    for (apply_grain, expected) in [
        (false, "f4cc1d6233893d2578530db7022e4081"),
        (true, "494ba92d3f3d40ecdb30dde66a951607"),
    ] {
        let mut dec = Decoder::open(&Settings {
            apply_grain,
            n_threads: 1,
            strict_std_compliance: true,
            ..Settings::default()
        })
        .unwrap();
        assert!(matches!(
            push(&mut dec, &[prefix, &mono, model]),
            Err(Rav2dError::Again)
        ));
        let first = push(&mut dec, &[key]).unwrap();
        assert!(first.fgm.is_some());
        // A failed synthetic bridge must consume its pending prefix just
        // like a failed coded frame. The previous model remains intact.
        assert!(matches!(
            push(&mut dec, &[&td, &fifth]),
            Err(Rav2dError::Again)
        ));
        assert!(matches!(
            dec.reconstruct_bridge(
                0,
                first.frame_hdr.as_ref().unwrap(),
                (0, 0),
                1,
                (0, 0, 0),
                true
            ),
            Err(Rav2dError::InvalidParam)
        ));
        assert!(matches!(
            push(&mut dec, &[&sef5]),
            Err(Rav2dError::InvalidData)
        ));
        // Duplicate slot, broken curve and missing slot 6 each invalidate
        // the entire prefix. Slot 5 stays monochrome after every failure.
        let invalid: &[&[&[u8]]] = &[
            &[&td, &fifth, &fifth, &sef5],
            &[&td, &fifth, &td, &sef5],
            &[&td, &repeated_point, &sef5],
            &[&td, &fifth, &sef6],
        ];
        for bad in invalid {
            assert!(matches!(push(&mut dec, bad), Err(Rav2dError::InvalidData)));
            assert!(matches!(
                push(&mut dec, &[&td, &sef5]),
                Err(Rav2dError::InvalidData)
            ));
        }
        let valid: &[&[&[u8]]] = &[&[&td, &fifth, &sef5], &[&td, &sef0]];
        for parts in valid {
            let pic = push(&mut dec, parts).unwrap();
            assert_eq!(pic.frame_hdr.as_ref().unwrap().film_grain.seed, 0x1234);
            let mut hash = Md5::new();
            for (plane, (x, width)) in [(2, 29), (1, 15), (1, 15)].into_iter().enumerate() {
                for row in pic.plane_rows_bytes(plane).skip(1).take(29) {
                    hash.update(&row[x..x + width]);
                }
            }
            assert_eq!(hash.finish(), expected);
        }
        // An unused trailing definition alone produces no output.
        assert!(matches!(
            push(&mut dec, &[&td, &mono]),
            Err(Rav2dError::Again)
        ));
        dec.send_data(None).unwrap();
        assert!(matches!(dec.get_picture(), Err(Rav2dError::Eof)));
        // A repeated sequence alone does not replace the active model.
        assert!(push(&mut dec, &[prefix, &sef0]).unwrap().fgm.is_some());
        // The same SH on a new CLK does require independent availability.
        assert!(matches!(
            push(&mut dec, &[prefix, key]),
            Err(Rav2dError::InvalidData)
        ));
        assert!(push(&mut dec, &[prefix, model, key]).unwrap().fgm.is_some());
        dec.flush();
        // Configuration sent before the first delimiter is external.
        // Identical in-band repetitions leave it available at the next CLK.
        assert!(matches!(
            push(&mut dec, &[&prefix[2..], model]),
            Err(Rav2dError::Again)
        ));
        for parts in [&[&td[..], key][..], &[&td, model, key], &[&td, key]] {
            assert!(push(&mut dec, parts).unwrap().fgm.is_some());
        }
        // A real change supersedes the external binding. Replacing the
        // new model with the old values does not restore external status.
        let mut changed = model.to_vec();
        changed[113] ^= 1;
        assert!(push(&mut dec, &[&td, &changed, key]).unwrap().fgm.is_some());
        assert!(push(&mut dec, &[&td, model, key]).unwrap().fgm.is_some());
        assert!(matches!(
            push(&mut dec, &[&td, key]),
            Err(Rav2dError::InvalidData)
        ));
        dec.flush();
        assert!(matches!(
            push(&mut dec, &[prefix, key]),
            Err(Rav2dError::InvalidData)
        ));
    }
}

// Compare complete output, including implicit displays released at drain.
// Expected visible-plane MD5s are from AVM 1.0.0 avmdec --rawvideo.
fn output_md5(parts: &[&[u8]], strict: bool) -> Result<String, rav2d::Rav2dError> {
    use rav2d::{Data, Decoder, Rav2dError, Settings};

    let mut decoder = Decoder::open(&Settings {
        strict_std_compliance: strict,
        n_threads: 1,
        apply_grain: true,
        ..Settings::default()
    })?;
    decoder.send_data(Some(Data::wrap(parts.concat())))?;
    let mut hash = Md5::new();
    loop {
        match decoder.get_picture() {
            Ok(picture) => {
                for plane in rav2d_picture_planes(&picture).planes {
                    hash.update(&plane);
                }
            }
            Err(Rav2dError::Again) => decoder.send_data(None)?,
            Err(Rav2dError::Eof) => return Ok(hash.finish()),
            Err(error) => return Err(error),
        }
    }
}

#[test]
fn cold_open_discards_leading_units_without_releasing_hidden_pictures() {
    // AVM 1.0.0 --rawvideo started at the second TD. Its output when
    // stopping at the end of the leading run is just the pending picture
    // from the OLK's TU. Both streams also test sequential decoding below.
    for (stream, start, regular) in [
        (&include_bytes!("data/open-tip-sef.obu")[..], 76, 325),
        (&include_bytes!("data/open-bridge.obu")[..], 75, 342),
    ] {
        let open = &stream[start..206];
        let first = output_md5(&[&stream[start..regular]], true).unwrap();
        assert_eq!(first, "dae57959e11bd7ce29c57f23e85d44b5");
        let expected = output_md5(&[open, &stream[regular..]], true).unwrap();
        assert_eq!(expected, "69424af6a1614ef784b3a9a4a7d41b68");
        for strict in [true, false] {
            assert_eq!(output_md5(&[&stream[start..]], strict).unwrap(), expected);
        }
    }
}

#[test]
fn cold_open_discards_a_different_embedded_layer_only_in_the_same_extended_layer() {
    use rav2d::Rav2dError::InvalidData;

    // All leading pictures move to T1/M1. The SH allows both embedded
    // layers and the payload is unchanged. AVM 1.0.0 returns the four
    // ordinary pictures, exactly as for the single-layer stream.
    let clip = include_bytes!("data/open-bridge.obu");
    let td = &clip[75..77];
    let sh = [
        0x17, 4, 0x84, 4, 0x81, 0x32, 0xaf, 0xff, 0x85, 0x99, 0x80, 0, 0, 0x3e, 0xee, 0x69, 9,
        0xab, 0xf3, 0xbb, 0xf8, 0xac, 0xad, 0x20,
    ];
    let decode = |x: u8, next: &[u8]| {
        // The source uses one-byte record lengths and no OBU extensions.
        let mut units = &clip[206..342];
        let mut leading = Vec::new();
        while let [len, rest @ ..] = units {
            let (obu, tail) = rest.split_at(usize::from(*len));
            if obu[0] == td[1] {
                leading.extend_from_slice(td);
            } else {
                leading.extend_from_slice(&[len + 1, obu[0] | 0x81, 0x20 | x]);
                leading.extend_from_slice(&obu[1..]);
            }
            units = tail;
        }
        output_md5(&[td, &sh, &clip[100..206], &leading, next], true)
    };
    assert_eq!(
        decode(0, &clip[342..]).unwrap(),
        "69424af6a1614ef784b3a9a4a7d41b68"
    );
    assert_eq!(decode(1, &clip[342..]), Err(InvalidData));
    // A regular picture in the same TU cannot be discarded as leading.
    assert_eq!(decode(0, &clip[344..]), Err(InvalidData));
}

#[test]
fn cold_open_cannot_import_a_missing_long_term_reference() {
    // Complete AVM 1.0.0 64x64 I420 TU from --enable-fwd-kf=1
    // --sframe-type=1. The OLK requires LT0. Even when the caller
    // drains here, its decoded pixels must not be returned.
    let open = [
        0x01, 0x08, 0x17, 0x04, 0x80, 0x0a, 0x00, 0x15, 0x7f, 0xfc, 0x1e, 0x60, 0x00, 0x00, 0x0e,
        0x6e, 0xe6, 0x83, 0x9a, 0xbf, 0x3b, 0x9f, 0x52, 0x6e, 0x65, 0x69, 0x88, 0x01, 0x14, 0xec,
        0x88, 0x80, 0x13, 0x88, 0xc0, 0x81, 0x04, 0xc6, 0xd4, 0x09, 0x18, 0x00, 0xc6, 0x58, 0xa2,
        0x27, 0x83, 0x69, 0xf3, 0x25, 0xc5, 0x9a, 0x41, 0x25, 0x1e, 0xd1, 0xa7, 0xfe, 0x7e, 0x7a,
        0x5c, 0x67, 0x47, 0x76, 0xbe, 0x77, 0xa8, 0x7d, 0x6e, 0x09, 0xbc, 0x8e, 0xa4, 0xc2, 0xbd,
        0x3e, 0x6d, 0xd3, 0x75, 0xed, 0xb5, 0xd7, 0xa9, 0x77, 0x6c, 0xdf, 0x17, 0x23, 0x6d, 0x10,
        0xd2, 0xd1, 0x98, 0x30, 0x98, 0x37, 0x08, 0x17, 0x5f, 0xa1, 0x20, 0x80, 0x82, 0x3c, 0x9a,
        0xad, 0x6f, 0x64, 0xc5, 0x8f, 0x19, 0x9e, 0x1d, 0xd0, 0xcb, 0x71, 0xae, 0x5d, 0x38, 0x71,
        0x49, 0xab, 0x5b, 0x13, 0x30, 0x40, 0x4c, 0x4b, 0x7a, 0xd9, 0x0d, 0x89, 0x31, 0x72, 0x20,
        0xdb, 0xa7, 0x56, 0xd6, 0xe4, 0xb2, 0xb5, 0x00, 0x73, 0x06, 0x6e, 0xe9, 0x05, 0xd5, 0xe4,
        0xe5, 0x34, 0x04, 0x51, 0xfa, 0x7e, 0x75, 0x53, 0xdc, 0x26, 0x77, 0xb1, 0x62, 0x01,
    ];
    for strict in [true, false] {
        assert_eq!(
            output_md5(&[&open], strict),
            Err(rav2d::Rav2dError::InvalidData)
        );
    }
}

#[test]
fn grain_access_distinguishes_open_leading_and_ras_units() {
    use rav2d::Rav2dError::InvalidData;

    let strict_output = |parts: &[&[u8]]| output_md5(parts, true);
    // Enable grain in both identical SHs and add apply_grain=1, slot=0,
    // seed=0x1234 on the output following the hidden OLK. The other
    // headers have room for apply_grain=0 in their existing alignment.
    let mut open = *include_bytes!("data/open-tip-sef.obu");
    open[24] |= 0x20;
    open[100] |= 0x20;
    let mono = [5, 0x5c, 1, 0x40, 0, 0x20];
    let output = [
        0x0c, 0x1c, 0xf4, 0x20, 0x99, 0x08, 0xa0, 0xc0, 0x22, 4, 0x8d, 0, 0x81,
    ];
    let old = [&open[..25], &mono, &open[25..101]].concat();
    assert_eq!(
        strict_output(&[&old, &open[101..196], &output]),
        Err(InvalidData)
    );
    // Best-effort sequential decoding does not assume a cold start.
    assert_eq!(
        output_md5(&[&old, &open[101..196], &output], false).unwrap(),
        "88dcb64d4550826744c9e02df6faec07"
    );
    // Repeating the very same model before the hidden OLK suffices.
    assert_eq!(
        strict_output(&[&old, &mono, &open[101..196], &output]).unwrap(),
        "88dcb64d4550826744c9e02df6faec07"
    );
    // A sequential leading frame can still reference the pre-OLK model.
    let leading = [
        0x0d, 0x18, 0xf8, 9, 0x91, 8, 0xa0, 0xc0, 0x32, 4, 0x8d, 0, 0x92, 0x59,
    ];
    assert_eq!(
        strict_output(&[&old, &open[101..242], &leading]).unwrap(),
        "8b67544d79132f3d3ce1c83fb7706ae9"
    );

    // A RAS requires a fresh or externally supplied model even when its
    // SH and the reference-layer layout have not changed.
    let mut ras = *include_bytes!("data/ras-restricted.obu");
    ras[25] |= 4;
    ras[775] |= 4;
    let model = [11, 0x5c, 1, 0xcb, 0xa0, 0x14, 0x7f, 0xd0, 1, 2, 1, 0x60];
    let header = [
        0xcb, 3, 0x54, 0xf2, 0x20, 0x88, 0xff, 0xf5, 0x9d, 2, 0x52, 0x81, 0x50, 0x64, 9, 0x1a, 0,
    ];
    let old = [&ras[..26], &model, &ras[26..776]].concat();
    assert_eq!(
        strict_output(&[&old, &header, &ras[790..1234]]),
        Err(InvalidData)
    );
    assert_eq!(
        strict_output(&[&old, &model, &header, &ras[790..1234]]).unwrap(),
        "f7d6880ce90d10b875d8939930bd912f"
    );
}

#[test]
fn tip_as_reference_only_cannot_produce_a_tip_output() {
    use rav2d::Rav2dError::InvalidData;

    let strict_output = |parts: &[&[u8]]| output_md5(parts, true);
    // disable_tip_output=1 removes enable_tip_explicit_qp. All preceding
    // coded frames are still valid, including an implicit output and SEF.
    let mut leading = *include_bytes!("data/open-tip-sef.obu");
    assert_eq!(
        strict_output(&[&leading[..267]]).unwrap(),
        "4d48ba7f4e2d78ecd13c6bc4eaf131d1"
    );
    for at in [18, 94] {
        leading[at..at + 7].copy_from_slice(&[0x6b, 0xfd, 0xdd, 0xfc, 0x56, 0x56, 0x90]);
    }
    assert_eq!(
        strict_output(&[&leading[..258]]).unwrap(),
        "7ea6b489b01e3823079e045ac41b0636"
    );
    assert_eq!(strict_output(&[&leading[..267]]), Err(InvalidData));

    let mut regular = *include_bytes!("data/mt-delayed-tip.obu");
    assert_eq!(
        strict_output(&[&regular[..134]]).unwrap(),
        "a7d6807568d30487d28fb9563cdd6585"
    );
    // TIP is entirely off in this SH. No tile may be carried over.
    let off = include_bytes!("data/grain-crop-422.obu");
    assert_eq!(
        strict_output(&[&off[..285], &regular[120..127]]),
        Err(InvalidData)
    );
    let mut no_motion = regular;
    no_motion[126] &= !0x40; // use_ref_frame_mvs = 0
    assert_eq!(strict_output(&[&no_motion[..127]]), Err(InvalidData));
    regular[34..42].copy_from_slice(&[0xbf, 0xdd, 0xdf, 0xa9, 0x37, 0x32, 0xb4, 0x80]);
    assert_eq!(
        strict_output(&[&regular[..120]]).unwrap(),
        "539989a3e7569423c25c5ac6235850ed"
    );
    assert_eq!(strict_output(&[&regular[..127]]), Err(InvalidData));
}

// AVM 1.0.0 --sb-size=128 --cpu-used=9 --end-usage=q --qp=138
// --lag-in-frames=0 --enable-tip=0, one input frame with --limit=2.
// Plane p = 0, 1, 2 is constant 60 + 44*p, except for split-* where
// it is 24 + 31*p + (x+y)%100 at plane coordinates (x,y). For 10-bit,
// multiply by four and add (x+y+p)%4. Hash packed Y, Cb, Cr from avmdec.
#[test]
fn bit_exact_large_chroma_blocks() {
    for (name, size, md5) in [
        // A 128x128 right edge implies VERT in I420. I422 signals HORZ
        // or SPLIT because a 32x128 chroma residual is unavailable.
        (
            "edge-420.obu",
            (64, 128, 8, 1),
            "d3c4e8a75fd2d1008e8808c9dd7bfae9",
        ),
        (
            "edge-422.obu",
            (64, 128, 8, 2),
            "c23e972d83a86a002b53e9d2436bcace",
        ),
        (
            "edge-422-10bit.obu",
            (64, 128, 10, 2),
            "7d1f0b44589bd7a7f35e6dd6c5fec6d1",
        ),
        (
            "split-422.obu",
            (32, 72, 8, 2),
            "10d5ab3c20cb04a309cedd7f262ddc8d",
        ),
        (
            "split-422-10bit.obu",
            (32, 72, 10, 2),
            "1b12584e790daa9873eaf529bd53b92c",
        ),
        // First TU of AVM 1.0.0 --i422 --bit-depth=10 --qp=112
        // --cpu-used=9 --lag-in-frames=0 --enable-sdp=0 --enable-extended-sdp=0.
        // Plane p: 180 + 600*((x/3+y/3+p)%2) + (x+y)%4, integer division.
        // IntraBC luma at (5,1) shares chroma with (4,1), but their
        // transform types differ (§5.20.7.29).
        (
            "intrabc-shared-422-10bit.obu",
            (34, 38, 10, 2),
            "591b1c2b4c184a8831fefdde63633917",
        ),
        // A wide I422 block uses one 64x64 chroma transform. Larger
        // blocks derive the V skip context from the full chroma size.
        (
            "wide-422.obu",
            (128, 64, 8, 2),
            "c23e972d83a86a002b53e9d2436bcace",
        ),
        (
            "large-422.obu",
            (128, 128, 8, 2),
            "bb1001f30c7098e18fe264c3d0ee705c",
        ),
        (
            "large-444-10bit.obu",
            (72, 72, 10, 3),
            "aab585d97beb0e8c14b07d628b18e49c",
        ),
    ] {
        for threads in [1, 4] {
            let frames = rav2d_decode_threads(&data(name), threads, false);
            assert_eq!(frames.len(), 1, "{name} with {threads} threads");
            let frame = &frames[0];
            assert_eq!((frame.w, frame.h, frame.bpc, frame.layout), size, "{name}");
            let mut output = Md5::new();
            for plane in &frame.planes {
                output.update(plane);
            }
            assert_eq!(output.finish(), md5, "{name} with {threads} threads");
        }
    }
}

// AVM 1.0.0 --sb-size=256 --cpu-used=9 --end-usage=q --qp=138
// --lag-in-frames=0 --enable-tip=0. The key frame uses 128px SBs and
// the inter frame uses 256px SBs. At plane coordinates (x,y) in plane p
// and frame t, encode 24 + ((p+1)*(2*x+y) + 7*t + 53*p) % 198, except
// for Cr in the deblocking and restoration clips where the value is 128.
// For 10-bit multiply by four and add (x+y+p+t)%4. Hash both avmdec frames.
#[test]
fn bit_exact_sb256_inter() {
    for (name, size, md5) in [
        // A reference MV bank unit spans 32 pixels for a 256px SB.
        (
            "sb256-bank-420-10bit.obu",
            (272, 16, 10, 1),
            "66409f61f58b1f1796028b1c7043b6e7",
        ),
        (
            "sb256-bank-422.obu",
            (264, 16, 8, 2),
            "25e3dbccaf7751df82f3673e2ac71809",
        ),
        // At x=64 only eight luma pixels remain to the picture edge.
        (
            "sb256-deblock-420-10bit.obu",
            (72, 136, 10, 1),
            "9b1965d08b4cd564e5a37357ab1ec825",
        ),
        (
            "sb256-deblock-422.obu",
            (72, 272, 8, 2),
            "021a45094f4471e8e109fc09fedde153",
        ),
        // Restoration reads the saved stripe boundary at row 184.
        (
            "sb256-restoration-444-10bit.obu",
            (72, 200, 10, 3),
            "c36849cd55f8a963987b4c3585cc9492",
        ),
    ] {
        for threads in [1, 4] {
            let frames = rav2d_decode_threads(&data(name), threads, false);
            assert_eq!(frames.len(), 2, "{name} with {threads} threads");
            let mut output = Md5::new();
            for frame in &frames {
                assert_eq!((frame.w, frame.h, frame.bpc, frame.layout), size, "{name}");
                for plane in &frame.planes {
                    output.update(plane);
                }
            }
            assert_eq!(output.finish(), md5, "{name} with {threads} threads");
        }
    }
}

// AVM 1.0.0, --threads=1 --rawvideo --skip-film-grain --output-bit-depth=10.
// The 128x128 -> 192x192 I422 stream has one 256x256 prediction clipped
// at both edges. In I420 the middle picture uses a scaled and a native
// reference in both a 128x128 and a 64x128 prediction. At 2/3 scale,
// restarting the sampling grid after 64 samples changes the filter phase.
#[test]
fn bit_exact_split_scaled_prediction() {
    for (name, count, digest) in [
        (
            "scaled-large-422.obu",
            2,
            "327e7b36a4288e2c1200cd77a00606b9",
        ),
        (
            "scaled-large-pair.obu",
            5,
            "70b280fb1fc30e28f12051140591ba6a",
        ),
    ] {
        for threads in [1, 4] {
            let frames = decode_threaded_output(&data(name), threads, false, false);
            assert_eq!(frames.len(), count, "{name}");
            let mut hash = Md5::new();
            for frame in &frames {
                for plane in &frame.planes {
                    hash.update(plane);
                }
            }
            assert_eq!(hash.finish(), digest, "{name} with {threads} threads");
        }
    }
}

// AVM 1.0.0, --lossless=1, eight bits, --rawvideo --skip-film-grain.
// In display order the centre frame uses a difference mask over 128-wide
// leaves. Both adjacent frames predict from it. I420 clips the last
// chroma footprint on both axes and also includes a 64x128 leaf.
#[test]
fn bit_exact_split_lossless_difference_masks() {
    check_square_display(
        "difference-lossless-420.obu",
        191,
        1,
        5,
        "54ad6b84eff8fb8476d51c831e161c29",
    );
    check_square_display(
        "difference-lossless-422.obu",
        128,
        2,
        5,
        "0fe248c9e8e1a903e8fbc4605f1cccb2",
    );
}

// AVM 1.0.0 --rawvideo --skip-film-grain --output-bit-depth=8.
// §§7.13.3.14, 7.13.3.19–21. The last picture uses both GLOBALMV and
// GLOBAL_GLOBALMV with two distinct slots. Its 8x32 and 16x8 luma blocks
// use affine prediction while one chroma dimension forces extended warp.
#[test]
fn bit_exact_global_warp_shear() {
    check_square_display(
        "global-warp.obu",
        144,
        1,
        3,
        "875ec0f358d55988f6846df96b5f9f1d",
    );
    // 128x128 -> 144x144. Even the 16x16 GLOBALMV at (64,16) uses
    // extended warp on all planes because the reference is scaled.
    let scaled = include_bytes!("data/global-warp-scaled.obu");
    assert_eq!(
        output_md5(&[scaled], true).unwrap(),
        "cdf6bbd19ee555d62fad6d47c179bcea"
    );
}

// AVM 1.0.0 --rawvideo --skip-film-grain --output-bit-depth=10.
// §7.12.2.14. At (144,176) the 16x16 NEWMV+NEWMV block combines two
// candidates next to global warps. The subsequent 16x8 NEAR+NEW blocks at
// (160,184) and (176,184) reuse the resulting motion in the same picture.
#[test]
fn bit_exact_global_warp_derived_pair() {
    let stream = include_bytes!("data/global-warp-derived-444.obu");
    assert_eq!(
        output_md5(&[stream], true).unwrap(),
        "0ac7209b58d86690abbbbb06f7bde882"
    );
}

// AVM 1.0.0 --rawvideo --skip-film-grain. Two multi-slot refreshes
// and out-of-order SEFs, short refreshes with sequence ID 15, then a
// Switch that actually predicts from a downscaled bridge.
#[test]
fn bit_exact_bridge_obus_with_layered_refresh_and_redisplay() {
    for (name, sizes, digest) in [
        (
            "mt-bridge-chain.obu",
            &[(64, 64), (32, 35), (57, 55)][..],
            "741a75935023e0db6b89fcfc55b9d67c",
        ),
        (
            "mt-bridge-short.obu",
            &[(64, 64), (64, 64), (55, 46), (33, 35)][..],
            "6004ba4566c8b68173c7e0368269d412",
        ),
        (
            "mt-bridge-switch.obu",
            &[(64, 64), (32, 32), (64, 64)][..],
            "29cdd02c49c9f2d99efd546ff2d24ddf",
        ),
    ] {
        for threads in [1, 4] {
            let frames = decode_threaded_output(&data(name), threads, false, false);
            assert_eq!(frames.len(), sizes.len(), "{name}");
            let mut output = Md5::new();
            for (f, size) in frames.iter().zip(sizes) {
                assert_eq!((f.w, f.h), *size, "{name}");
                for plane in &f.planes {
                    output.update(plane);
                }
            }
            assert_eq!(output.finish(), digest, "{name} with {threads} threads");
        }
    }
}

// AVM 1.0.0 --rawvideo --skip-film-grain. After the open key at
// hint 8 the leading SEFs can still redisplay old slots. Keeping them
// for the first regular picture changes the implicit list and desyncs
// the tile data. The explicit variant includes a 32x32 bridge in slot 7.
#[test]
fn bit_exact_open_key_with_leading_redisplays_and_later_inter() {
    for (name, coded_count, expected) in [
        ("open-tip-sef.obu", 17, "17f736c2993ea150bd44750274d05600"),
        ("open-bridge.obu", 18, "54815d2f29fca4f322763837158c6eb6"),
    ] {
        for threads in [1, 4] {
            let frames = decode_threaded_output(&data(name), threads, false, false);
            assert_eq!(frames.len(), 12, "{name}");
            let mut output = Md5::new();
            for frame in &frames {
                for plane in &frame.planes {
                    output.update(plane);
                }
            }
            assert_eq!(output.finish(), expected, "{name} with {threads} threads");
            // The last three regular frames are also reconstructed when
            // implicit output is disabled. SEF does not refresh the map.
            let coded = decode_threaded_output(&data(name), threads, false, true);
            assert_eq!(coded.len(), coded_count, "{name}");
        }
    }
}

#[test]
fn bit_exact_high_chroma_bridge_planes() {
    use rav2d::{Data, Decoder, Settings};

    // AVM 1.0.0: retain the first TU of each clip, then bridge
    // slot 0 and display it with SEF. Hash the second picture.
    for (name, key_len, (w, h, bpc, layout), md5) in [
        (
            "avmenc/avmenc-i422.obu",
            832,
            (39, 43, 8, 2),
            "721e544576fa838826d5041734349b03",
        ),
        (
            "avmenc/avmenc-i444.obu",
            885,
            (39, 43, 8, 3),
            "63d441d1b0be50c1d7f3ee5871061f22",
        ),
        // A 128x128 inactive I422 block at the right edge stays
        // unsplit. Splitting it would change the scaled filter phases.
        (
            "split-422.obu",
            98,
            (31, 69, 8, 2),
            "661a6ce93419d37cd39375c35aa01694",
        ),
        (
            "split-422-10bit.obu",
            103,
            (31, 69, 10, 2),
            "257ba3a9fc7e8253aab6a6e8a9d10cd1",
        ),
    ] {
        let bytes = std::fs::read(data(name)).unwrap();
        for n_threads in [1, 4] {
            let mut decoder = Decoder::open(&Settings {
                n_threads,
                output_invisible_frames: true,
                ..Settings::default()
            })
            .unwrap();
            decoder
                .send_data(Some(Data::wrap(bytes[..key_len].to_vec())))
                .unwrap();
            let key = decoder.get_picture().unwrap();
            let bridge = decoder
                .reconstruct_bridge(
                    0,
                    key.frame_hdr.as_ref().unwrap(),
                    (w, h),
                    1,
                    (0, 0, 0),
                    false,
                )
                .unwrap();
            let frame = rav2d_picture_planes(&bridge);
            assert_eq!(
                (frame.w, frame.h, frame.bpc, frame.layout),
                (w as i32, h as i32, bpc, layout)
            );
            let mut output = Md5::new();
            for plane in &frame.planes {
                output.update(plane);
            }
            assert_eq!(output.finish(), md5, "{name} with {n_threads} threads");
        }
    }
}

#[test]
fn each_coded_tile_must_end_at_its_own_symbol_marker() {
    use rav2d::{Data, Decoder, Rav2dError, Settings};

    // AVM 1.0.0. The key in bru-groups has no BRU syntax: two groups of
    // two ordinary tiles, the last one in each group implicitly sized.
    // The other keys exercise both high-chroma layouts and sample sizes.
    for (key, ends) in [
        (
            &include_bytes!("data/bru-groups.obu")[..98],
            &[52, 65, 85, 98][..],
        ),
        (&include_bytes!("data/edge-422.obu")[..], &[45][..]),
        (&include_bytes!("data/large-444-10bit.obu")[..], &[55][..]),
    ] {
        for n_threads in [1, 4] {
            let mut d = Decoder::open(&Settings {
                n_threads,
                apply_grain: false,
                ..Default::default()
            })
            .unwrap();
            let mut decode = |bytes: &[u8]| {
                d.send_data(Some(Data::wrap(bytes.to_vec()))).unwrap();
                d.get_picture().map(|pic| rav2d_picture_planes(&pic).planes)
            };
            let expected = decode(key).unwrap();
            for &end in ends {
                let mut bad = key.to_vec();
                bad[end - 1] ^= 1;
                assert!(matches!(decode(&bad), Err(Rav2dError::InvalidData)));
                assert_eq!(decode(key).unwrap(), expected);
            }
        }
    }
}

#[test]
fn bru_continuations_keep_the_first_header_and_all_activation_bits() {
    use rav2d::{Data, Decoder, Rav2dError, Settings};
    let bytes = std::fs::read(data("bru-groups.obu")).unwrap();
    // First group at 164, second at 181. Replace the two-byte prefix in
    // the latter with 01, the first group's 59 header bits and 1101101
    // (range 2..=3 and activity 01), followed by alignment.
    let mut copy = vec![
        0x25, 0x1c, 0x7c, 0x0c, 0x9c, 0x9b, 0xc5, 0x00, 0x02, 0x46, 0xd0,
    ];
    copy.extend_from_slice(&bytes[185..212]);
    let start = || {
        let mut d = Decoder::open(&Settings {
            n_threads: 1,
            run_decode: true,
            apply_grain: false,
            ..Default::default()
        })
        .unwrap();
        d.send_data(Some(Data::wrap(bytes[..181].to_vec())))
            .unwrap();
        for _ in 0..3 {
            d.get_picture().unwrap();
        }
        assert!(matches!(d.get_picture(), Err(Rav2dError::Again)));
        d
    };
    let mut dec = start();
    dec.send_data(Some(Data::wrap(copy.clone()))).unwrap();
    let pic = dec.get_picture().unwrap();
    let hdr = pic.frame_hdr.as_ref().unwrap();
    assert_eq!(hdr.frame_offset, 3);
    assert_eq!(
        hdr.bru.as_ref().unwrap().tile_active,
        [false, false, false, true]
    );
    let expected = rav2d_picture_planes(&pic);
    for (index, mask) in [(1, 1), (3, 4), (10, 1)] {
        // Wrong temporal layer, mismatched header, non-zero alignment.
        let mut bad = copy.clone();
        bad[index] ^= mask;
        let mut d = start();
        d.send_data(Some(Data::wrap(bad))).unwrap();
        assert!(matches!(d.get_picture(), Err(Rav2dError::InvalidData)));
        // Nothing from the abandoned frame is pending or in the DPB.
        d.send_data(Some(Data::wrap(bytes[164..212].to_vec())))
            .unwrap();
        let retry = d.get_picture().unwrap();
        assert_eq!(rav2d_picture_planes(&retry).planes, expected.planes);
    }
    let mut d = start();
    d.send_data(None).unwrap();
    assert!(matches!(d.get_picture(), Err(Rav2dError::InvalidData)));
    d.send_data(Some(Data::wrap(bytes[181..212].to_vec())))
        .unwrap();
    assert!(matches!(d.get_picture(), Err(Rav2dError::InvalidData)));
}

// AVM v1.0.0, I420 128x96, unfiltered constant input 50/78/106, same
// encoding options as bru-inactive above. Keep the first coded tile and
// signal six whole-frame updates of slot 0 with an explicit one-slot list.
// Other aliases of the key remain in the DPB. The oracle is avmdec
// --rawvideo --threads=1 --output-bit-depth=8 --skip-film-grain.
#[test]
fn bru_order_wraps_with_stale_slots_and_restarts_at_a_new_key() {
    use rav2d::{Data, Decoder, Rav2dError, Settings};
    let narrow = std::fs::read(data("bru-order.obu")).unwrap();
    let wide = std::fs::read(data("bru-order-16.obu")).unwrap();
    let mut dec = Decoder::open(&Settings {
        n_threads: 1,
        run_decode: true,
        apply_grain: false,
        ..Default::default()
    })
    .unwrap();
    dec.send_data(Some(Data::wrap(narrow[..63].to_vec())))
        .unwrap();
    for _ in 0..3 {
        dec.get_picture().unwrap();
    }
    // Hint 119 follows 120. The update must fail without replacing the DPB.
    for _ in 0..2 {
        dec.send_data(Some(Data::wrap(vec![
            1, 8, 5, 0x1c, 0xfb, 0xb9, 0x12, 0x38,
        ])))
        .unwrap();
        assert!(matches!(dec.get_picture(), Err(Rav2dError::InvalidData)));
    }
    dec.send_data(Some(Data::wrap(narrow[63..71].to_vec())))
        .unwrap();
    assert_eq!(
        dec.get_picture()
            .unwrap()
            .frame_hdr
            .as_ref()
            .unwrap()
            .frame_offset,
        2
    );
    dec.flush();
    for (bytes, bits, orders) in [
        (&narrow, 7, [0, 60, 120, 130, 190, 250, 260]),
        (&wide, 16, [65436, 65524, 65612, 65700, 65788, 65876, 65964]),
        (&narrow, 7, [0, 60, 120, 130, 190, 250, 260]),
    ] {
        dec.send_data(Some(Data::wrap(bytes.clone()))).unwrap();
        let mut output = Md5::new();
        for (i, order) in orders.into_iter().enumerate() {
            let pic = dec.get_picture().unwrap();
            let hdr = pic.frame_hdr.as_ref().unwrap();
            assert_eq!(pic.seq_hdr.as_ref().unwrap().order_hint_n_bits, bits);
            assert_eq!(hdr.frame_offset, (order & ((1 << bits) - 1)) as u16);
            assert_eq!(hdr.display_order_hint, order);
            assert_eq!(hdr.bru.is_some(), i != 0);
            let frame = rav2d_picture_planes(&pic);
            assert_eq!((frame.w, frame.h, frame.bpc, frame.layout), (128, 96, 8, 1));
            for plane in &frame.planes {
                output.update(plane);
            }
        }
        assert!(matches!(dec.get_picture(), Err(Rav2dError::Again)));
        assert_eq!(output.finish(), "56631d751156e69e30ef4cbd334235ad");
    }
}
