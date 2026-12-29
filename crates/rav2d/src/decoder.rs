use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once};

#[cfg(feature = "block-map")]
use crate::block_map::{BlockMap, BlockMapError, Request};
use crate::cpu;
use crate::data::Data;
use crate::dsp::{DSPContext, PalDSPContext, RefmvsDSPContext};
use crate::error::Rav2dError;
use crate::internal::DecoderContext;
use crate::log::Logger;
use crate::mem::MemPool;
use crate::obu;
use crate::picture::{DefaultPicAllocator, PicAllocator, Picture};

pub const MAX_THREADS: u32 = 256;
pub const MAX_FRAME_DELAY: u32 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
/// Which in-loop filters to apply during decoding.
#[non_exhaustive]
#[derive(Default)]
pub enum InloopFilterType {
    None = 0,
    Deblock = 1,
    Cdef = 2,
    Restoration = 4,
    Wiener = 8,
    Gdf = 16,
    #[default]
    All = 31,
}

impl InloopFilterType {
    /// Raw in-loop-filter bit word matching dav2d.h's DAV2D_INLOOPFILTER_*
    /// (DEBLOCK=1<<0, CDEF=1<<1, CCSO=1<<2, WIENER=1<<3, GDF=1<<4). The enum's
    /// numeric repr already matches these C bits; bit 2 is published as
    /// `Restoration` but semantically means CCSO per dav2d.h.
    pub(crate) fn to_flags(self) -> u32 {
        self as u8 as u32
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
/// Which frame types to decode.
#[non_exhaustive]
#[derive(Default)]
pub enum DecodeFrameType {
    #[default]
    All = 0,
    Reference = 1,
    Intra = 2,
    Key = 3,
}

/// Decoder configuration. Use `Settings::default()` for sensible defaults.
#[derive(Debug, Clone)]
pub struct Settings {
    /// Number of worker threads. 0 = auto-detect from CPU count.
    pub n_threads: u32,
    /// Maximum frame delay for pipelining. 0 = auto based on thread count.
    pub max_frame_delay: u32,
    /// Apply film grain synthesis to decoded output.
    pub apply_grain: bool,
    /// Scalability operating point index (0–31).
    pub operating_point: u32,
    /// Output all temporal/spatial layers.
    pub all_layers: bool,
    /// Maximum frame size in pixels (width × height). 0 = unlimited.
    pub frame_size_limit: u32,
    /// Abort on spec-violating bitstreams instead of best-effort.
    pub strict_std_compliance: bool,
    /// Return all reconstructions in coding order, including hidden pictures.
    /// Explicit redisplays still return a picture. Implicit displays do not
    /// repeat reconstructions on a later frame or on end-of-stream drain.
    pub output_invisible_frames: bool,
    /// Which in-loop filters to apply.
    pub inloop_filters: InloopFilterType,
    /// Which frame types to decode.
    pub decode_frame_type: DecodeFrameType,
    /// Run reconstruction and emit pictures (the normal decoding mode, on by
    /// default). Turning this off parses headers only and emits no pictures —
    /// useful for stream inspection.
    pub run_decode: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            n_threads: 0,
            max_frame_delay: 0,
            apply_grain: true,
            operating_point: 0,
            all_layers: true,
            frame_size_limit: 0,
            strict_std_compliance: false,
            output_invisible_frames: false,
            inloop_filters: InloopFilterType::All,
            decode_frame_type: DecodeFrameType::All,
            run_decode: true,
        }
    }
}

fn get_num_threads(s: &Settings) -> (u32, u32) {
    #[rustfmt::skip]
    const FC_LUT: [u8; 49] = [
        1,
        2, 2, 2,
        3, 3, 3, 3, 3,
        4, 4, 4, 4, 4, 4, 4,
        5, 5, 5, 5, 5, 5, 5, 5, 5,
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    ];

    let n_tc = if s.n_threads > 0 {
        s.n_threads.clamp(1, MAX_THREADS)
    } else {
        (cpu::num_logical_processors() as u32).clamp(1, MAX_THREADS)
    };

    let n_fc = if s.max_frame_delay > 0 {
        s.max_frame_delay.min(n_tc)
    } else if n_tc < 50 {
        FC_LUT[(n_tc - 1) as usize] as u32
    } else {
        8
    };

    (n_tc, n_fc)
}

pub fn get_frame_delay(s: &Settings) -> Result<u32, Rav2dError> {
    if s.n_threads > MAX_THREADS || s.max_frame_delay > MAX_FRAME_DELAY {
        return Err(Rav2dError::InvalidParam);
    }
    let (_, n_fc) = get_num_threads(s);
    Ok(n_fc)
}

static INIT_ONCE: Once = Once::new();

fn init_internal() {
    INIT_ONCE.call_once(|| {
        cpu::init_cpu();
    });
}

/// AV2 bitstream decoder.
///
/// Feed compressed OBU data with [`send_data`](Self::send_data), then
/// pull decoded frames with [`get_picture`](Self::get_picture). A decoder
/// opened or flushed at an open-loop key skips the following leading
/// temporal units (§7.4.4). Feed complete OBUs. Delimiters, high-level
/// syntax and coded frames may arrive in separate packets.
pub struct Decoder {
    logger: Logger,
    allocator: Arc<dyn PicAllocator>,
    inloop_filters: InloopFilterType,
    decode_frame_type: DecodeFrameType,

    n_tc: u32,
    n_fc: u32,

    ctx: DecoderContext,

    input: Data,
    drain: bool,
    flush: AtomicBool,

    seq_hdr_pool: Arc<MemPool>,
    frame_hdr_pool: Arc<MemPool>,
    segmap_pool: Arc<MemPool>,
    segmap_uv_pool: Arc<MemPool>,
    refmvs_pool: Arc<MemPool>,
    ccsomap_pool: Arc<MemPool>,
    pic_ctx_pool: Arc<MemPool>,
    cdf_pool: Arc<MemPool>,
    fgm_pool: Arc<MemPool>,
    ci_pool: Arc<MemPool>,
    picture_pool: Arc<MemPool>,

    task_thread: Option<TaskThread>,
}

struct TaskThread {
    lock: Mutex<()>,
    cond: Condvar,
    cur: u32,
    n_passes: u32,
}

impl Decoder {
    /// Create a new decoder with the given settings.
    pub fn open(s: &Settings) -> Result<Self, Rav2dError> {
        init_internal();

        if s.n_threads > MAX_THREADS || s.max_frame_delay > MAX_FRAME_DELAY {
            return Err(Rav2dError::InvalidParam);
        }
        if s.operating_point > 31 {
            return Err(Rav2dError::InvalidParam);
        }

        let (n_tc, n_fc) = get_num_threads(s);

        let allocator: Arc<dyn PicAllocator> = Arc::new(DefaultPicAllocator::new());
        let logger = Logger::with_default();

        let task_thread = if n_tc > 1 {
            Some(TaskThread {
                lock: Mutex::new(()),
                cond: Condvar::new(),
                cur: n_fc,
                n_passes: 1 + (n_tc > 1) as u32 + (n_fc > 1) as u32,
            })
        } else {
            None
        };

        let ctx = DecoderContext {
            allocator: allocator.clone(),
            hls: Default::default(),
            entry: Default::default(),
            frame_hdr: None,
            tile: Vec::new(),
            n_tile_data: 0,
            n_tiles: 0,
            tile_header: None,
            refs: Default::default(),
            cdf: Vec::new(),
            dsp: Arc::new(std::array::from_fn(|_| DSPContext::default())),
            pal_dsp: PalDSPContext::default(),
            refmvs_dsp: RefmvsDSPContext::default(),
            apply_grain: s.apply_grain,
            operating_point: s.operating_point as i32,
            operating_point_idc: 0,
            all_layers: s.all_layers,
            max_spatial_id: 0,
            frame_size_limit: s.frame_size_limit,
            strict_std_compliance: s.strict_std_compliance,
            output_invisible_frames: s.output_invisible_frames,
            n_passes: 1,
            inloop_filters: s.inloop_filters.to_flags(),
            run_decode: s.run_decode,
            frame_out: Default::default(),
            #[cfg(feature = "block-map")]
            block_request: None,
            first_in_tu: true,
            open_key: None,
            order_context: None,
            n_tc,
        };

        Ok(Self {
            logger,
            allocator,
            inloop_filters: s.inloop_filters,
            decode_frame_type: s.decode_frame_type,
            n_tc,
            n_fc,
            ctx,
            input: Data::new(),
            drain: false,
            flush: AtomicBool::new(false),
            seq_hdr_pool: Arc::new(MemPool::new()),
            frame_hdr_pool: Arc::new(MemPool::new()),
            segmap_pool: Arc::new(MemPool::new()),
            segmap_uv_pool: Arc::new(MemPool::new()),
            refmvs_pool: Arc::new(MemPool::new()),
            ccsomap_pool: Arc::new(MemPool::new()),
            pic_ctx_pool: Arc::new(MemPool::new()),
            cdf_pool: Arc::new(MemPool::new()),
            fgm_pool: Arc::new(MemPool::new()),
            ci_pool: Arc::new(MemPool::new()),
            picture_pool: Arc::new(MemPool::new()),
            task_thread,
        })
    }

    /// Install a custom picture allocator for reconstructed/output frames
    /// (dav2d's `Dav2dPicAllocator`). Call before decoding; the default
    /// built-in allocator is used otherwise. Useful for zero-copy output into a
    /// caller-owned buffer or a pooled allocator.
    pub fn set_picture_allocator(&mut self, allocator: Arc<dyn PicAllocator>) {
        self.allocator = allocator.clone();
        self.ctx.allocator = allocator;
    }

    /// Reconstruct an already parsed AV2 bridge (§§5.18.4.2, 7.23).
    /// The target size is the resolved coded size, before cropping.
    /// Supply the original producer's header to guard against stale slots.
    /// `layers` gives the current (temporal, embedded, extended) IDs.
    /// The caller selects the decoder by logical stream (§7.4.6), validates
    /// dependencies (§6.17.2) and signals the first frame of that stream's
    /// temporal unit. A new MSDO can reassign the producer's extended ID.
    /// As with a coded update, refreshing a slot may release pending output.
    pub fn reconstruct_bridge(
        &mut self,
        source: u8,
        producer: &Arc<crate::FrameHeader>,
        size: (u32, u32),
        refresh: u16,
        layers: (u8, u8, u8),
        first_in_tu: bool,
    ) -> Result<Arc<Picture>, Rav2dError> {
        if self.drain
            || self.input.has_data()
            || self.ctx.frame_hdr.is_some()
            || !self.ctx.frame_out.is_empty()
            || !self.ctx.tile.is_empty()
            || !self.ctx.run_decode
        {
            return Err(Rav2dError::InvalidParam);
        }
        if !first_in_tu && matches!(self.ctx.entry, crate::internal::Entry::Leading(_)) {
            return Err(Rav2dError::InvalidData);
        }
        self.ctx.accept_prefix()?;
        let result = crate::decode::bridge::reconstruct(
            &mut self.ctx,
            source,
            producer,
            size,
            refresh,
            layers,
            first_in_tu,
        );
        if result.is_err() {
            self.ctx.hls.coded_layers.discard_prefix();
            self.ctx.hls.fgm.discard_prefix();
        }
        result
    }

    /// Submit one frame whose source layer maps, valid reference slots or
    /// switch header were projected into a different coded representation.
    /// The view only applies to the next frame header in this packet.
    pub fn send_projected_frame(
        &mut self,
        data: Data,
        context: crate::OrderHintContext,
    ) -> Result<(), Rav2dError> {
        if self.ctx.frame_hdr.is_some() {
            return Err(Rav2dError::InvalidParam);
        }
        self.send_data(Some(data))?;
        self.ctx.order_context = Some(context);
        Ok(())
    }

    /// Feed one or more complete OBUs. Pass `None` to signal end-of-stream.
    /// Returns `Err(Again)` if earlier input still needs to be consumed.
    /// Call [`Self::get_picture`] before sending more.
    pub fn send_data(&mut self, data: Option<Data>) -> Result<(), Rav2dError> {
        match data {
            None => {
                self.drain = true;
                Ok(())
            }
            Some(d) => {
                if self.drain {
                    return Err(Rav2dError::Eof);
                }
                if d.is_empty() || d.len() > usize::MAX / 2 {
                    return Err(Rav2dError::InvalidParam);
                }
                if self.input.has_data() {
                    return Err(Rav2dError::Again);
                }
                self.ctx.order_context = None;
                self.input = d;
                Ok(())
            }
        }
    }

    /// Retrieve a decoded picture from the output queue.
    ///
    /// Returns `Err(Again)` when no picture is available yet (send more data).
    /// Returns `Err(Eof)` when the stream has been fully drained.
    pub fn get_picture(&mut self) -> Result<Picture, Rav2dError> {
        self.gen_picture()?;

        if self.drain && self.input.is_empty() && self.ctx.frame_out.is_empty() {
            crate::decode::output::flush(&mut self.ctx);
        }

        self.output_image()
    }

    /// Like [`Self::get_picture`], observing at most one newly decoded picture.
    ///
    /// Call after [`Self::send_data`]. The inner result describes only block
    /// capture. Its budget covers [`crate::block_map::BlockMap::retained_bytes`].
    /// Previously queued, redisplayed or synthesized pictures may have no map.
    /// To inspect each coded producer, set [`Settings::output_invisible_frames`].
    /// No map is retained in a reference slot or across calls, including errors.
    #[cfg(feature = "block-map")]
    pub fn get_picture_with_blocks(
        &mut self,
        max_bytes: usize,
    ) -> Result<(Picture, Result<BlockMap, BlockMapError>), Rav2dError> {
        self.ctx.block_request = Some(Request::Pending(max_bytes));
        let picture = self.get_picture();
        let request = self.ctx.block_request.take();
        let picture = picture?;
        // The display queue may return a different picture first. Hints
        // can repeat, whereas an output copy shares its producer's header.
        let map = match (request, picture.frame_hdr.as_ref()) {
            (Some(Request::Ready(origin, map)), Some(h)) if Arc::ptr_eq(h, &origin) => map,
            _ => Err(BlockMapError::Unsupported),
        };
        Ok((picture, map))
    }

    fn gen_picture(&mut self) -> Result<(), Rav2dError> {
        if !self.ctx.frame_out.is_empty() {
            return Ok(());
        }

        while !self.input.is_empty() {
            let data = match self.input.data() {
                Some(d) => d,
                None => break,
            };
            match obu::parse_obus(&mut self.ctx, data, self.input.user_qm.as_ref()) {
                Ok(consumed) => {
                    assert!(consumed <= self.input.len());
                    self.input.consume(consumed);
                    if self.input.is_empty() {
                        // Even a header-only packet must not leak a source
                        // view into the next packet on a successful parse.
                        self.ctx.order_context = None;
                        self.input.unref();
                    }
                }
                Err(_e) => {
                    let _ = self.ctx.entry.take_prefix();
                    self.ctx.discard_tile_groups();
                    self.ctx.hls.coded_layers.discard_prefix();
                    self.ctx.hls.fgm.discard_prefix();
                    self.input.unref();
                    return Err(Rav2dError::InvalidData);
                }
            }

            if !self.ctx.frame_out.is_empty() {
                break;
            }
        }

        Ok(())
    }

    fn output_image(&mut self) -> Result<Picture, Rav2dError> {
        let Some(mut pic) = self.ctx.frame_out.pop_front() else {
            if !self.drain {
                return Err(Rav2dError::Again);
            }
            self.drain = false;
            self.ctx.hls.fgm.discard_prefix();
            // A malformed prefix can only be ignored if a leading
            // frame has actually identified a unit to discard.
            self.ctx.entry.take_prefix()?;
            self.ctx.entry.check_unit_end()?;
            if self.ctx.n_tiles != 0 {
                self.ctx.discard_tile_groups();
                return Err(Rav2dError::InvalidData);
            }
            return Err(Rav2dError::Eof);
        };

        // Film grain is display-only: it must not feed inter prediction, so it is
        // applied to a fresh output copy here (the DPB/reference copy stays
        // ungrained). Mirrors dav2d's `dav2d_apply_grain` in `output_image`.
        // The grain synthesis + base copy are parallelised across `n_tc` threads
        // (`n_tc == 1` keeps the byte-identical sequential path).
        if self.ctx.apply_grain && crate::decode::picture_has_grain(&pic) {
            let grained =
                crate::decode::apply_grain_to_picture_mt(&pic, self.n_tc, self.allocator.clone())?;
            pic.unref();
            return Ok(grained);
        }

        Ok(pic)
    }

    /// Reset the decoder state, discarding all buffered data and references.
    pub fn flush(&mut self) {
        self.input.unref();

        self.drain = false;

        // Release the picture and CDF with the rest of the slot. A bridge
        // can be the last owner of a large allocation in multiple slots.
        self.ctx.refs = Default::default();
        self.ctx.frame_out.clear();
        self.ctx.first_in_tu = true;
        self.ctx.hls = Default::default();
        self.ctx.entry = Default::default();
        self.ctx.open_key = None;

        self.ctx.discard_tile_groups();

        self.flush.store(false, Ordering::Release);
    }

    pub fn n_threads(&self) -> u32 {
        self.n_tc
    }

    pub fn n_frame_contexts(&self) -> u32 {
        self.n_fc
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        self.flush();

        self.seq_hdr_pool.end();
        self.frame_hdr_pool.end();
        self.segmap_pool.end();
        self.segmap_uv_pool.end();
        self.refmvs_pool.end();
        self.ccsomap_pool.end();
        self.pic_ctx_pool.end();
        self.cdf_pool.end();
        self.fgm_pool.end();
        self.ci_pool.end();
        self.picture_pool.end();
    }
}

pub fn version() -> &'static str {
    "0.1.0"
}

pub fn version_api() -> u32 {
    1 << 8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_settings() {
        let s = Settings::default();
        assert_eq!(s.n_threads, 0);
        assert_eq!(s.max_frame_delay, 0);
        assert!(s.apply_grain);
        assert_eq!(s.operating_point, 0);
        assert!(s.all_layers);
    }

    #[test]
    fn test_get_num_threads() {
        let mut s = Settings::default();
        s.n_threads = 4;
        let (n_tc, n_fc) = get_num_threads(&s);
        assert_eq!(n_tc, 4);
        assert_eq!(n_fc, 2);
    }

    #[test]
    fn test_get_num_threads_single() {
        let mut s = Settings::default();
        s.n_threads = 1;
        let (n_tc, n_fc) = get_num_threads(&s);
        assert_eq!(n_tc, 1);
        assert_eq!(n_fc, 1);
    }

    #[test]
    fn test_get_num_threads_many() {
        let mut s = Settings::default();
        s.n_threads = 49;
        let (n_tc, n_fc) = get_num_threads(&s);
        assert_eq!(n_tc, 49);
        assert_eq!(n_fc, 7);
    }

    #[test]
    fn test_get_num_threads_over_50() {
        let mut s = Settings::default();
        s.n_threads = 100;
        let (n_tc, n_fc) = get_num_threads(&s);
        assert_eq!(n_tc, 100);
        assert_eq!(n_fc, 8);
    }

    #[test]
    fn test_get_frame_delay() {
        let mut s = Settings::default();
        s.n_threads = 8;
        assert_eq!(get_frame_delay(&s).unwrap(), 3);
    }

    #[test]
    fn test_get_frame_delay_invalid() {
        let mut s = Settings::default();
        s.n_threads = MAX_THREADS + 1;
        assert_eq!(get_frame_delay(&s), Err(Rav2dError::InvalidParam));
    }

    #[test]
    fn test_decoder_open() {
        let s = Settings::default();
        let decoder = Decoder::open(&s);
        assert!(decoder.is_ok());
        let d = decoder.unwrap();
        assert!(d.n_threads() >= 1);
    }

    #[test]
    fn test_decoder_open_single_thread() {
        let mut s = Settings::default();
        s.n_threads = 1;
        let d = Decoder::open(&s).unwrap();
        assert_eq!(d.n_threads(), 1);
        assert_eq!(d.n_frame_contexts(), 1);
    }

    #[test]
    fn test_decoder_open_invalid() {
        let mut s = Settings::default();
        s.operating_point = 32;
        assert!(Decoder::open(&s).is_err());
    }

    #[test]
    fn test_send_data_drain() {
        let s = Settings::default();
        let mut d = Decoder::open(&s).unwrap();
        assert!(d.send_data(None).is_ok());
        assert!(d.drain);
    }

    #[test]
    fn test_send_data_after_drain() {
        let s = Settings::default();
        let mut d = Decoder::open(&s).unwrap();
        d.send_data(None).unwrap();
        let data = Data::wrap(vec![1, 2, 3]);
        assert_eq!(d.send_data(Some(data)), Err(Rav2dError::Eof));
    }

    #[test]
    fn test_send_data_empty() {
        let s = Settings::default();
        let mut d = Decoder::open(&s).unwrap();
        let data = Data::new();
        assert_eq!(d.send_data(Some(data)), Err(Rav2dError::InvalidParam));
    }

    #[test]
    fn test_send_data_double() {
        let s = Settings::default();
        let mut d = Decoder::open(&s).unwrap();
        d.send_data(Some(Data::wrap(vec![1, 2, 3]))).unwrap();
        assert_eq!(
            d.send_data(Some(Data::wrap(vec![4, 5, 6]))),
            Err(Rav2dError::Again)
        );
    }

    #[test]
    fn projected_order_state_follows_the_accepted_packet() {
        let mut d = Decoder::open(&Settings::default()).unwrap();
        let view = crate::OrderHintContext {
            valid_slots: 0b101,
            temporal_layers: 1,
            embedded_layers: 1,
            restricted_references: 1,
        };
        let delimiter = || Data::wrap(vec![1, 0x08]);
        d.send_projected_frame(delimiter(), view).unwrap();
        assert_eq!(
            d.send_projected_frame(
                delimiter(),
                crate::OrderHintContext {
                    valid_slots: 1,
                    ..view
                }
            ),
            Err(Rav2dError::Again)
        );
        assert_eq!(d.ctx.order_context.unwrap().valid_slots, 0b101);
        assert_eq!(d.get_picture().err(), Some(Rav2dError::Again));
        assert!(d.ctx.order_context.is_none());
        d.send_projected_frame(Data::wrap(vec![0x7f]), view)
            .unwrap();
        assert_eq!(d.get_picture().err(), Some(Rav2dError::InvalidData));
        assert!(d.ctx.order_context.is_none());
        d.send_projected_frame(delimiter(), view).unwrap();
        d.flush();
        assert!(d.ctx.order_context.is_none());
        d.send_data(Some(delimiter())).unwrap();
        assert_eq!(d.get_picture().err(), Some(Rav2dError::Again));
    }

    #[test]
    fn test_get_picture_no_data() {
        let s = Settings::default();
        let mut d = Decoder::open(&s).unwrap();
        assert_eq!(d.get_picture().err(), Some(Rav2dError::Again));
    }

    #[test]
    fn test_flush() {
        let s = Settings::default();
        let mut d = Decoder::open(&s).unwrap();
        d.send_data(Some(Data::wrap(vec![1, 2, 3]))).unwrap();
        d.flush();
        assert!(d.input.is_empty());
        assert!(!d.drain);
    }

    #[test]
    fn cold_open_classifies_prefixes_across_packets_and_resets_on_flush() {
        use crate::headers::ObuType;
        let stream = include_bytes!("../tests/data/open-tip-sef.obu");
        let mut d = Decoder::open(&Settings {
            n_threads: 1,
            output_invisible_frames: true,
            strict_std_compliance: true,
            ..Default::default()
        })
        .unwrap();
        let send = |d: &mut Decoder, bytes: &[u8]| {
            d.send_data(Some(Data::wrap(bytes.to_vec()))).unwrap();
        };
        let next = |d: &mut Decoder| {
            #[cfg(feature = "block-map")]
            {
                d.get_picture_with_blocks(1 << 20).map(|(pic, map)| {
                    map.unwrap();
                    pic
                })
            }
            #[cfg(not(feature = "block-map"))]
            d.get_picture()
        };
        let no_picture = |d: &mut Decoder, bytes: &[u8]| {
            send(d, bytes);
            assert!(matches!(next(d), Err(Rav2dError::Again)));
        };
        let producer = |d: &mut Decoder, bytes: &[u8], kind| {
            send(d, bytes);
            let pic = next(d).unwrap();
            assert_eq!(pic.frame_hdr.as_ref().unwrap().obu_type, Some(kind));
            assert!(matches!(d.get_picture(), Err(Rav2dError::Again)));
        };
        let td = &stream[76..78];
        let open = |d: &mut Decoder| {
            no_picture(d, td);
            no_picture(d, &stream[78..101]);
            producer(d, &stream[101..196], ObuType::OpenLoopKf);
            producer(d, &stream[196..206], ObuType::TileGrp);
        };

        open(&mut d);
        let mfh = [2, 0x0c, 0xc0]; // MFH 1 refers to sequence header 0.
        no_picture(&mut d, td);
        no_picture(&mut d, &mfh);
        no_picture(&mut d, &stream[208..225]);
        no_picture(&mut d, &stream[225..253]);
        assert_eq!(d.ctx.hls.multi_frame_hdr_seq_ids[1], None);
        // Even a preceding HLS error cannot affect a discarded unit.
        let invalid = [1, 0x5c]; // FGM header only
        no_picture(&mut d, td);
        no_picture(&mut d, &invalid);
        no_picture(&mut d, &stream[255..325]);
        no_picture(&mut d, td);
        no_picture(&mut d, &mfh);
        assert_eq!(d.ctx.hls.multi_frame_hdr_seq_ids[1], None);
        producer(&mut d, &stream[327..348], ObuType::TileGrp);
        assert_eq!(d.ctx.hls.multi_frame_hdr_seq_ids[1], Some(0));

        d.flush();
        open(&mut d);
        no_picture(&mut d, td);
        no_picture(&mut d, &invalid);
        send(&mut d, &stream[327..348]);
        assert!(matches!(d.get_picture(), Err(Rav2dError::InvalidData)));
        // A failed first regular frame must not end the entry window.
        no_picture(&mut d, &stream[206..325]);
        producer(&mut d, &stream[325..348], ObuType::TileGrp);

        d.flush();
        open(&mut d);
        no_picture(&mut d, td);
        no_picture(&mut d, &invalid);
        d.send_data(None).unwrap();
        assert!(matches!(d.get_picture(), Err(Rav2dError::InvalidData)));

        d.flush();
        open(&mut d);
        no_picture(&mut d, td);
        no_picture(&mut d, &invalid);
        d.flush();
        send(&mut d, stream);
        for _ in 0..4 {
            d.get_picture().unwrap();
        }
        let first_leading = d.get_picture().unwrap();
        assert_eq!(
            first_leading.frame_hdr.as_ref().unwrap().obu_type,
            Some(ObuType::LeadingTileGrp)
        );
    }

    #[test]
    fn test_version() {
        assert!(!version().is_empty());
    }

    #[test]
    fn test_version_api() {
        assert!(version_api() > 0);
    }

    #[test]
    fn test_decoder_drop() {
        let s = Settings::default();
        let d = Decoder::open(&s).unwrap();
        drop(d);
    }

    #[test]
    fn bridge_between_updates_preserves_expanded_display_order() {
        let data = include_bytes!("../tests/data/bru-order-16.obu");
        // The key and two updates reach 65,612, past the 16-bit wrap.
        // The final AVM-verified update explicitly reads and refreshes
        // slot 1. Only a bridge from slot 0 makes that slot valid.
        for target in [None, Some(0), Some(1)] {
            let mut decoder = Decoder::open(&Settings {
                n_threads: 1,
                output_invisible_frames: true,
                ..Default::default()
            })
            .unwrap();
            decoder
                .send_data(Some(Data::wrap(data[..66].to_vec())))
                .unwrap();
            decoder.get_picture().unwrap();
            decoder.get_picture().unwrap();
            let producer = decoder.get_picture().unwrap();
            assert!(matches!(decoder.get_picture(), Err(Rav2dError::Again)));
            assert_eq!(
                decoder.ctx.refs[0]
                    .p
                    .frame_hdr
                    .as_ref()
                    .unwrap()
                    .display_order_hint,
                65_612
            );
            let header = producer.frame_hdr.as_ref().unwrap();
            if let Some(target) = target {
                let bridge = decoder
                    .reconstruct_bridge(0, header, (128, 96), 1 << target, (0, 0, 0), false)
                    .unwrap();
                assert_eq!(
                    decoder.ctx.refs[target]
                        .p
                        .frame_hdr
                        .as_ref()
                        .unwrap()
                        .display_order_hint,
                    65_612
                );
                assert_eq!(
                    bridge.frame_hdr.as_ref().unwrap().frame_offset,
                    header.frame_offset
                );
            }
            let mut next = data[66..75].to_vec();
            if target != Some(0) {
                next[7..].copy_from_slice(&[0x99, 0x3c]);
            }
            decoder.send_data(Some(Data::wrap(next))).unwrap();
            if target != Some(1) {
                // Overwriting slot 0 removes the sole showable wrap
                // anchor. The unexpanded update now precedes the bridge.
                assert!(matches!(
                    decoder.get_picture(),
                    Err(Rav2dError::InvalidData)
                ));
                assert_eq!(
                    decoder.ctx.refs[0]
                        .p
                        .frame_hdr
                        .as_ref()
                        .unwrap()
                        .display_order_hint,
                    65_612
                );
                continue;
            }
            let next = decoder.get_picture().unwrap();
            assert_eq!(
                decoder.ctx.refs[1]
                    .p
                    .frame_hdr
                    .as_ref()
                    .unwrap()
                    .display_order_hint,
                65_700
            );
            for plane in 0..3 {
                assert!(
                    next.plane_rows_bytes(plane)
                        .eq(producer.plane_rows_bytes(plane))
                );
            }
        }
    }

    // Repack the AVM open-key vector's first CLK with short refresh
    // index 0 on M1. With SeqMaxMlayerCnt=1 there is no room for the
    // mandatory SH on M0. The second version permits both layers.
    fn layered_key(two: bool) -> Vec<u8> {
        let mut data = vec![
            1, 8, 22, 4, 0x80, 4, 0x80, 0x22, 0xaf, 0xff, 0x81, 0x98, 0, 0, 3, 0xee, 0xe6, 0x80,
            0x9a, 0xbf, 0x3b, 0xbf, 0x8a, 0xca, 0xd2, 42, 0x90, 0x20, 0xe0, 0, 0x72, 0xe8, 0xf8,
            0xa0, 0x80, 0,
        ];
        if two {
            data[4] = 0x84;
            data[7] = 0x32;
        }
        data.extend_from_slice(&include_bytes!("../tests/data/open-tip-sef.obu")[34..66]);
        data
    }

    #[test]
    fn the_sequence_header_counts_towards_the_embedded_layer_limit() {
        let mut decoder = Decoder::open(&Settings {
            n_threads: 1,
            output_invisible_frames: true,
            ..Default::default()
        })
        .unwrap();
        decoder
            .send_data(Some(Data::wrap(layered_key(false))))
            .unwrap();
        assert_eq!(decoder.get_picture().err(), Some(Rav2dError::InvalidData));
        assert!(decoder.ctx.refs.iter().all(|slot| slot.p.pic.is_none()));
        decoder
            .send_data(Some(Data::wrap(layered_key(true))))
            .unwrap();
        let key = decoder.get_picture().unwrap();
        assert_eq!(key.frame_hdr.as_ref().unwrap().mlayer_id, 1);
        assert_eq!(key.p.w, 64);
        assert_eq!(key.p.h, 64);
    }

    #[test]
    fn layer_declarations_apply_to_padding_and_direct_bridges() {
        let mut data = layered_key(false);
        data[25] = 41;
        data[26] = 0x10;
        data.remove(27); // M0 CLK, max M1, only one embedded layer
        let mut d = Decoder::open(&Settings {
            n_threads: 1,
            output_invisible_frames: true,
            ..Default::default()
        })
        .unwrap();
        d.send_data(Some(Data::wrap(data))).unwrap();
        let header = d.get_picture().unwrap().frame_hdr.clone().unwrap();
        assert_eq!(
            d.reconstruct_bridge(0, &header, (64, 64), 1 << 1, (0, 1, 0), false)
                .err(),
            Some(Rav2dError::InvalidData)
        );
        assert!(Arc::ptr_eq(
            d.ctx.refs[0].p.frame_hdr.as_ref().unwrap(),
            &header
        ));
        assert!(d.ctx.refs[1..].iter().all(|r| r.p.pic.is_none()));
        for (byte, layer) in [
            (0xe4, 0x20), // padding adds M1
            (0xe5, 0),    // no T1 in this sequence
            (0xe4, 0x3f), // global M1
            (0xe5, 0x1f), // global T1
            (0x88, 0),    // non-global temporal delimiter
            (0x90, 0x1f), // global CLK
        ] {
            d.send_data(Some(Data::wrap(vec![3, byte, layer, 0x80])))
                .unwrap();
            assert_eq!(
                d.get_picture().err(),
                Some(Rav2dError::InvalidData),
                "{byte:x} {layer:x}"
            );
        }
        d.send_data(Some(Data::wrap(vec![3, 0xe4, 0x1f, 0x80])))
            .unwrap();
        assert_eq!(d.get_picture().err(), Some(Rav2dError::Again));
        d.reconstruct_bridge(0, &header, (64, 64), 1 << 1, (0, 0, 0), false)
            .unwrap();
    }

    #[test]
    fn a_new_closed_key_counts_its_own_prefix_even_under_an_identical_header() {
        let mut key = layered_key(true);
        // Two distinct embedded IDs are allowed, up to M3.
        key[3..25].copy_from_slice(&[
            0x04, 0x84, 0x04, 0x80, 0x69, 0x57, 0xff, 0xc0, 0xcc, 0x00, 0x00, 0x01, 0xf7, 0x73,
            0x40, 0x4d, 0x5f, 0x9d, 0xdf, 0xc5, 0x65, 0x69,
        ]);
        let mut d = Decoder::open(&Settings {
            n_threads: 1,
            output_invisible_frames: true,
            ..Default::default()
        })
        .unwrap();
        d.send_data(Some(Data::wrap(key.clone()))).unwrap();
        assert_eq!(
            d.get_picture()
                .unwrap()
                .frame_hdr
                .clone()
                .unwrap()
                .mlayer_id,
            1
        );
        key[27] = 0x60;
        for (pad, valid) in [(0x60, true), (0x20, false), (0x60, true)] {
            let mut packet = key.clone();
            packet.splice(25..25, [3, 0xe4, pad, 0x80]);
            d.send_data(Some(Data::wrap(packet))).unwrap();
            if valid {
                assert_eq!(
                    d.get_picture()
                        .unwrap()
                        .frame_hdr
                        .clone()
                        .unwrap()
                        .mlayer_id,
                    3
                );
            } else {
                assert_eq!(d.get_picture().err(), Some(Rav2dError::InvalidData));
            }
        }
    }

    mod ras {
        use super::*;

        // AVM 1.0.0, 64x64 I420. The prediction residue is +7, so a
        // surviving LT picture (71) and the RAS (113) are distinguishable.
        const HEAD: &[u8] = &[
            0x01, 0x08, 0x17, 0x04, 0x80, 0x0a, 0x00, 0x15, 0x7f, 0xfc, 0x1e, 0x60, 0x00, 0x00,
            0x0e, 0x6e, 0xe6, 0xb3, 0x9a, 0xbf, 0x1b, 0x9f, 0x52, 0x6e, 0x65, 0x69,
        ];
        const KEY: &[u8] = &[
            0x13, 0x10, 0xe6, 0x00, 0x11, 0x80, 0x00, 0x00, 0x13, 0xaa, 0xb4, 0x87, 0x2f, 0x4d,
            0x32, 0xd4, 0x81, 0xa0, 0x92, 0x40,
        ];
        const P: &[u8] = &[
            0x01, 0x08, 0x0e, 0x1c, 0xf8, 0x12, 0x05, 0x22, 0x20, 0xee, 0x1e, 0x00, 0x60, 0x09,
            0x52, 0x84, 0x80,
        ];
        const SEF: &[u8] = &[1, 8, 3, 0x30, 0xc0, 0x14];

        // The same intra tile with different import and prediction lists.
        const EMPTY: &[u8] = &[0x16, 0x54, 0xe1, 0x02, 0x3f, 0xfc, 0xd0, 0x03, 0xc0, 0x18];
        const IMPORT: &[u8] = &[
            0x17, 0x54, 0xe2, 0x20, 0x47, 0xff, 0x9a, 0x00, 0x78, 0x03, 0x00,
        ];
        const LISTED: &[u8] = &[
            0x17, 0x54, 0xe2, 0x20, 0x48, 0xff, 0xf3, 0x40, 0x0f, 0x00, 0x60,
        ];

        fn ras(header: &[u8], restricted: bool) -> Vec<u8> {
            let mut data = header.to_vec();
            if restricted {
                data[2] |= 0x10;
            }
            data.extend([
                0xd9, 0x52, 0x5d, 0x43, 0xb2, 0x05, 0x7c, 0x10, 0x3c, 0x58, 0xca, 0xc8, 0x10,
            ]);
            data
        }

        fn decoder() -> Decoder {
            Decoder::open(&Settings {
                n_threads: 1,
                strict_std_compliance: true,
                ..Default::default()
            })
            .unwrap()
        }

        fn submit(d: &mut Decoder, data: &[u8]) -> Result<Picture, Rav2dError> {
            d.send_data(Some(Data::wrap(data.to_vec())))?;
            d.get_picture()
        }

        fn picture(d: &mut Decoder, data: &[u8], luma: u8) -> Picture {
            let pic = submit(d, data).unwrap();
            for (plane, value) in [luma, 96, 160].into_iter().enumerate() {
                let mut count = 0;
                for row in pic.plane_rows_u8(plane) {
                    assert!(row.iter().all(|&x| x == value));
                    count += row.len();
                }
                assert_eq!(count, if plane == 0 { 4096 } else { 1024 });
            }
            pic
        }

        fn warm() -> Decoder {
            let mut d = decoder();
            picture(&mut d, &[HEAD, KEY].concat(), 71);
            d
        }

        #[test]
        fn cold_entry_retains_only_the_first_refreshed_slot() {
            for restricted in [false, true] {
                let mut d = decoder();
                assert_eq!(submit(&mut d, HEAD).err(), Some(Rav2dError::Again));
                let pic = picture(&mut d, &ras(EMPTY, restricted), 113);
                assert_eq!(pic.frame_hdr.as_ref().unwrap().refresh_frame_flags, 0xff);
                picture(&mut d, P, 120);

                for (packet, offset, bit) in [(P, 7, 4), (SEF, 4, 8)] {
                    let mut d = decoder();
                    picture(&mut d, &[HEAD, &ras(EMPTY, restricted)].concat(), 113);
                    let mut alias = packet.to_vec();
                    alias[offset] |= bit; // ref_frame_idx or frame_to_show_map_idx = 1
                    assert_eq!(submit(&mut d, &alias).err(), Some(Rav2dError::InvalidData));
                }
            }
        }

        fn hidden_key() -> Vec<u8> {
            let mut hidden = KEY.to_vec();
            hidden[2..6].copy_from_slice(&[0xe4, 0, 0x08, 0xc0]);
            hidden
        }

        // Same tile as the 113 key, with implicit order 2 and an import
        // of LT 0. A genuine leading frame (order 1) can still decode
        // from that import, so treating this as a warm start leaks output.
        const OPEN: &[u8] = &[
            0x15, 0x14, 0xe0, 0x88, 0x10, 0x10, 0x46, 0, 0, 0, 0x13, 0xab, 0x52, 0xc7, 0x28, 0xab,
            0x10, 0x52, 0xfd, 0xb1, 0x45, 0x80,
        ];

        fn projected_x(packet: &[u8], x: u8) -> Vec<u8> {
            let mut extended = vec![packet[0] + 1, packet[1] | 0x80, x];
            extended.extend_from_slice(&packet[2..]);
            extended
        }

        fn following(leading: bool) -> Vec<u8> {
            let mut packet = P.to_vec();
            packet[3] = if leading { 0x18 } else { 0x1c };
            packet[5] = if leading { 0x0a } else { 0x1a };
            packet[6] = 0x09;
            packet
        }

        #[test]
        fn imported_key_selects_cold_open_only_at_decoder_entry() {
            let hidden = hidden_key();
            let leading = following(true);
            let regular = following(false);
            let mut d = decoder();
            picture(
                &mut d,
                &[HEAD, &hidden, OPEN, &leading, &regular].concat(),
                113,
            );
            assert_eq!(
                d.get_picture().unwrap().plane_rows_u8(0).next().unwrap()[0],
                78
            );
            assert_eq!(d.get_picture().err(), Some(Rav2dError::Again));

            // The same OLK following a previous *unit* must decode the leading picture.
            d.flush();
            picture(&mut d, &[HEAD, KEY].concat(), 71);
            assert_eq!(submit(&mut d, OPEN).err(), Some(Rav2dError::InvalidData));
            assert_eq!(
                submit(&mut d, &[HEAD, OPEN].concat()).err(),
                Some(Rav2dError::Again)
            );
            picture(&mut d, &leading, 78);
            assert_eq!(
                d.get_picture().unwrap().plane_rows_u8(0).next().unwrap()[0],
                113
            );
            picture(&mut d, &regular, 78);
        }

        #[test]
        fn imported_open_checks_scope_and_commits_after_reconstruction() {
            let mut d = Decoder::open(&Settings {
                n_threads: 1,
                output_invisible_frames: true,
                strict_std_compliance: true,
                ..Default::default()
            })
            .unwrap();
            for x in [0, 7] {
                d.flush();
                assert_eq!(submit(&mut d, &HEAD[..2]).err(), Some(Rav2dError::Again));
                assert_eq!(
                    submit(&mut d, &projected_x(&HEAD[2..], x)).err(),
                    Some(Rav2dError::Again)
                );
                picture(&mut d, &projected_x(&hidden_key(), x), 71);

                let mut wrong = OPEN.to_vec();
                wrong[3] |= 0x10; // ref_long_term_id = 1
                for rejected in [projected_x(OPEN, x + 1), projected_x(&wrong, x)] {
                    assert_eq!(
                        submit(&mut d, &rejected).err(),
                        Some(Rav2dError::InvalidData)
                    );
                }
                let view = crate::OrderHintContext {
                    valid_slots: 0,
                    temporal_layers: 1,
                    embedded_layers: 1,
                    restricted_references: 0,
                };
                d.send_projected_frame(Data::wrap(projected_x(OPEN, x)), view)
                    .unwrap();
                assert_eq!(d.get_picture().err(), Some(Rav2dError::InvalidData));
                picture(&mut d, &projected_x(OPEN, x), 113);
                let td = &HEAD[..2];
                assert_eq!(submit(&mut d, td).err(), Some(Rav2dError::Again));
                assert_eq!(
                    submit(&mut d, &projected_x(&following(true)[2..], x)).err(),
                    Some(Rav2dError::Again)
                );
                picture(
                    &mut d,
                    &[td, &projected_x(&following(false)[2..], x)].concat(),
                    78,
                );
            }
        }

        #[test]
        fn olk_itself_can_be_an_import_or_a_hidden_producer_before_sef() {
            let mut d = decoder();
            let key = &[0x14, 0x14, 0xe4, 0, 0x80, 0x42, 0x30, 0, 0];
            let leading = following(true);
            let regular = following(false);
            let input = [HEAD, key, &OPEN[10..], OPEN, &leading, &regular].concat();
            picture(&mut d, &input, 113);
            assert_eq!(
                d.get_picture().unwrap().plane_rows_u8(0).next().unwrap()[0],
                120
            );
            assert_eq!(d.get_picture().err(), Some(Rav2dError::Again));

            // This OLK imports 0 and stores LT 1. Its output is the SEF
            // right after it in the same layer, not another access point.
            d.flush();
            let mut open = OPEN.to_vec();
            open[2..4].copy_from_slice(&[0xe8, 0x80]);
            let next = [HEAD, &hidden_key(), &open, &[3, 0x30, 0xc8, 0x14]].concat();
            picture(&mut d, &next, 113);
            picture(&mut d, &regular, 78);
        }

        #[test]
        fn a_hidden_closed_key_and_its_sef_are_an_ordinary_layer() {
            // M0 is a hidden CLK and SEF. The next key is an ordinary
            // M7 picture at the same order, not an imported reference.
            let mut d = decoder();
            let key = &[0x15, 0x10, 0xc2, 0x04, 0, 8, 8, 0xc0, 0, 0];
            let sef = &[4, 0x30, 0x84, 0x18, 0x04];
            let upper = &[0x16, 0x90, 0xe0, 0xc2, 0x0a, 0, 0x80, 0x11, 0x80, 0, 0];
            picture(&mut d, &[MULTI, key, &KEY[8..], sef].concat(), 71);
            picture(&mut d, &[upper.as_slice(), &OPEN[10..]].concat(), 113);
            assert!(matches!(d.ctx.entry, crate::internal::Entry::Closed));
        }

        #[test]
        fn unresolved_key_prefix_cannot_cross_a_boundary_or_drive_a_bridge() {
            let mut d = decoder();
            let keys = &[0x15, 0x10, 0xc2, 0x04, 0, 8, 8, 0xc0, 0, 0];
            let open = &[0x15, 0x14, 0xc2, 8, 0, 4, 2, 0x30, 0, 0];
            let input = [MULTI, keys, &KEY[8..], open, &OPEN[10..]].concat();
            assert_eq!(submit(&mut d, &input).err(), Some(Rav2dError::Again));
            let source = d.ctx.refs[4].p.frame_hdr.clone().unwrap();
            assert_eq!(
                d.reconstruct_bridge(4, &source, (32, 32), 1, (0, 0, 0), false)
                    .err(),
                Some(Rav2dError::InvalidData)
            );
            assert_eq!(
                submit(&mut d, &HEAD[..2]).err(),
                Some(Rav2dError::InvalidData)
            );
            d.send_data(None).unwrap();
            assert_eq!(d.get_picture().err(), Some(Rav2dError::InvalidData));
            d.flush();
            picture(&mut d, &[HEAD, KEY].concat(), 71);
        }

        #[test]
        fn imports_are_required_even_without_prediction() {
            let hidden = hidden_key();
            for restricted in [false, true] {
                let frame = ras(IMPORT, restricted);
                let mut d = decoder();
                assert_eq!(
                    submit(&mut d, &[HEAD, &frame].concat()).err(),
                    Some(Rav2dError::InvalidData)
                );
                assert!(d.ctx.refs.iter().all(|r| r.p.frame_hdr.is_none()));
                d.flush();
                let pic = picture(&mut d, &[HEAD, &hidden, &frame].concat(), 113);
                assert_eq!(pic.frame_hdr.as_ref().unwrap().refresh_frame_flags, 0xfe);
                picture(&mut d, P, 78);

                let mut d = warm();
                let mut wrong = frame.clone();
                wrong[3] |= 0x40; // only LT 0 is present
                assert_eq!(
                    submit(&mut d, &[HEAD, &wrong].concat()).err(),
                    Some(Rav2dError::InvalidData)
                );
                assert!(!d.ctx.refs[0].restricted);
                picture(&mut d, &frame, 113);
                if restricted {
                    assert_eq!(submit(&mut d, SEF).err(), Some(Rav2dError::InvalidData));
                } else {
                    picture(&mut d, SEF, 71);
                }
            }
        }

        #[test]
        fn ras_predictions_must_name_live_imports() {
            let duplicate = &[
                0x17, 0x54, 0xe4, 0x04, 0x09, 0x1f, 0xfe, 0x68, 0x01, 0xe0, 0x0c,
            ];
            let unlisted = &[
                0x17, 0x54, 0xe1, 0x02, 0x47, 0xff, 0x9a, 0x00, 0x78, 0x03, 0x00,
            ];
            for restricted in [false, true] {
                for header in [LISTED, duplicate] {
                    let mut d = warm();
                    picture(&mut d, &[HEAD, &ras(header, restricted)].concat(), 113);
                    picture(&mut d, P, 78);
                }
                let mut d = warm();
                assert_eq!(
                    submit(&mut d, &[HEAD, &ras(unlisted, restricted)].concat()).err(),
                    Some(Rav2dError::InvalidData)
                );
            }
        }

        #[test]
        fn key_aliases_do_not_supply_a_replaced_import() {
            for import in [true, false] {
                let mut d = warm();
                let mut replace = P.to_vec();
                replace[5..7].copy_from_slice(&[0x0a, 0x03]); // order 1, refresh slot 0
                picture(&mut d, &replace, 78);
                let mut frame = ras(if import { IMPORT } else { EMPTY }, false);
                if import {
                    frame[4] = 0x87;
                } else {
                    frame[3] = 4;
                } // order 2
                let packet = [HEAD, &frame].concat();
                if import {
                    assert_eq!(submit(&mut d, &packet).err(), Some(Rav2dError::InvalidData));
                } else {
                    picture(&mut d, &packet, 113);
                }
            }
        }

        // AVM multi-layer sequence header, M0 pictures. Refresh flags are
        // explicit, so LT and short-term slots can be tested independently.
        const MULTI: &[u8] = &[
            0x01, 0x08, 0x20, 0x04, 0x08, 0x08, 0x0a, 0x07, 0x92, 0xaf, 0xff, 0x8d, 0x22, 0x10,
            0x40, 0x80, 0xff, 0xff, 0xcf, 0x30, 0, 0, 7, 0x37, 0x73, 0x51, 0xcd, 0x5f, 0x8d, 0xcf,
            0xa9, 0x37, 0x32, 0xb4, 0x80,
        ];

        #[test]
        fn explicit_refresh_must_replace_dependent_short_term_slots() {
            let key = &[0x15, 0x10, 0xc2, 0x02, 0, 0x10, 0x11, 0x80, 0, 0];
            let header = &[
                0x18, 0x54, 0xc2, 0x01, 0x02, 0x10, 0x3f, 0xfc, 0xd0, 0x03, 0xc0, 0x18,
            ];
            for valid in [true, false] {
                let mut d = decoder();
                picture(&mut d, &[MULTI, key, &KEY[8..]].concat(), 71);
                let mut frame = ras(header, false);
                if !valid {
                    frame[5] = 0x20; // refresh slot 4 instead of the short-term slot 3
                }
                let packet = [MULTI, &frame].concat();
                if valid {
                    picture(&mut d, &packet, 113);
                } else {
                    assert_eq!(submit(&mut d, &packet).err(), Some(Rav2dError::InvalidData));
                }
            }
        }

        #[test]
        fn a_hidden_open_key_does_not_remove_other_ras_imports() {
            // §7.3.9.1. Hidden CLK and OLK supply LT 0 and 1 in slots
            // 3 and 4. The RAS reads 4 and refreshes 5. The next TU
            // displays the CLK from slot 3, as in AVM 1.0.0.
            let clk = &[0x15, 0x10, 0xc2, 0x04, 0, 8, 8, 0xc0, 0, 0];
            let olk = &[
                0x15, 0x14, 0xc2, 8, 0, 4, 2, 0x30, 0, 0, 0x13, 0xab, 0x52, 0xc7, 0x28, 0xab, 0x10,
                0x52, 0xfd, 0xb1, 0x45, 0x80,
            ];
            let header = &[
                0x19, 0x54, 0xc2, 4, 0x0c, 0x09, 1, 0x9f, 0xfe, 0x68, 1, 0xe0, 0x0c,
            ];
            let mut d = decoder();
            picture(
                &mut d,
                &[MULTI, clk, &KEY[8..], olk, &ras(header, false)].concat(),
                113,
            );
            assert!(d.ctx.open_key.is_none());
            assert!(matches!(d.ctx.entry, crate::internal::Entry::Sequential));
            picture(&mut d, &[1, 8, 4, 0x30, 0x84, 0x18, 0x14], 71);
        }

        #[test]
        fn ras_requires_lt_signalling_and_an_unwrapped_order_hint() {
            let mut head = HEAD.to_vec();
            head[17] &= 0xf8; // long_term_frame_id_bits = 0, omit num_key_ref_frames
            let header = &[0x16, 0x54, 0xe8, 0x11, 0xff, 0xe6, 0x80, 0x1e, 0x00, 0xc0];
            assert_eq!(
                submit(&mut decoder(), &[head, ras(header, false)].concat()).err(),
                Some(Rav2dError::InvalidData)
            );
            for restricted in [false, true] {
                let mut d = warm();
                let mut anchor = P.to_vec();
                anchor[4..6].copy_from_slice(&[0xfa, 0xd2]); // order 90
                picture(&mut d, &anchor, 78);
                let packet = [HEAD, &ras(EMPTY, restricted)].concat();
                if restricted {
                    picture(&mut d, &packet, 113);
                } else {
                    assert_eq!(submit(&mut d, &packet).err(), Some(Rav2dError::InvalidData));
                }
            }
        }
    }

    // AVM 1.0.0 64x64 key and switch. Signal an explicit map for the
    // successor and refresh only slot 1, leaving the key in slot 0.
    fn switched_key(restricted: bool) -> Decoder {
        let data = include_bytes!("../tests/data/mt-bridge-switch.obu");
        let mut packet = data[..116].to_vec();
        packet[17] |= 0x10;
        packet.extend([12, 0x28, if restricted { 0xf8 } else { 0xe8 }, 0x10, 0x22]);
        packet.extend_from_slice(&data[132..]);
        packet.extend([1, 8]);
        let mut d = Decoder::open(&Settings {
            n_threads: 1,
            output_invisible_frames: true,
            ..Default::default()
        })
        .unwrap();
        d.send_data(Some(Data::wrap(packet))).unwrap();
        d.get_picture().unwrap();
        d.get_picture().unwrap();
        assert_eq!(d.get_picture().err(), Some(Rav2dError::Again));
        assert_eq!(d.ctx.refs[0].restricted, restricted);
        assert!(!d.ctx.refs[1].restricted);
        d
    }

    #[test]
    fn a_bridge_inherits_restriction_until_the_slot_is_replaced() {
        for restricted in [true, false] {
            let mut d = switched_key(restricted);
            let mut source = d.ctx.refs[0].p.frame_hdr.clone().unwrap();
            for (slot, size, mask) in [(0, 48, 0b1100), (2, 32, 1)] {
                let next = d
                    .reconstruct_bridge(slot, &source, (size, size), mask, (0, 0, 0), slot == 0)
                    .unwrap();
                let hdr = next.frame_hdr.as_ref().unwrap();
                assert_eq!(hdr.frame_offset, source.frame_offset);
                assert_eq!(hdr.restricted_references, u8::from(restricted));
                assert_eq!(
                    hdr.display_order_hint,
                    if restricted {
                        crate::env::RESTRICTED_OH
                    } else {
                        0
                    }
                );
                source = hdr.clone();
            }
            // Explicit inter prediction still uses the scaled samples in
            // slot 0 and writes a new, unrestricted picture to that slot.
            d.send_data(Some(Data::wrap(vec![
                12, 0x1c, 0xfc, 0x15, 0xe2, 0x43, 0xff, 0xc4, 0x20, 3, 0xc0, 4, 0x81,
            ])))
            .unwrap();
            let result = d.get_picture().unwrap();
            assert_eq!(
                result.frame_hdr.as_ref().unwrap().restricted_references,
                u8::from(restricted)
            );
            assert!(!d.ctx.refs[0].restricted);
            assert_eq!(d.ctx.refs[2].restricted, restricted);
            assert_eq!(d.ctx.refs[3].restricted, restricted);
        }
    }

    #[test]
    fn a_restricted_bridge_cannot_supply_context_dimensions_or_redisplay() {
        // AVM rejects each only when restricted_prediction_switch is set.
        for suffix in [
            &[
                12, 0x1c, 0xfc, 0x14, 0x22, 0x43, 0xff, 0xc4, 0x20, 3, 0xc0, 4, 0x81,
            ][..], // primary 0
            &[
                11, 0x1c, 0xfc, 0x15, 0xe2, 0x44, 0x42, 0, 0x3c, 0, 0x40, 0x81,
            ], // found_ref
            &[3, 0x30, 0xc0, 0x14], // explicit SEF
        ] {
            for restricted in [true, false] {
                let mut d = switched_key(restricted);
                let mut packet = vec![4, 0x4c, 0x87, 0xff, 0xc0]; // bridge 0 -> 0
                packet.extend_from_slice(suffix);
                d.send_data(Some(Data::wrap(packet))).unwrap();
                let bridge = d.get_picture().unwrap();
                assert_eq!(
                    d.get_picture().err(),
                    restricted.then_some(Rav2dError::InvalidData)
                );
                if restricted {
                    assert!(Arc::ptr_eq(
                        d.ctx.refs[0].p.frame_hdr.as_ref().unwrap(),
                        bridge.frame_hdr.as_ref().unwrap()
                    ));
                }
            }
        }
    }

    #[test]
    fn malformed_bridge_never_replaces_the_previous_producer() {
        let data = include_bytes!("../tests/data/mt-bridge-chain.obu");
        let mut d = Decoder::open(&Settings {
            n_threads: 1,
            output_invisible_frames: true,
            ..Default::default()
        })
        .unwrap();
        d.send_data(Some(Data::wrap(data[..77].to_vec()))).unwrap();
        let first = d.get_picture().unwrap().frame_hdr.clone().unwrap();
        // Consume the following temporal delimiter before the next packet.
        assert_eq!(d.get_picture().err(), Some(Rav2dError::Again));
        let bridge = &data[77..84];
        assert_eq!(bridge, [6, 0xcc, 0x20, 0x88, 0x37, 0x1b, 0x40]);
        for (offset, value) in [
            (3, 0x98), // unavailable source 1
            (4, 0x07), // empty refresh mask
            (4, 0x30), // width below half the original
            (6, 0),    // missing trailing one
            (6, 0x41), // nonzero padding
        ] {
            let mut broken = bridge.to_vec();
            broken[offset] = value;
            d.send_data(Some(Data::wrap(broken))).unwrap();
            assert_eq!(d.get_picture().err(), Some(Rav2dError::InvalidData));
            assert!(Arc::ptr_eq(
                d.ctx.refs[0].p.frame_hdr.as_ref().unwrap(),
                &first
            ));
            assert!(d.ctx.refs[1..].iter().all(|slot| slot.p.pic.is_none()));
        }
        for (bytes, index, size, mask) in [
            (bridge, 0, (57, 55), 0x06),
            (&data[84..91], 2, (32, 35), 0x30),
        ] {
            d.send_data(Some(Data::wrap(bytes.to_vec()))).unwrap();
            let pic = d.get_picture().unwrap();
            let hdr = pic.frame_hdr.as_ref().unwrap();
            assert_eq!(hdr.obu_type, Some(crate::headers::ObuType::Bridge));
            assert_eq!(hdr.refidx[0], index);
            assert_eq!((pic.p.w, pic.p.h), size);
            assert_eq!(hdr.refresh_frame_flags, mask);
            assert_eq!(hdr.display_order_hint, first.display_order_hint);
            assert_eq!(hdr.mlayer_id, 1);
            for i in 0..8 {
                if mask & (1 << i) != 0 {
                    assert!(Arc::ptr_eq(
                        d.ctx.refs[i].p.frame_hdr.as_ref().unwrap(),
                        hdr
                    ));
                }
            }
        }
    }

    #[test]
    fn bridge_keeps_its_target_layers_and_rejects_unavailable_sources() {
        // AVM 1.0.0 M0 key with one additional M and T layer and
        // explicit dependency maps, including the T1 self dependency.
        let key = [
            0x01, 0x08, 0x05, 0x40, 0x04, 0x00, 0x00, 0x40, 0x08, 0x48, 0x01, 0x00, 0x00, 0x02,
            0x00, 0x44, 0x40, 0x19, 0x04, 0x88, 0x0a, 0x24, 0xca, 0xbf, 0xfe, 0x3f, 0xe7, 0x98,
            0x00, 0x00, 0x03, 0xdb, 0xb9, 0xa0, 0x26, 0xaf, 0xce, 0xef, 0xd4, 0x9b, 0x99, 0x5a,
            0x40, 0x1f, 0x10, 0xf0, 0x00, 0x34, 0x87, 0x81, 0x7a, 0xf3, 0xbf, 0x80, 0x97, 0x83,
            0x75, 0x57, 0xff, 0xe2, 0x29, 0x0b, 0x23, 0x3a, 0x32, 0xfa, 0x67, 0xf8, 0x6f, 0xad,
            0xa6, 0x2b, 0x0d, 0x05, 0x1d,
        ];
        let mut decoder = Decoder::open(&Settings {
            n_threads: 1,
            output_invisible_frames: true,
            ..Default::default()
        })
        .unwrap();
        decoder.send_data(Some(Data::wrap(key.to_vec()))).unwrap();
        let key = decoder.get_picture().unwrap();
        let original = key.frame_hdr.as_ref().unwrap();
        // Model an open-key TU retaining only slot 0. A bridge in that
        // TU must add its refresh before the first subsequent regular TU.
        decoder.ctx.open_key = Some(crate::internal::OpenKey {
            refreshed: 1,
            ..Default::default()
        });
        let bridge = decoder
            .reconstruct_bridge(0, original, (55, 46), 1 << 5, (1, 1, 2), false)
            .unwrap();
        assert_eq!(decoder.ctx.open_key.unwrap().refreshed, 1 | (1 << 5));
        let header = bridge.frame_hdr.as_ref().unwrap();
        assert_eq!(
            (header.tlayer_id, header.mlayer_id, header.xlayer_id),
            (1, 1, 2)
        );
        assert_eq!(header.display_order_hint, original.display_order_hint);
        for layers in [(0, 1, 0), (1, 0, 0), (1, 2, 0), (2, 1, 0), (1, 1, 31)] {
            assert!(matches!(
                decoder.reconstruct_bridge(5, header, (32, 32), 1 << 5, layers, true),
                Err(Rav2dError::InvalidParam)
            ));
            assert!(Arc::ptr_eq(
                decoder.ctx.refs[5].p.pic.as_ref().unwrap(),
                &bridge
            ));
        }
        let next = decoder
            .reconstruct_bridge(5, header, (32, 32), 1 << 5, (1, 1, 0), true)
            .unwrap();
        assert!(decoder.ctx.open_key.is_none());
        assert_eq!(next.frame_hdr.as_ref().unwrap().xlayer_id, 0);
        assert_eq!((next.p.w, next.p.h), (32, 32));
        assert!(Arc::ptr_eq(
            decoder.ctx.refs[5].p.pic.as_ref().unwrap(),
            &next
        ));
    }

    #[test]
    fn bridge_refresh_is_atomic_and_shares_its_reconstruction() {
        use crate::cdf::{CdfContext, cdf_thread_init_static_qcat};
        use crate::headers::{FrameType, PRIMARY_REF_NONE};
        let mut decoder = Decoder::open(&Settings {
            n_threads: 1,
            output_invisible_frames: true,
            ..Default::default()
        })
        .unwrap();
        // Only the first temporal unit from the bundled 128x128 sequence.
        let key = &include_bytes!("../tests/data/cov-420-128x128.obu")[..1086];
        decoder.send_data(Some(Data::wrap(key.to_vec()))).unwrap();
        let decoded = decoder.get_picture().unwrap();
        let original = decoded.frame_hdr.as_ref().unwrap();
        let refresh = 0b110;
        let stale = Arc::new((**original).clone());
        for (source, header, size, mask) in [
            (0, &stale, (80, 77), refresh),
            (1, original, (80, 77), refresh),
            (0, original, (63, 77), refresh),
            (0, original, (80, 0), refresh),
            (0, original, (129, 77), refresh),
            (0, original, (80, 77), 0),
            (u8::MAX, original, (80, 77), refresh),
        ] {
            assert!(
                decoder
                    .reconstruct_bridge(source, header, size, mask, (0, 0, 0), false)
                    .is_err()
            );
            for slot in &decoder.ctx.refs[..3] {
                assert!(Arc::ptr_eq(slot.p.frame_hdr.as_ref().unwrap(), original));
            }
        }
        // A rejected allocation after validation must leave the original
        // picture in every slot, and permit a retry with the same identity.
        let allocator = decoder.allocator.clone();
        let pool = Arc::new(MemPool::new());
        pool.end();
        decoder.set_picture_allocator(Arc::new(DefaultPicAllocator::with_pool(pool)));
        assert!(matches!(
            decoder.reconstruct_bridge(0, original, (80, 77), refresh, (0, 0, 0), false),
            Err(Rav2dError::OutOfMemory)
        ));
        for slot in &decoder.ctx.refs[..3] {
            assert!(Arc::ptr_eq(slot.p.frame_hdr.as_ref().unwrap(), original));
            assert!(Arc::ptr_eq(
                slot.p.pic.as_ref().unwrap(),
                decoder.ctx.refs[0].p.pic.as_ref().unwrap()
            ));
        }
        decoder.set_picture_allocator(allocator);
        let bridge = decoder
            .reconstruct_bridge(0, original, (80, 77), refresh, (0, 0, 0), false)
            .unwrap();
        assert!(matches!(decoder.get_picture(), Err(Rav2dError::Again)));
        assert!(Arc::ptr_eq(
            decoder.ctx.refs[0].p.frame_hdr.as_ref().unwrap(),
            original
        ));
        let hdr = bridge.frame_hdr.as_ref().unwrap();
        assert_eq!(hdr.frame_type, FrameType::Inter);
        assert_eq!(hdr.primary_ref_frame, PRIMARY_REF_NONE);
        assert_eq!(hdr.frame_offset, original.frame_offset);
        assert_eq!(hdr.quant.yac, original.quant.yac);
        assert_eq!(hdr.quant.uac_delta, original.quant.uac_delta);
        assert_eq!(hdr.quant.vac_delta, original.quant.vac_delta);
        let seq = bridge.seq_hdr.as_ref().unwrap();
        let defaults = CdfContext::init_from_defaults(
            cdf_thread_init_static_qcat(u32::from(hdr.quant.yac)) as usize,
            seq.reduced_tx_part_set,
        );
        for slot in &decoder.ctx.refs[1..=2] {
            assert!(Arc::ptr_eq(slot.p.pic.as_ref().unwrap(), &bridge));
            assert!(Arc::ptr_eq(slot.p.frame_hdr.as_ref().unwrap(), hdr));
            assert_eq!(slot.refpoc[0], original.display_order_hint);
            assert!(slot.segmap.is_none() && slot.ccsomap.is_none());
            assert_eq!(slot.cdf.as_ref().unwrap().m.data, defaults.m.data);
            assert_eq!(slot.cdf.as_ref().unwrap().coef.data, defaults.coef.data);
            assert_eq!(slot.refmvs.is_some(), seq.ref_frame_mvs);
            if let Some(grid) = &slot.refmvs {
                // SAFETY: bridge prediction initializes the r variant.
                assert!(grid.iter().all(|b| unsafe { b.r#ref.r } == [0; 2]));
            }
        }
        // Replacing one alias must not invalidate the other. A header with
        // a coincident order hint is insufficient to select a stale slot.
        let replacement = decoder
            .reconstruct_bridge(1, hdr, (80, 77), 2, (0, 0, 0), false)
            .unwrap();
        for plane in 0..3 {
            assert!(
                bridge
                    .plane_rows_bytes(plane)
                    .eq(replacement.plane_rows_bytes(plane))
            );
        }
        assert!(
            decoder
                .reconstruct_bridge(1, hdr, (80, 77), refresh, (0, 0, 0), false)
                .is_err()
        );
        assert!(Arc::ptr_eq(
            decoder.ctx.refs[1].p.pic.as_ref().unwrap(),
            &replacement
        ));
        assert!(Arc::ptr_eq(
            decoder.ctx.refs[2].p.pic.as_ref().unwrap(),
            &bridge
        ));
        decoder.flush();
        assert_eq!(Arc::strong_count(&bridge), 1);
        assert_eq!(Arc::strong_count(&replacement), 1);
        assert!(
            decoder
                .reconstruct_bridge(2, hdr, (80, 77), refresh, (0, 0, 0), false)
                .is_err()
        );
    }

    #[test]
    fn test_set_picture_allocator_is_used() {
        use crate::picture::{PicAllocator, PictureAllocation, PictureParameters};
        use std::sync::atomic::{AtomicUsize, Ordering};

        // A custom allocator that counts allocations and delegates the actual
        // buffer to the default allocator, proving the setter is honoured.
        struct CountingAllocator {
            inner: crate::picture::DefaultPicAllocator,
            allocs: Arc<AtomicUsize>,
        }
        // SAFETY: every allocation is produced by `DefaultPicAllocator`, which
        // upholds the contract; this wrapper only counts the calls.
        unsafe impl PicAllocator for CountingAllocator {
            fn alloc_picture(&self, p: &PictureParameters) -> Option<PictureAllocation> {
                self.allocs.fetch_add(1, Ordering::Relaxed);
                self.inner.alloc_picture(p)
            }
            fn release_picture(&self, alloc: PictureAllocation) {
                self.inner.release_picture(alloc);
            }
        }

        let allocs = Arc::new(AtomicUsize::new(0));
        let mut d = Decoder::open(&Settings::default()).unwrap();
        d.set_picture_allocator(Arc::new(CountingAllocator {
            inner: crate::picture::DefaultPicAllocator::new(),
            allocs: allocs.clone(),
        }));

        // Decode a bundled keyframe; the custom allocator must have been called.
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/hbd-10bit-128x128-intra.obu"
        );
        if let Ok(bytes) = std::fs::read(path) {
            let _ = d.send_data(Some(Data::wrap(bytes)));
            let _ = d.send_data(None);
            while let Ok(pic) = d.get_picture() {
                drop(pic);
            }
            assert!(
                allocs.load(Ordering::Relaxed) > 0,
                "custom picture allocator was never invoked"
            );
        }
    }
}
