use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicU32};

use crate::cdf::CdfContext;
use crate::dsp::{DSPContext, PalDSPContext, RefmvsDSPContext};
use crate::env::{BlockContext, SBEdgeCtx};
use crate::headers::{
    ContentInterpretation, ContentLightLevel, FilmGrainData, FrameHeader, MAX_SEGMENTS,
    MasteringDisplay, ObuType, SequenceHeader, WarpedMotionParams,
};
use crate::levels::{Av2Block, BlockSize, RefPair};
use crate::lf_mask::{Av2Filter, Av2Restoration, Av2RestorationUnit};
use crate::refmvs;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TaskType {
    Init = 0,
    InitCdf = 1,
    TileEntropy = 2,
    EntropyProgress = 3,
    TileMvResolution = 4,
    TileReconstruction = 5,
    DeblockCols = 6,
    DeblockRows = 7,
    Cdef = 8,
    LoopRestoration = 9,
    ReconstructionProgress = 10,
    FgPrep = 11,
    FgApply = 12,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Pass {
    Entropy = 1,
    MvRes = 2,
    Recon = 4,
}

pub const PASS_ALL: u8 = Pass::Entropy as u8 | Pass::MvRes as u8 | Pass::Recon as u8;

#[derive(Clone, Copy, Default)]
pub struct CodedBlockInfo {
    pub eob: [i16; 3],
    pub txtp: [u16; 3],
}

#[derive(Clone, Copy, Default)]
pub struct ScalableMotionParams {
    pub scale: i32,
    pub step: i32,
}

#[derive(Default)]
pub struct NsWienerBank {
    pub bank_size: [u8; 16],
    pub bank_idx: [u8; 16],
    pub filter: [[[i8; 32]; 16]; 4],
}

pub struct TileState {
    pub cdf: CdfContext,
    pub msac_buf: Vec<u8>,

    pub tiling: TileBounds,

    pub progress: [AtomicI32; 3],
    pub frame_thread: [TileStateFrameThread; 2],

    pub lowest_pixel: Vec<[[i32; 2]; 7]>,

    pub dqmem: [[[u32; 2]; 3]; MAX_SEGMENTS],
    pub last_qidx: i32,

    pub lr_ref: [Vec<Av2RestorationUnit>; 3],

    pub ns_wiener_bank: [NsWienerBank; 3],

    pub tile_start_off: u32,
}

impl Default for TileState {
    fn default() -> Self {
        Self {
            cdf: Default::default(),
            msac_buf: Vec::new(),
            tiling: Default::default(),
            progress: [AtomicI32::new(0), AtomicI32::new(0), AtomicI32::new(0)],
            frame_thread: Default::default(),
            lowest_pixel: Vec::new(),
            dqmem: [[[0; 2]; 3]; MAX_SEGMENTS],
            last_qidx: 0,
            lr_ref: Default::default(),
            ns_wiener_bank: Default::default(),
            tile_start_off: 0,
        }
    }
}

#[derive(Clone, Default)]
pub struct TileBounds {
    pub col_start: i32,
    pub col_end: i32,
    pub row_start: i32,
    pub row_end: i32,
    pub col: i32,
    pub row: i32,
}

#[derive(Default)]
pub struct TileStateFrameThread {
    pub pal_idx: Vec<u8>,
    pub cbi: Vec<CodedBlockInfo>,
    pub cf: Vec<i32>,
    pub partition: [Vec<u8>; 2],
}

pub struct FrameThread {
    pub next_tile_row: [i32; 2],
    pub entropy_progress: AtomicI32,
    pub deblock_progress: AtomicI32,
    pub b: Vec<Av2Block>,
    pub cbi: Vec<CodedBlockInfo>,
    pub pal_idx: Vec<u8>,
    pub cf: Vec<i32>,
    pub partition: Vec<u8>,
    pub prog_sz: i32,
    pub tile_start_off: Vec<u32>,
    pub scheduled: i32,
}

impl Default for FrameThread {
    fn default() -> Self {
        Self {
            next_tile_row: [0; 2],
            entropy_progress: AtomicI32::new(0),
            deblock_progress: AtomicI32::new(0),
            b: Vec::new(),
            cbi: Vec::new(),
            pal_idx: Vec::new(),
            cf: Vec::new(),
            partition: Vec::new(),
            prog_sz: 0,
            tile_start_off: Vec::new(),
            scheduled: 0,
        }
    }
}

#[derive(Default)]
pub struct LoopFilterState {
    pub mask: Vec<Av2Filter>,
    pub lr_mask: Vec<Av2Restoration>,
    pub segmap_uv: Vec<u8>,
    pub uv_segmap_stride: isize,
    pub cdef_buf_plane_sz: [i32; 2],
    pub cdef_buf_sbh: i32,
    pub lr_buf_plane_sz: [i32; 4],
    pub re_sz: i32,
    pub base_q: i32,
    pub gdf_ref_dst_idx: i32,
    pub restore_planes: i32,
    pub wiener_idx: usize,
    pub ns_subclass_class_idx: Option<usize>,
    pub lr_db_line: [Vec<u8>; 3],
    /// CDEF pre-filter top-row backup, double-buffered (2 banks x 3 planes).
    /// Each plane bank holds 2 rows of the (positive-stride) plane width; the
    /// `cdef_line_toggle` selects which bank holds the previous band's backup.
    /// This is the single-thread (`have_tt == 0`) analogue of dav2d's
    /// `f->lf.cdef_line[2][3]`.
    pub cdef_line: [[Vec<u8>; 3]; 2],
    pub cdef_line_toggle: usize,
    /// HBD (16-bit sample) counterparts of `lr_db_line` and
    /// `cdef_line`. A decoder instance runs a single bitstream at a single bit
    /// depth, so only one family is ever allocated; `LfPixelBufs` selects the
    /// matching family per `BitDepth` instantiation.
    pub lr_db_line16: [Vec<u16>; 3],
    pub cdef_line16: [[Vec<u16>; 3]; 2],
    pub p: [Vec<u8>; 3],
    pub ns_subclass_lut: Vec<u8>,
    pub pc_subclass_lut: Vec<u8>,
    pub pc_filters: Vec<[i16; 13]>,
}

/// Selects the pixel-typed line-buffer family of [`LoopFilterState`] matching a
/// `BitDepth` instantiation (u8 buffers for 8bpc, u16 for HBD), the Rust
/// analogue of dav2d's per-bitdepth template instantiation of `f->lf`.
pub trait LfPixelBufs: crate::pixel::BitDepth {
    fn lr_db_line(lf: &LoopFilterState) -> &[Vec<Self::Pixel>; 3];
    fn lr_db_line_mut(lf: &mut LoopFilterState) -> &mut [Vec<Self::Pixel>; 3];
    /// The CDEF top-row banks together with the toggle index (one borrow).
    fn cdef_bufs(lf: &mut LoopFilterState) -> (&mut [[Vec<Self::Pixel>; 3]; 2], &mut usize);
}

impl LfPixelBufs for crate::pixel::BitDepth8 {
    fn lr_db_line(lf: &LoopFilterState) -> &[Vec<u8>; 3] {
        &lf.lr_db_line
    }
    fn lr_db_line_mut(lf: &mut LoopFilterState) -> &mut [Vec<u8>; 3] {
        &mut lf.lr_db_line
    }
    fn cdef_bufs(lf: &mut LoopFilterState) -> (&mut [[Vec<u8>; 3]; 2], &mut usize) {
        (&mut lf.cdef_line, &mut lf.cdef_line_toggle)
    }
}

impl LfPixelBufs for crate::pixel::BitDepth16 {
    fn lr_db_line(lf: &LoopFilterState) -> &[Vec<u16>; 3] {
        &lf.lr_db_line16
    }
    fn lr_db_line_mut(lf: &mut LoopFilterState) -> &mut [Vec<u16>; 3] {
        &mut lf.lr_db_line16
    }
    fn cdef_bufs(lf: &mut LoopFilterState) -> (&mut [[Vec<u16>; 3]; 2], &mut usize) {
        (&mut lf.cdef_line16, &mut lf.cdef_line_toggle)
    }
}

#[derive(Default)]
pub struct FrameContext {
    pub seq_hdr: Arc<SequenceHeader>,
    pub frame_hdr: Arc<FrameHeader>,

    pub cur: ThreadPicture,
    pub refp: [ThreadPicture; 7],

    pub mvs: Vec<refmvs::TemporalBlock>,
    pub ref_mvs: [Option<Vec<refmvs::TemporalBlock>>; 7],

    pub cur_segmap: Vec<u8>,
    pub prev_segmap: Option<Vec<u8>>,

    pub cur_ccsomap: Vec<u8>,
    pub prev_ccsomap: [Option<Vec<u8>>; 3],

    pub refpoc: [i32; 7],
    pub refrefpoc: [[i32; 7]; 7],
    pub refcnt: [u8; 7],
    pub refdir: [u8; 8],
    pub refdir_intra: i8,
    pub furthest_future_refidx: i8,
    pub absrefdist: [u8; 7],
    pub refdist: [i8; 7],
    pub skip_mode_refs: RefPair,
    pub gmv_warp_allowed: [u8; 7],
    pub use_pri_sec_cdf: i32,

    pub tile: Vec<TileGroup>,
    pub n_tile_data: i32,

    pub svc: [[ScalableMotionParams; 2]; 7],

    pub ts: Vec<TileState>,
    pub n_ts: i32,
    pub dsp: Arc<[DSPContext; 3]>,

    pub b4_stride: isize,
    pub bw: i32,
    pub bh: i32,
    pub sb256w: i32,
    pub sb256h: i32,
    pub sbh: i32,
    pub sb_shift: i32,
    pub sb_step: i32,
    pub ss_ver: i32,
    pub ss_hor: i32,

    pub dq: [[[u32; 2]; 3]; MAX_SEGMENTS],
    pub user_qm: Option<Arc<crate::quantizer::UserMatrices>>,

    pub a: Vec<BlockContext>,
    pub a_sz: i32,
    pub rf: refmvs::Frame,
    pub bitdepth_max: i32,
    pub root_bs: BlockSize,

    pub frame_thread: FrameThread,
    #[cfg(feature = "block-map")]
    pub(crate) block_capture: Option<crate::block_map::Capture>,
    pub lf: LoopFilterState,

    /// In-loop filter flag word (DAV2D_INLOOPFILTER_* bits) threaded from the
    /// decoder's `Settings.inloop_filters`. Defaults to 0 (filters off) so any
    /// path constructing a `FrameContext` directly keeps pre-filter behaviour;
    /// `submit_frame` sets it from the configured filters.
    pub inloop_filters: u32,

    /// Output picture buffer that reconstruction writes into (the pixel planes
    /// that `cur` only describes as metadata).
    pub cur_pic: crate::picture::Picture,

    /// Entropy CDF this frame decodes with (dav2d `f->in_cdf`). `None` selects
    /// the static qcat init (keyframe / primary_ref_frame == NONE).
    pub in_cdf: Option<CdfContext>,
    /// Finalized entropy CDF after decode (dav2d `f->out_cdf`); merged from the
    /// update tile, count reset. Stored into refreshed `c.refs[i].cdf`.
    pub out_cdf: Option<Arc<CdfContext>>,
}

#[derive(Clone, Default)]
pub struct ThreadPicture {
    pub visible: bool,
    pub showable: bool,
    pub frame_hdr: Option<Arc<FrameHeader>>,
    pub progress: [Arc<AtomicU32>; 2],
    /// Shared decoded picture pixels. Set when this slot references a fully
    /// reconstructed frame (inter reference setup / ref-list update). `None` for
    /// header-only ref tracking. Mirrors dav2d's refcounted `Dav2dThreadPicture`.
    pub pic: Option<Arc<crate::picture::Picture>>,
}

pub struct TileGroup {
    pub data: Vec<u8>,
    pub start: i32,
    pub end: i32,
}

pub struct TaskContext {
    pub bx: i32,
    pub by: i32,
    pub cbx: i32,
    pub cby: i32,
    pub sdp_cfl_disallowed: i32,
    pub intra_region: i32,
    pub l: BlockContext,
    pub a_sb_cache: SBEdgeCtx,
    pub is_coded: [[u64; 64]; 2],

    pub pb: PbContext,
    pub rt: refmvs::Tile,

    pub chroma_txtp: [[u16; 2]; 256],
    pub chroma_eob: [[i16; 2]; 256],
    pub cf_uv: Vec<i32>,

    pub luma_intra_dir_mode_map: [u8; 256],
    pub luma_fsc_map: [u8; 256],

    pub txtp_map: [u8; 256],
    pub warpmv: [WarpedMotionParams; 2],
    pub lf_mask: Vec<Av2Filter>,
    pub top_pre_cdef_toggle: i32,
    pub u_has_cf: u8,

    pub pass: u8,
}

#[derive(Clone, Default)]
pub struct PbContext {
    pub col_start: i32,
    pub row_start: i32,
    pub bawp: [BawpParams; 3],
}

#[derive(Clone, Copy, Default)]
pub struct BawpParams {
    pub alpha: i32,
    pub beta: i32,
}

pub struct CdfThreadContext {
    pub cdf: CdfContext,
    pub progress: AtomicI32,
}

/// Original, unaligned frame header retained only while more groups follow.
/// The first bit of payload is is_first_tile_group, outside the copy.
pub(crate) struct TileHeader {
    pub kind: crate::headers::ObuType,
    pub payload: Vec<u8>,
    pub bits: u32,
}

/// The high-level syntax which may precede a frame. Bounded by the
/// number of slots, even if each declaration arrives in its own packet.
#[derive(Clone, Default)]
pub(crate) struct Headers {
    pub seq_hdr: Option<Arc<SequenceHeader>>,
    pub coded_layers: CodedLayers,
    pub content_light: Option<ContentLightLevel>,
    pub mastering_display: Option<MasteringDisplay>,
    pub ci: Option<ContentInterpretation>,
    pub fgm: FilmGrainModels,
    /// The sequence header each multi-frame header names, by its id (dav2d
    /// a0c3271a keeps the whole header but reads nothing else from it).
    pub multi_frame_hdr_seq_ids: [Option<u8>; crate::obu::MAX_MFH_NUM],
}

/// §7.3.9.1. At initial access a hidden LT key is ambiguous until the
/// next picture: it may be an ordinary non-output picture, or it may
/// supply a later access point. Only committed, disjoint slots count.
#[derive(Clone, Copy)]
pub(crate) struct KeyPrefix {
    x: u8,
    ids: u128,
    slots: u16,
    open: bool,
    awaiting_target: bool,
}

impl KeyPrefix {
    fn completed_by(&self, hdr: &FrameHeader) -> bool {
        matches!(hdr.obu_type, Some(ObuType::OpenLoopKf | ObuType::Ras))
            && hdr.long_term_ids == self.ids
    }

    fn extend(previous: Option<Self>, hdr: &FrameHeader) -> Option<Self> {
        let open = hdr.obu_type == Some(ObuType::OpenLoopKf);
        if !(open || hdr.obu_type == Some(ObuType::ClosedLoopKf))
            || hdr.show_immediate != 0
            || hdr.show_implicit != 0
            || hdr.ltr_id < 0
            || hdr.refresh_frame_flags == 0
            || previous.is_some_and(|p| (p.open && !open) || p.slots & hdr.refresh_frame_flags != 0)
        {
            return None;
        }
        // §7.23: only the first refreshed slot of a key is valid.
        let slot = 1 << hdr.refresh_frame_flags.trailing_zeros();
        Some(Self {
            x: hdr.xlayer_id,
            ids: previous.map_or(0, |p| p.ids) | (1 << hdr.ltr_id),
            slots: previous.map_or(0, |p| p.slots) | slot,
            open,
            awaiting_target: previous.is_some_and(|p| !p.completed_by(hdr)),
        })
    }
}

/// AV2 §§7.3.6, 7.4.4. Only an OLK at decoder entry skips leading
/// units. A sequential OLK retains the preceding reference history.
#[derive(Default)]
pub(crate) enum Entry {
    #[default]
    Initial,
    Keys(KeyPrefix),
    // An ordinary CLK already produced output in the entry TU. It
    // cannot subsequently be reclassified as a §7.3.9.1 import.
    Closed,
    Sequential,
    Open {
        x: u8,
        // Only when the next TU starts with HLS. Its first frame
        // determines whether the declarations and errors apply.
        prefix: crate::error::Result<Option<Box<Headers>>>,
    },
    Leading(u8),
}

impl Entry {
    // Validate before reconstruction. A later tile failure must leave
    // the candidate and the associated reference pictures untouched.
    pub fn check(
        &self,
        hdr: &FrameHeader,
        first: bool,
        available: u16,
    ) -> crate::error::Result<()> {
        use crate::Rav2dError::InvalidData;
        let open = hdr.obu_type == Some(ObuType::OpenLoopKf);
        match self {
            Self::Keys(keys) => {
                if first
                    || hdr.xlayer_id != keys.x
                    || hdr.obu_type.is_some_and(ObuType::leading)
                    || (open && hdr.long_term_ids & !keys.ids != 0)
                    || (hdr.long_term_ids != 0 && keys.slots & !available != 0)
                {
                    return Err(InvalidData);
                }
                // A second key in the same layer, or a mixture of
                // closed and open keys, requires the import exception.
                if (keys.awaiting_target || open || hdr.obu_type == Some(ObuType::ClosedLoopKf))
                    && !keys.completed_by(hdr)
                    && KeyPrefix::extend(Some(*keys), hdr).is_none()
                {
                    return Err(InvalidData);
                }
            }
            Self::Initial if open && hdr.long_term_ids != 0 => return Err(InvalidData),
            Self::Closed if !first && open => return Err(InvalidData),
            Self::Open { .. }
                if !first
                    && (hdr.obu_type == Some(ObuType::ClosedLoopKf)
                        || (open && hdr.long_term_ids != 0)) =>
            {
                return Err(InvalidData);
            }
            _ => {}
        }
        Ok(())
    }

    pub fn completes_imports(&self, hdr: &FrameHeader) -> bool {
        matches!(self, Self::Keys(keys) if keys.completed_by(hdr))
    }

    pub fn commit(&mut self, hdr: &FrameHeader, first: bool) {
        let keys = match self {
            Self::Initial => None,
            Self::Keys(keys) => Some(*keys),
            _ => {
                if first {
                    *self = Self::Sequential;
                }
                return;
            }
        };
        *self = if let Some(prefix) = KeyPrefix::extend(keys, hdr) {
            Self::Keys(prefix)
        } else if hdr.obu_type == Some(ObuType::OpenLoopKf)
            || keys.is_some_and(|k| k.open && !k.completed_by(hdr))
        {
            Self::Open {
                x: hdr.xlayer_id,
                prefix: Ok(None),
            }
        } else if hdr.obu_type == Some(ObuType::ClosedLoopKf)
            || keys.is_some_and(|k| !k.completed_by(hdr))
        {
            Self::Closed
        } else {
            Self::Sequential
        };
    }

    // A prefix is local to one coded extended layer unit. It cannot
    // borrow its target from the next TU or finish without an output.
    pub fn check_unit_end(&self) -> crate::error::Result<()> {
        if matches!(self, Self::Keys(_)) {
            return Err(crate::Rav2dError::InvalidData);
        }
        Ok(())
    }

    pub fn take_prefix(&mut self) -> crate::error::Result<Option<Box<Headers>>> {
        match self {
            Self::Open { prefix, .. } => std::mem::replace(prefix, Ok(None)),
            _ => Ok(None),
        }
    }
}

pub struct DecoderContext {
    /// Picture allocator for reconstructed/output frames (dav2d
    /// `Dav2dPicAllocator`). Defaults to the built-in allocator; a custom one
    /// is installed via `Decoder::set_picture_allocator`.
    pub allocator: Arc<dyn crate::picture::PicAllocator>,
    pub hls: Headers,
    pub entry: Entry,
    pub frame_hdr: Option<Arc<FrameHeader>>,

    pub tile: Vec<TileGroup>,
    pub n_tile_data: i32,
    pub n_tiles: i32,
    pub(crate) tile_header: Option<TileHeader>,

    pub refs: [RefState; crate::headers::NUM_REF_FRAMES],
    pub cdf: Vec<CdfThreadContext>,

    pub dsp: Arc<[DSPContext; 3]>,
    pub pal_dsp: PalDSPContext,
    pub refmvs_dsp: RefmvsDSPContext,

    pub apply_grain: bool,
    pub operating_point: i32,
    pub operating_point_idc: u32,
    pub all_layers: bool,
    pub max_spatial_id: i32,
    pub frame_size_limit: u32,
    pub strict_std_compliance: bool,
    pub output_invisible_frames: bool,
    pub n_passes: i32,

    /// In-loop filter flag word (DAV2D_INLOOPFILTER_* bits) from the configured
    /// `Settings.inloop_filters`. Threaded onto each `FrameContext` in
    /// `submit_frame` so the per-superblock-row filter pass can gate each stage.
    pub inloop_filters: u32,

    /// Bring-up gate: run the single-threaded frame decode from `parse_obus`.
    /// Off by default while reconstruction and the entropy-path bugs are being
    /// worked through; the orchestration runs end-to-end when enabled.
    pub run_decode: bool,

    /// One input OBU at a time produces at most the reference slots
    /// plus the current picture. No further input until these are read.
    pub frame_out: std::collections::VecDeque<crate::picture::Picture>,
    #[cfg(feature = "block-map")]
    pub(crate) block_request: Option<crate::block_map::Request>,

    pub first_in_tu: bool,
    /// Reference and implicit output boundary of the open key.
    pub open_key: Option<OpenKey>,
    /// Taken by the first frame header in a projected input packet.
    pub order_context: Option<crate::OrderHintContext>,

    /// Worker-thread budget (`Settings.n_threads` resolved to `n_tc`). Used to
    /// parallelise the disjoint-output display passes (output-frame copy / film
    /// grain). `1` keeps every such pass on the byte-identical sequential path.
    pub n_tc: u32,
}

impl DecoderContext {
    pub(crate) fn discard_tile_groups(&mut self) {
        self.order_context = None;
        self.frame_hdr = None;
        self.tile.clear();
        self.n_tile_data = 0;
        self.n_tiles = 0;
        self.tile_header = None;
    }
}

/// AV2 §§6.13, 6.17.10.1, 7.3.8.8. A definition carries its own
/// layout and layer IDs. Only the selected slot must match the picture.
#[derive(Clone, Copy, PartialEq, Eq)]
struct GrainModel {
    layout: crate::headers::PixelLayout,
    layers: (u8, u8, u8),
    data: FilmGrainData,
}

#[derive(Clone, Default)]
pub(crate) struct FilmGrainModels {
    active: [Option<GrainModel>; 8],
    prefix: [Option<GrainModel>; 8],
    leading: u8,
    external: u8,
    // None until the first delimiter or coded picture.
    updated_in_tu: Option<u8>,
    open_tu: bool,
}

impl FilmGrainModels {
    pub fn delimiter(&mut self) -> crate::error::Result<()> {
        if self.updated_in_tu.is_none() {
            // §7.3.7: an initial SH/FGM configuration before the very
            // first TD is external. Packet boundaries alone mean nothing.
            for (i, pending) in self.prefix.iter_mut().enumerate() {
                if let Some(model) = pending.take() {
                    self.active[i] = Some(model);
                    self.external |= 1 << i;
                }
            }
        } else if self.prefix.iter().any(Option::is_some) {
            return Err(crate::Rav2dError::InvalidData);
        }
        self.begin_unit();
        Ok(())
    }

    pub fn begin_unit(&mut self) {
        self.updated_in_tu = Some(0);
        self.open_tu = false;
    }

    // §§6.13, 7.3.8.1, 7.4. Strict in-band checking cannot assume an
    // earlier model is supplied externally at a random access point.
    // Ordinary sequential decoding retains it until superseded.
    fn unavailable(&self, kind: Option<ObuType>, strict: bool) -> u8 {
        match kind {
            Some(ObuType::ClosedLoopKf | ObuType::OpenLoopKf | ObuType::Ras) if strict => {
                !(self.updated_in_tu.unwrap_or_default() | self.external)
            }
            Some(k) if k.leading() => 0,
            _ => self.leading,
        }
    }

    pub fn stage(
        &mut self,
        updates: [Option<FilmGrainData>; 8],
        layout: crate::headers::PixelLayout,
        layers: (u8, u8, u8),
    ) -> crate::error::Result<()> {
        if self
            .prefix
            .iter()
            .zip(&updates)
            .any(|(old, new)| old.is_some() && new.is_some())
        {
            return Err(crate::Rav2dError::InvalidData);
        }
        for (slot, update) in self.prefix.iter_mut().zip(updates) {
            if let Some(data) = update {
                *slot = Some(GrainModel {
                    layout,
                    layers,
                    data,
                });
            }
        }
        Ok(())
    }

    pub fn select(
        &self,
        seq: &SequenceHeader,
        header: &FrameHeader,
        (t, m, x): (u8, u8, u8),
        strict: bool,
    ) -> crate::error::Result<Option<FilmGrainData>> {
        use crate::Rav2dError::InvalidData;
        if header.film_grain.present == 0 {
            return Ok(None);
        }
        let i = header.film_grain.id as usize;
        let unavailable = self.unavailable(header.obu_type, strict);
        let model = self.prefix[i]
            .as_ref()
            .or_else(|| {
                self.active[i]
                    .as_ref()
                    .filter(|_| unavailable & (1 << i) == 0)
            })
            .ok_or(InvalidData)?;
        let (src_t, src_m, src_x) = model.layers;
        let (allowed_t, allowed_m) = seq.reference_layers(t, m);
        if model.layout != seq.layout
            || src_x != x
            || allowed_t & (1 << src_t) == 0
            || allowed_m & (1 << src_m) == 0
        {
            return Err(InvalidData);
        }
        Ok(Some(model.data))
    }

    // Prefix changes take effect together after the complete frame.
    // Leading TUs following an OLK can use earlier models. Keep them
    // through the entire OLK TU but never select them for regular frames.
    pub fn commit(&mut self, kind: Option<ObuType>, strict: bool) {
        let unavailable = self.unavailable(kind, strict);
        if kind == Some(ObuType::OpenLoopKf) {
            self.open_tu = true;
            self.leading = unavailable;
        }
        let updated = self.updated_in_tu.get_or_insert(0);
        for (i, slot) in self.active.iter_mut().enumerate() {
            let bit = 1 << i;
            if let Some(model) = self.prefix[i].take() {
                let repeated = slot.as_ref() == Some(&model);
                if !repeated {
                    self.external &= !bit;
                }
                *slot = Some(model);
                *updated |= bit;
                if !kind.is_some_and(ObuType::leading) {
                    self.leading &= !bit;
                } else if !repeated {
                    self.leading |= bit;
                }
            } else if !self.open_tu && unavailable & bit != 0 {
                *slot = None;
                self.leading &= !bit;
            }
        }
    }

    pub fn discard_prefix(&mut self) {
        self.prefix.fill(None);
    }
}

/// §6.4.1 counts distinct embedded layer IDs across all OBUs in a CVS.
/// Until its first frame, a TU prefix might belong to a new CVS, even
/// when the sequence header is identical.
#[derive(Default, Clone, Copy)]
pub(crate) struct CodedLayers {
    active: u8,
    prefix: u8,
    highest_t: u8,
}

impl CodedLayers {
    pub fn discard_prefix(&mut self) {
        self.prefix = 0;
        self.highest_t = 0;
    }

    pub fn observe(&mut self, t: u8, m: u8) -> Result<(), crate::Rav2dError> {
        self.prefix |= 1u8
            .checked_shl(u32::from(m))
            .ok_or(crate::Rav2dError::InvalidData)?;
        self.highest_t = self.highest_t.max(t);
        Ok(())
    }

    pub fn activate(
        &mut self,
        seq: &SequenceHeader,
        closed: bool,
    ) -> Result<(), crate::Rav2dError> {
        // The sequence header always contributes M0 (§6.2.2), even if
        // only one nonzero ID ever carries frame data.
        let seen = self.prefix | 1 | if closed { 0 } else { self.active };
        if self.highest_t > seq.max_tlayer_id
            || seen.ilog2() > u32::from(seq.max_mlayer_id)
            || seen.count_ones() > 1 + u32::from(seq.seq_max_mlayer_cnt_minus_1)
        {
            return Err(crate::Rav2dError::InvalidData);
        }
        *self = Self {
            active: seen,
            ..Self::default()
        };
        Ok(())
    }
}

/// §§5.18.2, 7.4.4 and 7.21.5. Leading pictures can still see the old
/// reference map. The first regular picture in a later TU closes that window.
#[derive(Default, Clone, Copy)]
pub(crate) struct OpenKey {
    pub limit: i32,
    pub refreshed: u16,
    pub long_term_ids: u128,
}

impl OpenKey {
    pub fn survivors(self, refs: &[RefState; crate::headers::NUM_REF_FRAMES]) -> u16 {
        let mut keep = self.refreshed;
        for (i, slot) in refs.iter().enumerate() {
            if slot
                .p
                .frame_hdr
                .as_ref()
                .is_some_and(|h| h.ltr_id >= 0 && self.long_term_ids & (1 << h.ltr_id) != 0)
            {
                keep |= 1 << i;
            }
        }
        keep
    }
}

#[derive(Default)]
pub struct RefState {
    /// A restricted switch may invalidate order information while keeping pixels.
    pub restricted: bool,
    pub p: ThreadPicture,
    pub segmap: Option<Vec<u8>>,
    pub refmvs: Option<Vec<refmvs::TemporalBlock>>,
    pub ccsomap: Option<Vec<u8>>,
    pub refpoc: [i32; 7],
    /// Entropy CDF saved by the frame that wrote this slot (dav2d `c->cdf[i]`).
    /// `None` until a frame refreshes this slot. Cloned into the next frame's
    /// `in_cdf` when it selects this slot as `primary_ref_frame`.
    pub cdf: Option<Arc<CdfContext>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_task_type_values() {
        assert_eq!(TaskType::Init as u8, 0);
        assert_eq!(TaskType::FgApply as u8, 12);
    }

    #[test]
    fn test_pass_flags() {
        assert_eq!(PASS_ALL, 7);
        assert_eq!(
            Pass::Entropy as u8 | Pass::MvRes as u8 | Pass::Recon as u8,
            7
        );
    }

    #[test]
    fn test_coded_block_info_default() {
        let cbi = CodedBlockInfo::default();
        assert_eq!(cbi.eob, [0; 3]);
        assert_eq!(cbi.txtp, [0; 3]);
    }

    #[test]
    fn test_tile_bounds_default() {
        let tb = TileBounds::default();
        assert_eq!(tb.col_start, 0);
        assert_eq!(tb.row, 0);
    }

    #[test]
    fn test_thread_picture_default() {
        let tp = ThreadPicture::default();
        assert!(!tp.visible);
        assert!(!tp.showable);
    }

    #[test]
    fn test_ref_state_default() {
        let rs = RefState::default();
        assert!(rs.segmap.is_none());
        assert_eq!(rs.refpoc, [0; 7]);
    }

    #[test]
    fn test_bawp_params_default() {
        let bp = BawpParams::default();
        assert_eq!(bp.alpha, 0);
        assert_eq!(bp.beta, 0);
    }

    #[test]
    fn test_ns_wiener_bank_default() {
        let nwb = NsWienerBank::default();
        assert_eq!(nwb.bank_size[0], 0);
        assert_eq!(nwb.filter[0][0][0], 0);
    }
}
