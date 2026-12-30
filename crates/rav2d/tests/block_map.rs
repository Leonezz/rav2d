#![cfg(feature = "block-map")]

use rav2d::block_map::{
    AffinePlan, AffineSource, BlockMap, BlockMapError, BlockReference, CompoundBlend, FilterMode,
    Prediction, PreparedSample, SamplePlan, SampleTap, Translation, WarpKernel,
};
use rav2d::{Data, Decoder, Picture, Rav2dError, Settings};

const SAMPLE: &[u8] = include_bytes!("data/cov-420-128x128.obu");
const LIMIT: usize = 1 << 20;

fn decoder(data: &[u8], n_threads: u32, output_invisible_frames: bool) -> Decoder {
    let mut d = Decoder::open(&Settings {
        n_threads,
        output_invisible_frames,
        ..Settings::default()
    })
    .unwrap();
    d.send_data(Some(Data::wrap(data.to_vec()))).unwrap();
    d
}

fn next(d: &mut Decoder) -> BlockMap {
    let (pic, map) = d.get_picture_with_blocks(LIMIT).unwrap();
    let map = map.unwrap();
    assert_eq!(
        (map.coded_width, map.coded_height),
        (pic.p.w as u32, pic.p.h as u32)
    );
    assert!(map.retained_bytes() <= LIMIT);
    map
}

fn integer(plan: SamplePlan) -> SampleTap {
    assert_eq!(plan.phase(), [0, 0]);
    assert_eq!(plan.filter(), None);
    assert_eq!(plan.tap_count(), 1);
    let mut read = None;
    let value = plan.predict(|tap| {
        assert_eq!(tap.weights, [64, 64]);
        assert!(read.replace(tap).is_none());
        Some(205)
    });
    assert_eq!(value, Some(205));
    read.unwrap()
}

fn read_sample(pic: &Picture, plane: usize, x: u32, y: u32) -> Option<u16> {
    let (x, y) = (x as usize, y as usize);
    pic.plane_row_u16(plane, y)
        .and_then(|row| row.get(x).copied())
        .or_else(|| pic.plane_row_u8(plane, y)?.get(x).copied().map(u16::from))
}

fn same_pixels(a: &Picture, b: &Picture) {
    for plane in 0..3 {
        assert!(a.plane_rows_bytes(plane).eq(b.plane_rows_bytes(plane)));
    }
}

// Expected leaves from AVM 1.0.0's luma MB_MODE_INFO grid, inspected before
// update_frame_buffers clears the local-to-buffer reference mapping.
#[test]
fn native_leaves_and_ranked_references() {
    let mut d = decoder(SAMPLE, 1, true);
    let key = next(&mut d);
    assert_eq!((key.sb_size, key.blocks().len()), (64, 232));
    let first = key.at(31, 3).unwrap();
    assert_eq!((first.x, first.y, first.width, first.height), (0, 0, 32, 4));
    assert_eq!((first.q_index, first.intra_mode), (110, Some(2)));
    let ibc = key.at(32, 0).unwrap();
    assert_eq!(ibc.prediction, Prediction::IntraBlockCopy);
    assert_eq!(ibc.references, [None; 2]);
    assert_eq!(key.sample_at(0, 32, 0), None);
    assert!(std::ptr::eq(key.blocks(), key.clone().blocks()));

    let hidden = next(&mut d);
    let inter = hidden.at(40, 0).unwrap();
    assert_eq!((inter.inter_mode, inter.q_index), (Some(15), 131));
    assert_eq!(
        inter.references,
        [
            Some(BlockReference {
                ref_idx: 0,
                slot: 0,
                scaled: false,
                translation: Some(Translation {
                    dx_8: 424,
                    dy_8: 256
                }),
            }),
            None
        ]
    );
    let warp = hidden.at(64, 0).unwrap();
    assert_eq!(warp.prediction, Prediction::Warp);
    assert_eq!(warp.references[0].unwrap().translation, None);

    let compound = next(&mut d);
    let masked = compound.at(64, 0).unwrap();
    assert_eq!(masked.prediction, Prediction::Masked);
    assert_eq!(compound.compound_at(0, 64, 0), None);
    assert!(
        masked
            .references
            .iter()
            .all(|r| r.unwrap().translation.is_none())
    );
    let tip = next(&mut d);
    assert_eq!(tip.sample_at(0, 72, 120), None);
    let tip = tip.at(72, 120).unwrap();
    assert_eq!(tip.prediction, Prediction::Tip);
    assert_eq!(tip.references, [None; 2]);
    let ranked = next(&mut d);
    let skip = ranked.at(0, 0).unwrap();
    assert!(skip.skip_mode && !skip.skip_txfm);
    assert_eq!(
        skip.references.map(|r| r.map(|r| (r.ref_idx, r.slot))),
        [Some((0, 2)), Some((1, 1))]
    );
    let last = next(&mut d);
    assert_eq!(
        last.at(48, 0).unwrap().references[0].unwrap().translation,
        Some(Translation { dx_8: 0, dy_8: -32 })
    );
}

#[test]
fn segment_deltas_edge_padding_and_implied_refinement() {
    let mut d = decoder(include_bytes!("data/avmenc/avmenc-extseg.obu"), 1, true);
    let segmented = next(&mut d);
    let block = segmented.at(0, 0).unwrap();
    assert_eq!((block.segment_id, block.q_index), (4, 94));

    let mut d = decoder(include_bytes!("data/avmenc/avmenc-odd.obu"), 1, true);
    let edges = next(&mut d);
    let last = edges.at(65, 49).unwrap();
    assert_eq!((last.x, last.y, last.width, last.height), (64, 32, 8, 32));
    assert_eq!(edges.at(66, 49), None);
    assert_eq!(edges.at(65, 50), None);

    let mut d = decoder(include_bytes!("data/avmenc/avmenc-opfl2.obu"), 1, true);
    for _ in 0..3 {
        d.get_picture().unwrap();
    }
    let refined = next(&mut d);
    let block = refined.at(8, 16).unwrap();
    assert_eq!(refined.compound_at(0, 8, 16), None);
    assert_eq!(refined.compound_affine_at(0, 8, 16), None);
    assert_eq!(refined.mixed_affine_at(0, 8, 16), None);
    assert_eq!(
        (block.inter_mode, block.prediction),
        (Some(18), Prediction::Refined)
    );
    assert!(
        block
            .references
            .iter()
            .all(|r| r.unwrap().translation.is_none())
    );
}

#[test]
fn observation_and_budget_failures_preserve_pixels_and_cadence() {
    let mut baseline = decoder(SAMPLE, 1, true);
    let mut observed = decoder(SAMPLE, 1, true);
    // Fail both before allocating the index and partway through recording.
    for limit in [0, 5120, LIMIT, LIMIT, LIMIT, LIMIT] {
        let (pic, map) = observed.get_picture_with_blocks(limit).unwrap();
        same_pixels(&baseline.get_picture().unwrap(), &pic);
        if limit < LIMIT {
            assert_eq!(map.unwrap_err(), BlockMapError::BudgetExceeded);
        } else {
            assert!(map.unwrap().retained_bytes() <= limit);
        }
    }
    assert!(matches!(
        observed.get_picture_with_blocks(0),
        Err(Rav2dError::Again)
    ));
    assert!(matches!(baseline.get_picture(), Err(Rav2dError::Again)));
    observed.flush();
    observed.send_data(Some(Data::wrap(vec![1, 2, 3]))).unwrap();
    assert!(matches!(
        observed.get_picture_with_blocks(0),
        Err(Rav2dError::InvalidData)
    ));
    observed.flush();
    observed
        .send_data(Some(Data::wrap(SAMPLE.to_vec())))
        .unwrap();
    assert_eq!(next(&mut observed).blocks().len(), 232);
}

#[test]
fn parallel_copy_and_grain_match_single_thread() {
    for data in [
        include_bytes!("data/cov-multitile-416x240.obu").as_slice(),
        include_bytes!("data/hbd-10bit-128x128-grain.obu").as_slice(),
    ] {
        let mut single = decoder(data, 1, true);
        let mut parallel = decoder(data, 4, true);
        loop {
            let (a, ma) = match single.get_picture_with_blocks(LIMIT) {
                Ok(v) => v,
                Err(Rav2dError::Again) => break,
                Err(e) => panic!("{e:?}"),
            };
            let (b, mb) = parallel.get_picture_with_blocks(LIMIT).unwrap();
            same_pixels(&a, &b);
            let map = ma.unwrap();
            assert_eq!(map, mb.unwrap());
            if map.coded_width == 416 {
                assert_eq!(map.at(128, 0).unwrap().tile, 0);
                assert_eq!(map.at(256, 0).unwrap().tile, 1);
            }
        }
        assert!(matches!(parallel.get_picture(), Err(Rav2dError::Again)));
    }
}

#[test]
fn no_map_for_deferred_or_redisplayed_pictures() {
    let mut display = decoder(SAMPLE, 1, false);
    for poc in 0..6 {
        let (pic, map) = display.get_picture_with_blocks(LIMIT).unwrap();
        assert_eq!(pic.frame_hdr.as_ref().unwrap().frame_offset, poc);
        if matches!(poc, 2 | 5) {
            assert_eq!(map.unwrap_err(), BlockMapError::Unsupported);
        } else {
            assert!(map.is_ok());
        }
    }

    // First hidden key picture followed by a temporal delimiter and a regular
    // show-existing OBU for slot 0 with derive_sef_order_hint=1 (§5.9.2).
    let key = &include_bytes!("data/avmenc/avmenc-base.obu")[..781];
    let mut d = decoder(key, 1, true);
    let (origin, map) = d.get_picture_with_blocks(LIMIT).unwrap();
    assert!(map.is_ok());
    d.send_data(Some(Data::wrap(vec![1, 8, 2, 0x30, 0xc6])))
        .unwrap();
    let (replay, map) = d.get_picture_with_blocks(LIMIT).unwrap();
    same_pixels(&origin, &replay);
    assert_eq!(map.unwrap_err(), BlockMapError::Unsupported);
}

#[test]
fn inferred_bru_leaves_are_distinct_from_a_whole_frame_copy() {
    let mut partial = decoder(include_bytes!("data/bru-tiles-10bit.obu"), 1, true);
    let mut inactive = decoder(include_bytes!("data/bru-inactive-10bit.obu"), 1, true);
    let key = partial.get_picture().unwrap();
    assert_eq!(key.plane_row_u16(0, 0).unwrap()[32], 200);
    for _ in 0..2 {
        partial.get_picture().unwrap();
    }
    for _ in 0..3 {
        inactive.get_picture().unwrap();
    }
    let (output, map) = partial.get_picture_with_blocks(LIMIT).unwrap();
    let map = map.unwrap();
    let leaf = map.at(192, 0).unwrap();
    assert_eq!((leaf.prediction, leaf.tile), (Prediction::BruCopy, 1));
    assert_eq!(map.sample_at(0, 192, 0), None);
    assert_eq!(integer(map.sample_at(0, 32, 0).unwrap().1).at, (32, 0));
    assert_eq!(output.plane_row_u16(0, 0).unwrap()[32], 200);
    for (plane, value) in [(1, 312), (2, 424)] {
        let (owner, read) = map.sample_at(plane, 16, 0).unwrap();
        assert_eq!(Some(owner), map.at(32, 0));
        assert_eq!(integer(read).at, (16, 0));
        assert_eq!(key.plane_row_u16(plane, 0).unwrap()[16], value);
        assert_eq!(output.plane_row_u16(plane, 0).unwrap()[16], value);
        assert_eq!(map.sample_at(plane, 96, 0), None);
    }
    assert_eq!(
        leaf.references[0],
        Some(BlockReference {
            ref_idx: 2,
            slot: 1,
            scaled: false,
            translation: Some(Translation { dx_8: 0, dy_8: 0 }),
        })
    );
    for _ in 0..2 {
        let (_, map) = inactive.get_picture_with_blocks(LIMIT).unwrap();
        assert_eq!(map.unwrap_err(), BlockMapError::Unsupported);
    }
    assert_eq!(next(&mut inactive).blocks().len(), 6);
}

fn affine_sample(
    map: &BlockMap,
    reference: &Picture,
    output: &Picture,
    (plane, x, y): (usize, u32, u32),
    expected: u16,
) -> (AffinePlan, Vec<SampleTap>) {
    let (b, plan) = map.affine_at(plane, x, y).unwrap();
    assert_eq!(b.prediction, Prediction::Warp);
    assert!(b.skip_txfm && b.references[1].is_none());
    assert!(b.references[0].unwrap().translation.is_none());
    assert!(map.sample_at(plane, x, y).is_none());
    let mut taps = Vec::new();
    let got = plan.predict(|tap| {
        taps.push(tap);
        read_sample(reference, plane, tap.at.0, tap.at.1)
    });
    assert_eq!(got, Some(expected));
    assert_eq!(got, read_sample(output, plane, x, y));
    if matches!(plan.kernel(), WarpKernel::Affine8x8 { .. }) {
        assert_eq!(plan.tap_count(), 64);
    }
    assert_eq!(taps.len(), plan.tap_count());
    (plan, taps)
}

#[test]
fn local_affine_follows_the_selected_model_and_each_component_unit() {
    // Two 128x128 I420 frames from AVM 1.0.0. Rotate (x-64,y-64) by
    // frame*23/1024 radians, using luma coordinates, to get (u,v).
    // Plane p is round(128+35*sin(.224u+.135v+p)+25*cos(.133u-.192v+p)
    // +15*sin(.534u+.036v+p)+7*cos(.089u+.653v+p)).
    // avmenc --obu --passes=1 --threads=1 --limit=2 --cpu-used=5
    // --lag-in-frames=0 --kf-max-dist=99 --i420 --profile=0 --width=128
    // --height=128 --input-chroma-subsampling-x=1 --input-chroma-subsampling-y=1
    // --bit-depth=8 --input-bit-depth=8 --end-usage=q --qp=136 --sb-size=128
    // --min-partition-size=8 --max-partition-size=128. Disable tip, bawp,
    // deblocking, cdef, gdf, ccso, restoration, interintra-comp, opfl-refine,
    // refinemv and global-motion. Constants below are AVM output samples.
    let data = include_bytes!("data/local-warp.obu");
    let mut d = decoder(data, 1, true);
    let reference = d.get_picture().unwrap();
    let (output, map) = d.get_picture_with_blocks(LIMIT).unwrap();
    let map = map.unwrap();
    let (plan, taps) = affine_sample(&map, &reference, &output, (0, 0, 0), 139);
    assert_eq!(plan.source(), AffineSource::Local);
    assert_eq!(plan.matrix(), [89088, -80896, 65536, -1024, 1024, 65536]);
    assert_eq!(
        plan.kernel(),
        WarpKernel::Affine8x8 {
            shear: [0, -1024, 1024, 0]
        }
    );
    assert_eq!(plan.reference_extent(), [128, 128]);
    assert_eq!(
        taps[0],
        SampleTap {
            at: (0, 0),
            extended_from: Some((-2, -5)),
            weights: [-2, -1]
        }
    );
    // Horizontal phase changes row-by-row, even on the repeated edge.
    assert_eq!(taps[3].weights, [94, -1]);
    assert_eq!(taps[59].weights, [108, -2]);
    assert_eq!(plan.predict(|_| Some(256)), None);
    for (x, y, values) in [
        (0, 0, [139, 123, 108]),
        (63, 65, [148, 166, 167]),
        (64, 65, [162, 189, 165]),
        (127, 127, [87, 56, 70]),
    ] {
        for (plane, value) in values.into_iter().enumerate() {
            let sub = usize::from(plane != 0);
            let at = (plane, x >> sub, y >> sub);
            let (plan, taps) = affine_sample(&map, &reference, &output, at, value);
            assert_eq!(plan.unit_origin(), [at.1 & !7, at.2 & !7]);
            assert_eq!(plan.reference_extent(), [128 >> sub; 2]);
            if y == 65 {
                assert_eq!(
                    plan.kernel(),
                    WarpKernel::Affine8x8 {
                        shear: [0, -1536, 1536, 64]
                    }
                );
                assert_eq!(taps[0].weights, [0, 0]);
                assert_eq!(
                    plan.predict(|t| (!t.weights.contains(&0)).then_some(1)),
                    None
                );
            }
        }
    }
    assert!(!map.at(112, 0).unwrap().skip_txfm);
    assert!(map.affine_at(0, 112, 0).is_none());
    assert!(map.affine_at(1, 56, 0).is_none());
    assert!(map.affine_at(2, 64, 0).is_none());
    assert!(map.affine_at(3, 0, 0).is_none());

    // The budget must cover the sparse model table as well as the cells
    // and leaves. Failure must not affect pixels or the next decode.
    let mut d = decoder(data, 4, true);
    d.get_picture().unwrap();
    let limit = 32 * 32 * size_of::<u32>() + 16 * size_of::<rav2d::block_map::Block>() + 256;
    let (pic, err) = d.get_picture_with_blocks(limit).unwrap();
    same_pixels(&pic, &output);
    assert_eq!(err.unwrap_err(), BlockMapError::BudgetExceeded);
    d.flush();
    d.send_data(Some(Data::wrap(data.to_vec()))).unwrap();
    d.get_picture().unwrap();
    let (pic, again) = d.get_picture_with_blocks(map.retained_bytes()).unwrap();
    same_pixels(&pic, &output);
    assert_eq!(again.unwrap(), map);
}

#[test]
fn global_affine_respects_the_component_dispatch_and_high_bit_depth() {
    let mut d = decoder(include_bytes!("data/global-warp.obu"), 1, true);
    d.get_picture().unwrap();
    let reference = d.get_picture().unwrap();
    let (output, map) = d.get_picture_with_blocks(LIMIT).unwrap();
    let map = map.unwrap();
    assert_eq!(map.at(24, 80).unwrap().references[0].unwrap().slot, 1);
    let (plan, _) = affine_sample(&map, &reference, &output, (0, 24, 80), 162);
    assert_eq!(plan.source(), AffineSource::Global);
    assert_eq!(
        plan.kernel(),
        WarpKernel::Affine8x8 {
            shear: [0, -1856, 1856, 64]
        }
    );
    // An 8x32 luma block takes the affine path. Its 4x16 chroma planes
    // take the extended path. The neighbouring 32x64 block uses both.
    for (plane, value) in [(1, 152), (2, 114)] {
        let (chroma, taps) = affine_sample(&map, &reference, &output, (plane, 12, 40), value);
        assert_eq!(chroma.matrix(), plan.matrix());
        assert_eq!(chroma.unit_origin(), [12, 40]);
        assert_eq!(
            chroma.kernel(),
            WarpKernel::Extended4x4 {
                phase_64: [56, 25],
                bounds: [[8, 19], [36, 51]],
                step_1024: [1024; 2]
            }
        );
        assert_eq!(taps.len(), 64);
        assert_eq!(taps[0].at, (8, 36));
    }
    for (at, value) in [((0, 32, 64), 162), ((1, 16, 32), 151), ((2, 16, 32), 128)] {
        let (other, _) = affine_sample(&map, &reference, &output, at, value);
        assert_eq!(other.matrix(), plan.matrix());
    }
    assert!(map.at(0, 8).unwrap().references[1].is_some());
    assert!(map.affine_at(0, 0, 8).is_none());

    let mut d = decoder(include_bytes!("data/global-warp-derived-444.obu"), 1, true);
    let reference = d.get_picture().unwrap();
    let (output, map) = d.get_picture_with_blocks(LIMIT).unwrap();
    let map = map.unwrap();
    for (plane, value) in [341, 535, 720].into_iter().enumerate() {
        let (plan, _) = affine_sample(&map, &reference, &output, (plane, 64, 64), value);
        assert_eq!(plan.reference_extent(), [192; 2]);
        assert_eq!(plan.predict(|_| Some(1024)), None);
    }
}

#[test]
fn compound_warp_keeps_two_actual_kernels_and_one_final_rounding() {
    let data = include_bytes!("data/global-warp.obu");
    let mut d = decoder(data, 1, true);
    let references = [d.get_picture().unwrap(), d.get_picture().unwrap()];
    let (output, m) = d.get_picture_with_blocks(LIMIT).unwrap();
    let map = m.unwrap();
    let prepare = |plane, x, y| {
        let (leaf, plans) = map.compound_affine_at(plane, x, y).unwrap();
        assert!(leaf.skip_txfm && leaf.prediction == Prediction::Warp);
        assert!(map.affine_at(plane, x, y).is_none());
        assert!(map.compound_at(plane, x, y).is_none());
        assert_ne!(plans[0].matrix(), plans[1].matrix());
        [0, 1].map(|i| {
            let r = leaf.references[i].unwrap();
            assert_eq!((r.ref_idx, r.slot), (i as u8, i as u8));
            assert!(r.translation.is_none() && !r.scaled);
            let p = plans[i];
            assert_eq!(p.source(), AffineSource::Global);
            assert_eq!(p.current_size(), p.reference_size());
            assert_eq!(p.ref_list(), Some(i as u8));
            assert_eq!(p.predict(|_| unreachable!()), None);
            assert_eq!(p.prepare(|_| Some(256)), None);
            assert_eq!(p.prepare(|_| None), None);
            assert_eq!(
                matches!(p.kernel(), WarpKernel::Affine8x8 { .. }),
                plane == 0
            );
            let mut calls = 0;
            let prepared = p
                .prepare(|t| {
                    calls += 1;
                    read_sample(&references[i], plane, t.at.0, t.at.1)
                })
                .unwrap();
            assert_eq!(calls, p.tap_count());
            assert_eq!(prepared.fractional_bits(), 4);
            prepared
        })
    };
    // AVM v1.0.0 output and the two MC intermediate buffers in list order.
    // At Y(40,16) rounding each input separately gives 210 instead of 209.
    for (pl, x, y, q4, value) in [
        (0, 0, 8, [2948, 2915], 183),
        (1, 0, 4, [1908, 1896], 119),
        (2, 0, 4, [1056, 1083], 67),
        (0, 40, 16, [3331, 3370], 209),
        (1, 0, 8, [2184, 2144], 135),
    ] {
        let inputs = prepare(pl, x, y);
        assert_eq!(inputs.map(|p| p.interpolated()), q4);
        let [a, b] = inputs;
        let blended = a.combine(b).unwrap();
        assert_eq!(blended.inputs, [CompoundBlend::EqualAverage; 2]);
        assert_eq!(blended.value, value);
        assert_eq!(Some(value), read_sample(&output, pl, x, y));
        assert_eq!(b.combine(a), None);
    }
    assert_eq!(prepare(1, 0, 4)[0].combine(prepare(2, 0, 4)[1]), None);
    assert_eq!(prepare(1, 0, 4)[0].combine(prepare(1, 0, 8)[1]), None);
    let (_, [chroma, _]) = map.compound_affine_at(1, 0, 4).unwrap();
    assert_eq!(
        chroma.prepare(|t| (!t.weights.contains(&0)).then_some(100)),
        None,
        "even a zero-weight read must resolve"
    );
    let (_, single) = map.affine_at(0, 24, 80).unwrap();
    assert_eq!(single.prepare(|_| unreachable!()), None);
    assert_eq!(map.compound_affine_at(0, 24, 80), None);
    assert_eq!(map.compound_affine_at(3, 0, 8), None);
    assert_eq!(map.compound_affine_at(0, 144, 8), None);

    // Budget both sparse entries of a pair, never a half-usable map.
    let replay = |limit| {
        let mut d = decoder(data, 1, true);
        d.get_picture().unwrap();
        d.get_picture().unwrap();
        d.get_picture_with_blocks(limit).unwrap()
    };
    let cells = 36 * 36 * size_of::<u32>();
    let leaves = std::mem::size_of_val(map.blocks());
    let (pic, unavailable) = replay(cells + leaves + 256);
    same_pixels(&pic, &output);
    assert_eq!(unavailable, Err(BlockMapError::BudgetExceeded));
    let (pic, again) = replay(map.retained_bytes());
    same_pixels(&pic, &output);
    assert_eq!(again.unwrap(), map);
}

#[test]
fn compound_local_warp_uses_both_fitted_models_only_where_observed() {
    // AVM 1.0.0, five rotating 64x64 I420 frames, QP 96. The hidden
    // frame with hint 2 takes local models from references 0 and 4.
    let data = include_bytes!("data/local-compound-warp.obu");
    let mut d = decoder(data, 1, true);
    let refs = [d.get_picture().unwrap(), d.get_picture().unwrap()];
    let (output, map) = d.get_picture_with_blocks(LIMIT).unwrap();
    assert_eq!(
        refs.each_ref()
            .map(|p| p.frame_hdr.as_ref().unwrap().frame_offset),
        [0, 4]
    );
    assert_eq!(output.frame_hdr.as_ref().unwrap().frame_offset, 2);
    let map = map.unwrap();
    // AVM output and the two list-ordered MC buffers before averaging.
    // At Y(33,0), separately rounding both predictions would give 175.
    for (plane, x, q4, value) in [
        (0, 32, [2647, 2836], 171),
        (0, 33, [2667, 2911], 174),
        (1, 16, [1436, 1406], 89),
        (2, 16, [2511, 2321], 151),
    ] {
        let (leaf, plans) = map.compound_affine_at(plane, x, 0).unwrap();
        assert_eq!(
            plans.map(|p| p.matrix()),
            [
                [100800, -74880, 65088, -2688, 3008, 64960],
                [-95808, 78848, 65856, 2688, -3008, 65984],
            ]
        );
        assert!(map.affine_at(plane, x, 0).is_none());
        assert!(map.mixed_affine_at(plane, x, 0).is_none());
        let [a, b] = [0, 1].map(|i| {
            let r = leaf.references[i].unwrap();
            assert_eq!((r.ref_idx, r.slot), (i as u8, i as u8));
            assert!(r.translation.is_none());
            let plan = plans[i];
            assert_eq!(plan.ref_list(), Some(i as u8));
            assert_eq!(plan.source(), AffineSource::Local);
            let prepared = plan
                .prepare(|t| read_sample(&refs[i], plane, t.at.0, t.at.1))
                .unwrap();
            assert_eq!(prepared.interpolated(), q4[i]);
            prepared
        });
        assert_eq!(a.combine(b).unwrap().value, value);
        assert_eq!(read_sample(&output, plane, x, 0), Some(value));
        assert_eq!(b.combine(a), None);
    }
    // The adjacent NEW_NEWMV blocks use plain translation on the left
    // and a local warp with a coded residual on the right.
    let residual = map.at(48, 0).unwrap();
    assert_eq!(residual.prediction, Prediction::Warp);
    assert!(!residual.skip_txfm);
    assert!(map.compound_at(0, 16, 0).is_some());
    for plane in 0..3 {
        let shift = usize::from(plane != 0);
        assert_eq!(map.compound_affine_at(plane, 16 >> shift, 0), None);
        assert_eq!(map.compound_affine_at(plane, 48 >> shift, 0), None);
    }
}

// Both AVM clips use mask 38, sign 1. Each tuple lists the component
// position, native MC inputs in list order, first weight and AVM sample.
type WedgePoint = (usize, u32, u32, [i32; 2], u8, u16);

fn check_wedge_blend([a, b]: [PreparedSample; 2], first: u8, value: u16) {
    assert_eq!(b.combine(a), None);
    let sample = a.combine(b).unwrap();
    assert_eq!(
        sample.inputs,
        [first, 64 - first].map(|weight| CompoundBlend::WedgeMask {
            weight,
            index: 38,
            inverted: true,
        })
    );
    assert_eq!(sample.value, value);
}

fn check_warp_wedge(data: &[u8], source: AffineSource, cases: &[WedgePoint]) -> BlockMap {
    let mut d = decoder(data, 1, true);
    let refs = [d.get_picture().unwrap(), d.get_picture().unwrap()];
    let (pic, map) = d.get_picture_with_blocks(LIMIT).unwrap();
    let map = map.unwrap();
    assert_eq!(pic.frame_hdr.as_ref().unwrap().frame_offset, 2);
    for &(pl, x, y, q4, first, value) in cases {
        let (block, plans) = map.compound_affine_at(pl, x, y).unwrap();
        assert_eq!(block.prediction, Prediction::Warp);
        assert!(map.compound_at(pl, x, y).is_none());
        assert!(map.mixed_affine_at(pl, x, y).is_none());
        let [a, b] = [0, 1].map(|i| {
            let p = plans[i];
            assert_eq!(p.ref_list(), Some(i as u8));
            assert_eq!(p.source(), source);
            // Even a zero-weight input was loaded.
            assert!(p.prepare(|_| None).is_none());
            let input = p
                .prepare(|t| read_sample(&refs[i], pl, t.at.0, t.at.1))
                .unwrap();
            assert_eq!(input.interpolated(), q4[i]);
            input
        });
        check_wedge_blend([a, b], first, value);
        assert_eq!(read_sample(&pic, pl, x, y), Some(value));
    }
    map
}

#[test]
fn compound_local_wedge_uses_component_mask_and_both_unrounded_predictions() {
    // AVM 1.0.0 rotating I420, 64x64, QP 154. The lower right 32x32
    // uses NEW_NEWMV and two fitted local models.
    // At Y(41,32), rounding the inputs separately would give 155.
    let cases = [
        (0, 32, 32, [2765, 2440], 0, 153),
        (0, 41, 32, [2467, 2472], 4, 154),
        (0, 47, 32, [1808, 2134], 64, 113),
        (1, 22, 16, [2075, 2177], 46, 131),
        (2, 22, 20, [1435, 1354], 46, 88),
    ];
    let map = check_warp_wedge(
        include_bytes!("data/local-compound-wedge.obu"),
        AffineSource::Local,
        &cases,
    );
    assert!(map.compound_affine_at(0, 31, 32).is_none());
}

#[test]
fn compound_global_wedge_requires_two_warps_and_no_residual() {
    // AVM 1.0.0 rotating I420, 128x128, QP 140. At Y(75,96),
    // rounding both global predictors first would give 118.
    let cases = [
        (0, 64, 96, [2052, 1931], 0, 121),
        (0, 75, 96, [1913, 1858], 24, 117),
        (0, 79, 96, [1959, 1996], 64, 122),
        (1, 36, 49, [1700, 1951], 2, 121),
        (2, 36, 49, [1580, 1835], 2, 114),
    ];
    let map = check_warp_wedge(
        include_bytes!("data/global-compound-wedge.obu"),
        AffineSource::Global,
        &cases,
    );
    // The top left 16x64 also uses GLOBAL_GLOBALMV with two
    // actual warps and a wedge, but has a coded residual.
    let residual = map.at(0, 0).unwrap();
    assert_eq!(residual.prediction, Prediction::Warp);
    assert!(!residual.skip_txfm && residual.references[1].is_some());
    for pl in 0..3 {
        assert!(map.compound_affine_at(pl, 0, 0).is_none());
    }
}

#[test]
fn affine_difference_masks_require_the_observed_luma_pair() {
    // AVM 1.0.0, rotating I420. Reuse the byte-identical prefixes of the
    // wedge vectors. The new tails end at the third picture (order hint 2).
    let local = [
        &include_bytes!("data/local-compound-wedge.obu")[..299],
        include_bytes!("data/local-compound-difference-tail.obu"),
    ]
    .concat();
    let global = [
        &include_bytes!("data/global-compound-wedge.obu")[..4629],
        include_bytes!("data/global-compound-difference-tail.obu"),
    ]
    .concat();
    // As in mixed_global_wedge, replace one of [73,108) and [108,143)
    // by is_global=0 in record 6. The original 133 tile bytes do not change.
    let mixed = |tail: [u8; 5]| {
        let mut data = global.clone();
        let start = 4629;
        assert_eq!(&data[start..start + 2], &[0x95, 1]);
        data[start] = 0x91;
        data.splice(start + 9..start + 18, tail);
        data
    };
    // Cb, source-order Q4, four luma weights after inversion, AVM value.
    // The first mask rounds 25.5 to 26. Inverting after rounding gives 25.
    let mut previous = None;
    for (data, translation, x, y, q4, mask, value) in [
        (&local, None, 0, 17, [1760, 1758], [26, 26, 25, 25], 110),
        (&global, None, 17, 16, [2439, 2320], [38, 38, 38, 39], 149),
        (
            &mixed([0xb3, 0xf6, 0x5d, 0x5e, 0xd0]),
            Some(0),
            17,
            16,
            [2144, 2320],
            [39, 39, 39, 38],
            138,
        ),
        (
            &mixed([0xe7, 0xec, 0xfb, 0x9d, 0x70]),
            Some(1),
            17,
            16,
            [2439, 2272],
            [39, 38, 39, 38],
            148,
        ),
    ] {
        let mut d = decoder(data, 1, true);
        let refs = [d.get_picture().unwrap(), d.get_picture().unwrap()];
        let (pic, map) = d.get_picture_with_blocks(LIMIT).unwrap();
        let map = map.unwrap();
        let prepare = |pl, x, y| {
            let pictures = &refs;
            let read =
                |i: usize| move |tap: SampleTap| read_sample(&pictures[i], pl, tap.at.0, tap.at.1);
            if let Some(i) = translation {
                let (_, t, w) = map.mixed_affine_at(pl, x, y).unwrap();
                assert_eq!(t.ref_list(), Some(i as u8));
                assert_eq!(w.ref_list(), Some(1 - i as u8));
                assert!(t.mask_luma_points().eq(w.mask_luma_points()));
                let inputs = [0, 1].map(|j| {
                    if i == j {
                        t.prepare(read(j))
                    } else {
                        w.prepare(read(j))
                    }
                    .unwrap()
                });
                (w.mask_luma_points(), inputs)
            } else {
                let (_, plans) = map.compound_affine_at(pl, x, y).unwrap();
                assert!(plans[0].mask_luma_points().eq(plans[1].mask_luma_points()));
                (
                    plans[0].mask_luma_points(),
                    [0, 1].map(|i| plans[i].prepare(read(i)).unwrap()),
                )
            }
        };
        let (points, [a, b]) = prepare(1, x, y);
        let inverted = mask[0] < 32;
        let weights = |first| {
            [first, 64 - first].map(|weight| CompoundBlend::DifferenceMask { weight, inverted })
        };
        let positions = [
            (2 * x, 2 * y),
            (2 * x + 1, 2 * y),
            (2 * x, 2 * y + 1),
            (2 * x + 1, 2 * y + 1),
        ];
        assert!(points.eq(positions));
        let pairs = positions.map(|(u, v)| {
            let (more, pair) = prepare(0, u, v);
            assert_eq!(more.len(), 0);
            pair
        });
        for ([l, r], first) in pairs.into_iter().zip(mask) {
            let result = l.combine(r).unwrap();
            assert_eq!(result.inputs, weights(first));
        }
        assert_eq!([a.interpolated(), b.interpolated()], q4);
        assert!(a.combine(b).is_none());
        assert!(a.combine_with_luma(b, &pairs[1..]).is_none());
        let result = a.combine_with_luma(b, &pairs).unwrap();
        assert_eq!(result.value, value);
        assert_eq!(result.inputs, weights((mask.iter().sum::<u8>() + 2) / 4));
        assert_eq!(read_sample(&pic, 1, x, y), Some(value));
        if !inverted {
            // Same slots, sign, depth and coordinates, different dispatch.
            if let Some(wrong) = previous.replace(pairs) {
                assert!(a.combine_with_luma(b, &wrong).is_none());
            }
        }
    }
}

#[test]
fn mixed_global_wedge_preserves_order_and_rejects_residuals() {
    // In record 6 replace GM bits [73,108) or [108,143) by is_global=0,
    // including the length field in the coordinates. The tile starts at
    // bit 112 instead of 144. Both variants retain all 286 tile bytes.
    let mut first_order = None;
    for (t, tail, cases) in [
        (
            0,
            [0xb3, 0xf6, 0xdd, 0x9e, 0xe0],
            [
                (0, 64, 96, [2096, 1931], 0, 121),
                (0, 73, 96, [1840, 1931], 4, 120),
                (1, 36, 49, [1824, 1951], 2, 122),
                (2, 36, 49, [1904, 1835], 2, 115),
            ],
        ),
        (
            1,
            [0xe1, 0xeb, 0xfa, 0xdd, 0x50],
            [
                (0, 64, 96, [2052, 1696], 0, 106),
                (0, 78, 96, [1887, 2016], 60, 118),
                (1, 36, 49, [1700, 2160], 2, 134),
                (2, 36, 49, [1580, 1952], 2, 121),
            ],
        ),
    ] {
        let mut data = include_bytes!("data/global-compound-wedge.obu").to_vec();
        let start = 4629;
        assert_eq!(&data[start..start + 2], &[0xae, 2]);
        data[start] = 0xaa;
        data.splice(start + 9..start + 18, tail);
        let mut d = decoder(&data, 1, true);
        let refs = [d.get_picture().unwrap(), d.get_picture().unwrap()];
        let (pic, map) = d.get_picture_with_blocks(LIMIT).unwrap();
        let map = map.unwrap();
        for (pl, x, y, q4, first, value) in cases {
            let (block, trans, warp) = map.mixed_affine_at(pl, x, y).unwrap();
            assert_eq!(block.prediction, Prediction::Warp);
            assert_eq!(map.compound_affine_at(pl, x, y), None);
            assert_eq!(map.compound_at(pl, x, y), None);
            assert_eq!(trans.ref_list(), Some(t as u8));
            assert_eq!(warp.ref_list(), Some(1 - t as u8));
            assert_eq!(warp.source(), AffineSource::Global);
            assert_eq!(trans.prepare(|_| None), None);
            assert_eq!(warp.prepare(|_| None), None);
            let pair = [0, 1].map(|i| {
                let read = |tap: SampleTap| read_sample(&refs[i], pl, tap.at.0, tap.at.1);
                if i == t {
                    trans.prepare(read)
                } else {
                    warp.prepare(read)
                }
                .unwrap()
            });
            assert_eq!(pair.map(|p| p.interpolated()), q4);
            check_wedge_blend(pair, first, value);
            assert_eq!(read_sample(&pic, pl, x, y), Some(value));
            if pl == 0 && x == 64 {
                // Same slots and mask, but opposite dispatch.
                if let Some(a) = first_order.replace(pair[0]) {
                    assert_eq!(a.combine(pair[1]), None);
                }
            }
        }
        assert!(!map.at(0, 0).unwrap().skip_txfm);
        for pl in 0..3 {
            assert_eq!(map.mixed_affine_at(pl, 0, 0), None);
        }
    }
}

#[test]
fn compound_warp_preserves_aliases_and_rejects_residuals() {
    let mut d = decoder(include_bytes!("data/global-warp-derived-444.obu"), 1, true);
    let reference = d.get_picture().unwrap();
    let (pic, map) = d.get_picture_with_blocks(LIMIT).unwrap();
    let map = map.unwrap();
    let residual = map.at(0, 0).unwrap();
    assert_eq!(residual.prediction, Prediction::Warp);
    assert!(!residual.skip_txfm && residual.references[1].is_some());
    for (pl, (q4, expected)) in [(7900, 494), (9065, 567), (9737, 609)]
        .into_iter()
        .enumerate()
    {
        assert_eq!(map.compound_affine_at(pl, 0, 0), None);
        assert_eq!(map.mixed_affine_at(pl, 0, 0), None);
        assert_eq!(map.mixed_affine_at(pl, 0, 8), None);
        let (leaf, plans) = map.compound_affine_at(pl, 0, 8).unwrap();
        assert_eq!(leaf.references[0], leaf.references[1]);
        assert_eq!(plans[0].matrix(), plans[1].matrix());
        let [a, b] = plans.map(|p| {
            p.prepare(|t| read_sample(&reference, pl, t.at.0, t.at.1))
                .unwrap()
        });
        assert_eq!([a, b].map(|input| input.interpolated()), [q4; 2]);
        assert_eq!(a.combine(b).unwrap().value, expected);
        assert_eq!(Some(expected), read_sample(&pic, pl, 0, 8));
    }
}

#[test]
fn mixed_global_predictions_follow_dispatch_in_either_list_order() {
    // In frame 2 replace one 18-bit GM record by is_global = 0. Repack
    // the zero alignment and OBU length, keeping every tile byte intact.
    let decode = |tail: [u8; 3]| {
        let mut data = include_bytes!("data/global-warp.obu").to_vec();
        let start = data.len() - 238;
        assert_eq!(&data[start + 9..start + 14], &[0xc4, 4, 0x30, 1, 0]);
        data[start] = 234;
        data.splice(start + 9..start + 14, tail);
        let mut d = decoder(&data, 1, true);
        let refs = [d.get_picture().unwrap(), d.get_picture().unwrap()];
        let (output, m) = d.get_picture_with_blocks(LIMIT).unwrap();
        (refs, output, m.unwrap())
    };
    // MC inputs in list order and AVM v1.0.0 reconstruction.
    for (t, tail, q4, values) in [
        (
            0,
            [0x60, 2, 0],
            [[1904, 2915], [2288, 1896], [2496, 1083]],
            [151, 131, 112],
        ),
        (
            1,
            [0xc4, 4, 0],
            [[2948, 2608], [1908, 2304], [1056, 1856]],
            [174, 132, 91],
        ),
    ] {
        let (refs, output, map) = decode(tail);
        let prepare = |pl, x, y| {
            let (leaf, trans, warp) = map.mixed_affine_at(pl, x, y).unwrap();
            assert_eq!(leaf.prediction, Prediction::Warp);
            assert!(map.affine_at(pl, x, y).is_none() && map.sample_at(pl, x, y).is_none());
            assert!(
                map.compound_at(pl, x, y).is_none() && map.compound_affine_at(pl, x, y).is_none()
            );
            let legs = leaf.references.map(Option::unwrap);
            assert_eq!(legs.map(|r| (r.ref_idx, r.slot)), [(0, 0), (1, 1)]);
            assert_eq!(trans.ref_list(), Some(t as u8));
            assert_eq!(warp.ref_list(), Some(1 - t as u8));
            assert_eq!(legs[t].translation, Some(Translation { dx_8: 0, dy_8: 0 }));
            assert!(legs[1 - t].translation.is_none());
            assert_eq!(warp.source(), AffineSource::Global);
            assert_eq!(
                matches!(warp.kernel(), WarpKernel::Affine8x8 { .. }),
                pl == 0
            );
            assert_eq!(trans.predict(|_| unreachable!()), None);
            assert_eq!(warp.predict(|_| unreachable!()), None);
            assert_eq!(trans.prepare(|_| None), None);
            assert_eq!(warp.prepare(|_| None), None);
            [0, 1].map(|i| {
                let read = |tap: SampleTap| read_sample(&refs[i], pl, tap.at.0, tap.at.1);
                if i == t {
                    trans.prepare(read)
                } else {
                    warp.prepare(read)
                }
                .unwrap()
            })
        };
        for (pl, y) in [(0, 8), (1, 4), (2, 4)] {
            let pair = prepare(pl, 0, y);
            assert_eq!(pair.map(|p| p.interpolated()), q4[pl]);
            let [a, b] = pair;
            let blend = a.combine(b).unwrap();
            assert_eq!(blend.inputs, [CompoundBlend::EqualAverage; 2]);
            assert_eq!(blend.value, values[pl]);
            assert_eq!(Some(blend.value), read_sample(&output, pl, 0, y));
            assert_eq!(b.combine(a), None);
        }
        assert_eq!(prepare(1, 0, 4)[0].combine(prepare(2, 0, 4)[1]), None);
        assert_eq!(prepare(0, 0, 8)[0].combine(prepare(0, 1, 8)[1]), None);
        if t == 0 {
            // Same slots, grid and address, different signalled translation
            // term of the second reference's global matrix.
            let (_, _, other) = decode([0x60, 2, 0x20]);
            let (_, _, warp) = other.mixed_affine_at(0, 0, 8).unwrap();
            let second = warp
                .prepare(|t| read_sample(&refs[1], 0, t.at.0, t.at.1))
                .unwrap();
            assert_eq!(second.interpolated(), 2949);
            assert_eq!(prepare(0, 0, 8)[0].combine(second), None);
        }
    }
}

#[test]
fn scaled_extended_warp_uses_the_reference_grid_and_carries_the_integer_phase() {
    let data = include_bytes!("data/global-warp-scaled.obu");
    let mut d = decoder(data, 1, true);
    let reference = d.get_picture().unwrap();
    let (output, map) = d.get_picture_with_blocks(LIMIT).unwrap();
    let map = map.unwrap();
    assert!(map.at(64, 16).unwrap().references[0].unwrap().scaled);
    // AVM 1.0.0, 128x128 -> 144x144. Both components select the 4x4
    // kernel despite the 16x16 luma block and valid shear parameters.
    for (at, value, phase_64, bounds) in [
        ((0, 64, 16), 110, [63, 57], [[54, 69], [10, 25]]),
        ((1, 32, 8), 124, [63, 62], [[25, 40], [3, 18]]),
        ((2, 32, 8), 141, [63, 62], [[25, 40], [3, 18]]),
        ((0, 72, 24), 64, [0, 14], [[61, 76], [18, 32]]),
    ] {
        let (plan, taps) = affine_sample(&map, &reference, &output, at, value);
        assert_eq!(plan.source(), AffineSource::Global);
        assert_eq!(plan.unit_origin(), [at.1, at.2]);
        assert_eq!(plan.current_size(), [144; 2]);
        assert_eq!(plan.reference_size(), [128; 2]);
        assert_eq!(
            plan.reference_extent(),
            [if at.0 == 0 { 128 } else { 64 }; 2]
        );
        assert_eq!(
            plan.kernel(),
            WarpKernel::Extended4x4 {
                phase_64,
                bounds,
                step_1024: [910; 2]
            }
        );
        if phase_64[0] == 0 {
            assert_eq!(taps.len(), 8);
            for (row, tap) in taps.iter().enumerate() {
                assert_eq!(tap.at, (65, 18 + row as u32));
                assert_eq!(tap.weights[0], 128);
            }
        } else {
            assert_eq!(taps.len(), 64);
        }
        assert_eq!(plan.predict(|_| Some(256)), None);
        assert_eq!(
            plan.predict(|t| (!t.weights.contains(&0)).then_some(0)),
            None
        );
    }
    for (plane, x, y) in [(3, 0, 0), (0, u32::MAX, 0), (1, 0, u32::MAX), (2, 72, 8)] {
        assert!(map.affine_at(plane, x, y).is_none());
    }
    let mut d = decoder(data, 4, true);
    d.get_picture().unwrap();
    let (pic, again) = d.get_picture_with_blocks(map.retained_bytes()).unwrap();
    same_pixels(&pic, &output);
    assert_eq!(again.unwrap(), map);
}

#[test]
fn scaled_reference_keeps_the_native_motion_vector() {
    let mut d = decoder(include_bytes!("data/resize-10bit-superres.obu"), 1, true);
    let key = next(&mut d);
    assert_eq!(key.coded_width, 128);
    let resized = next(&mut d);
    assert_eq!(resized.coded_width, 64);
    let reference = resized.at(0, 0).unwrap().references[0].unwrap();
    assert!(reference.scaled);
    // Scaling alone is supported. This leaf also has a coded residual.
    assert!(!resized.at(0, 0).unwrap().skip_txfm);
    assert_eq!(resized.sample_at(0, 0, 0), None);
    assert_eq!(resized.sample_at(1, 0, 0), None);
    assert_eq!(
        reference.translation,
        Some(Translation { dx_8: 0, dy_8: 0 })
    );
}

#[test]
fn scaled_grid_uses_the_original_block_start_and_the_padded_reference() {
    // AVM 1.0.0. Two 64x56 I420 frames, 10-bit little endian. For plane
    // p = 0..2, frame f = 0..1 and plane coordinates (j,i), use
    // x = max(0,j-f), y = min(plane_height-1,i+f), Euclidean remainder,
    // 4*(153 - abs((5*x+4*y+13*p)%80-40) - abs((3*x-7*y+11*p)%40-20)).
    // avmenc --obu --passes=1 --threads=1 --limit=2 --cpu-used=5
    // --lag-in-frames=0 --kf-max-dist=99 --test-decode=fatal --i420
    // --profile=0 --width=64 --height=56 --input-chroma-subsampling-x=1
    // --input-chroma-subsampling-y=1 --bit-depth=10 --input-bit-depth=10
    // --end-usage=q --qp=152 --resize-mode=1 --resize-kf-denominator=12
    // --resize-denominator=8 and --enable-<tool>=0 for warped-motion,
    // warp-extend, warp-delta, warp-causal, six-param-warp-delta, opfl-refine,
    // refinemv, tip, bawp, global-motion, deblocking, cdef, gdf, ccso, restoration.
    // avmdec --rawvideo --skip-film-grain --output-bit-depth=10, SHA-256
    // 9015c35361db4f918911b61b5135443ba963d7abef49ca243ae743d019da1cc8.
    let data = include_bytes!("data/scaled-grid-10.obu");
    let mut d = decoder(data, 1, true);
    let source = d.get_picture_with_blocks(LIMIT).unwrap().0;
    let (output, map) = d.get_picture_with_blocks(LIMIT).unwrap();
    let map = map.unwrap();
    assert!(map.retained_bytes() <= LIMIT);
    let mut threaded = decoder(data, 4, true);
    next(&mut threaded);
    assert_eq!(next(&mut threaded), map);
    for (plane, x, y, start, phase, count, expected) in [
        (0, 0, 0, [-996, 535], [0, 8], 8, 418),
        (0, 16, 2, [10184, 704], [15, 0], 64, 472),
        (0, 28, 2, [10184, 704], [0, 0], 8, 490),
        (0, 32, 20, [20848, 704], [5, 14], 64, 447),
        (1, 0, 0, [-566, 197], [7, 3], 64, 470),
        (2, 0, 0, [-566, 197], [7, 3], 64, 561),
    ] {
        let (block, plan) = map.sample_at(plane, x, y).unwrap();
        assert!(block.references[0].unwrap().scaled);
        assert_eq!(plan.ref_list(), None);
        assert!(map.compound_at(plane, x, y).is_none());
        let grid = plan.scaled_grid().unwrap();
        assert_eq!(grid.reference_size, [43, 37]);
        assert_eq!(grid.current_size, [64, 56]);
        assert_eq!(grid.start_1024, start);
        assert_eq!(grid.step_1024, [688, 677]);
        assert_eq!(plan.phase(), phase);
        assert_eq!(plan.tap_count(), count);
        assert_eq!(
            plan.reference_extent(),
            if plane == 0 { [48, 40] } else { [24, 20] }
        );
        let mut taps = Vec::new();
        let actual = plan.predict(|tap| {
            taps.push(tap);
            source
                .plane_row_u16(plane, tap.at.1 as usize)?
                .get(tap.at.0 as usize)
                .copied()
        });
        assert_eq!(actual, Some(expected));
        assert_eq!(
            output.plane_row_u16(plane, y as usize).unwrap()[x as usize],
            expected
        );
        assert_eq!(taps.len(), count);
        if phase == [0, 0] {
            assert_eq!(taps[0].extended_from, Some((18, -1)));
            assert_eq!(taps[3].weights, [64, 64]);
            assert_eq!(taps.iter().filter(|t| t.weights.contains(&0)).count(), 7);
        }
    }
    // Some reads address the padded grid beyond the 43x37 available
    // samples. A caller providing only the visible plane must fail closed.
    let (_, edge) = map.sample_at(0, 63, 55).unwrap();
    assert_eq!(
        edge.predict(|tap| source
            .plane_row_u16(0, tap.at.1 as usize)?
            .get(tap.at.0 as usize)
            .copied()),
        None
    );
}

#[test]
fn split_prediction_preserves_the_scaled_origin_and_each_real_kernel() {
    // The same AVM 1.0.0 fixtures as bit_exact_split_scaled_prediction.
    // The coded 192x192 picture clips the bottom and right of the leaf.
    for threads in [1, 4] {
        let mut d = decoder(include_bytes!("data/scaled-large-422.obu"), threads, true);
        let source = d.get_picture().unwrap();
        let (pic, map) = d.get_picture_with_blocks(LIMIT).unwrap();
        let map = map.unwrap();
        assert_eq!(map.blocks().len(), 1);
        assert!(map.retained_bytes() <= LIMIT);
        assert!(map.sample_at(0, 192, 191).is_none());
        assert!(map.sample_at(1, 96, 0).is_none());
        for (p, x, y, phase, expected) in [
            (0, 63, 63, [14, 14], 480),
            (0, 64, 63, [8, 14], 474),
            (0, 66, 0, [14, 13], 489),
            (0, 0, 66, [13, 14], 482),
            (1, 66, 66, [14, 14], 436),
            (2, 95, 191, [3, 4], 518),
        ] {
            let (leaf, plan) = map.sample_at(p, x, y).unwrap();
            assert_eq!((leaf.width, leaf.height), (256, 256));
            let grid = plan.scaled_grid().unwrap();
            assert_eq!(grid.block_origin, [0, 0]);
            assert_eq!(grid.block_size, [if p == 0 { 256 } else { 128 }, 256]);
            assert_eq!(grid.start_1024, [-139, -139]);
            assert_eq!(grid.step_1024, [683, 683]);
            assert_eq!(plan.phase(), phase);
            assert_eq!(plan.tap_count(), 64);
            assert_eq!(
                plan.predict(|tap| source
                    .plane_row_u16(p, tap.at.1 as usize)?
                    .get(tap.at.0 as usize)
                    .copied()),
                Some(expected)
            );
            assert_eq!(
                pic.plane_row_u16(p, y as usize).unwrap()[x as usize],
                expected
            );
        }

        let mut d = decoder(include_bytes!("data/scaled-large-pair.obu"), threads, true);
        let refs = [d.get_picture().unwrap(), d.get_picture().unwrap()];
        let map = next(&mut d);
        for (p, x, y, origin, size, expected) in [
            (0, 75, 0, [0, 0], [128, 128], 478),
            (0, 130, 66, [128, 0], [64, 128], 586),
            (1, 66, 32, [64, 0], [32, 64], 567),
            (2, 66, 32, [64, 0], [32, 64], 511),
        ] {
            let (leaf, plans) = map.compound_at(p, x, y).unwrap();
            assert_eq!(leaf.references.map(|r| r.unwrap().slot), [1, 0]);
            assert_eq!(plans[0].scaled_grid(), None);
            let grid = plans[1].scaled_grid().unwrap();
            assert_eq!((grid.block_origin, grid.block_size), (origin, size));
            assert_eq!(plans.map(|plan| plan.tap_count()), [1, 64]);
            let [a, b] = [0, 1].map(|i| {
                plans[i]
                    .prepare(|tap| {
                        refs[1 - i]
                            .plane_row_u16(p, tap.at.1 as usize)?
                            .get(tap.at.0 as usize)
                            .copied()
                    })
                    .unwrap()
            });
            assert_eq!(a.combine(b).unwrap().value, expected);
        }
        // Cropped-away padding of the 128x85 source remains unavailable.
        let (_, pair) = map.compound_at(0, 191, 127).unwrap();
        assert!(
            pair[1]
                .prepare(|tap| refs[0]
                    .plane_row_u16(0, tap.at.1 as usize)?
                    .get(tap.at.0 as usize)
                    .copied())
                .is_none()
        );
        assert!(next(&mut d).compound_at(0, 75, 0).is_none()); // residual
    }
}

#[test]
fn split_averaging_keeps_the_executed_border_mask_per_unit() {
    // AVM 1.0.0 I444 8-bit. Both MVs are (0,2) in eighths. The kernel
    // touching the right edge actually uses a mask even at equal weights.
    let mut d = decoder(include_bytes!("data/large-mask-444.obu"), 1, true);
    let refs = [d.get_picture().unwrap(), d.get_picture().unwrap()];
    let map = next(&mut d);
    assert_eq!(map.blocks().len(), 1);
    for (x, blend, values) in [
        (63, CompoundBlend::EqualAverage, [129, 131, 130]),
        (
            64,
            CompoundBlend::ImplicitMask { weight: 1 },
            [128, 130, 127],
        ),
    ] {
        for (plane, value) in values.into_iter().enumerate() {
            let (leaf, plans) = map.compound_at(plane, x, 63).unwrap();
            assert_eq!((leaf.width, leaf.height), (128, 128));
            let [a, b] = [0, 1].map(|i| {
                plans[i]
                    .prepare(|tap| {
                        refs[i]
                            .plane_row_u8(plane, tap.at.1 as usize)?
                            .get(tap.at.0 as usize)
                            .copied()
                            .map(u16::from)
                    })
                    .unwrap()
            });
            let result = a.combine(b).unwrap();
            assert_eq!(result.inputs, [blend; 2]);
            assert_eq!(result.value, value);
        }
    }
}

#[test]
fn integer_luma_follows_signed_motion_and_reports_the_extended_edge() {
    // AVM 1.0.0, POC 2. Slot zero still contains POC 0. Compare the two
    // reconstructed planes as well as the independently decoded samples.
    let data = include_bytes!("data/ras-unrestricted.obu");
    for threads in [1, 4] {
        let mut d = decoder(data, threads, true);
        let key = d.get_picture().unwrap();
        let filtered = next(&mut d);
        assert!(filtered.at(24, 24).unwrap().skip_txfm);
        assert_eq!(filtered.sample_at(0, 24, 24), None);
        let (pic, map) = d.get_picture_with_blocks(LIMIT).unwrap();
        let map = map.unwrap();
        assert_eq!(pic.frame_hdr.as_ref().unwrap().frame_offset, 2);
        for ((x, y), at, extended_from, value) in [
            ((4, 0), (0, 12), None, 74),
            ((16, 48), (0, 48), Some((-2, 48)), 47),
        ] {
            let reference = map.at(x, y).unwrap().references[0].unwrap();
            assert_eq!((reference.ref_idx, reference.slot), (0, 0));
            let (leaf, read) = map.sample_at(0, x, y).unwrap();
            assert_eq!(Some(leaf), map.at(x, y));
            let read = integer(read);
            assert_eq!((read.at, read.extended_from), (at, extended_from));
            let (u, v) = read.at;
            assert_eq!(key.plane_row_u8(0, v as usize).unwrap()[u as usize], value);
            assert_eq!(pic.plane_row_u8(0, y as usize).unwrap()[x as usize], value);
        }
        assert_eq!(map.sample_at(0, 64, 0), None);
        assert_eq!(map.sample_at(0, 0, u32::MAX), None);
        // Both MVs are integer on the 4:2:0 grid, but these 4x8 and
        // 8x4 luma leaves share chroma with other prediction blocks.
        assert_eq!(map.sample_at(1, 2, 0), None);
        assert_eq!(map.sample_at(2, 8, 24), None);
    }
}

#[test]
fn chroma_uses_plane_coordinates_and_independent_filter_decisions() {
    // AVM 1.0.0 raw planes. Display 1 reads (14,10) in display 5;
    // only the horizontal axis is subsampled in 4:2:2.
    let data = include_bytes!("data/avmenc/avmenc-i422.obu");
    for threads in [1, 4] {
        let mut d = decoder(data, threads, true);
        d.get_picture().unwrap();
        let source = d.get_picture().unwrap();
        d.get_picture().unwrap();
        let (picture, map) = d.get_picture_with_blocks(LIMIT).unwrap();
        let map = map.unwrap();
        for (plane, value) in [(1, 125), (2, 127)] {
            let (block, read) = map.sample_at(plane, 0, 8).unwrap();
            assert_eq!(Some(block), map.at(0, 8));
            let r = block.references[0].unwrap();
            assert_eq!((r.ref_idx, r.slot), (2, 1));
            assert_eq!(
                r.translation,
                Some(Translation {
                    dx_8: 224,
                    dy_8: 16
                })
            );
            let read = integer(read);
            assert_eq!(read.at, (14, 10));
            assert_eq!(read.extended_from, None);
            assert_eq!(source.plane_row_u8(plane, 10).unwrap()[14], value);
            assert_eq!(picture.plane_row_u8(plane, 8).unwrap()[0], value);
            // AVM 1.0.0, same slot. The 8x8 leaf uses a narrow horizontal kernel.
            let (owner, plan) = map.sample_at(plane, 0, 0).unwrap();
            assert_eq!(owner.references[0].unwrap().slot, 1);
            assert_eq!(plan.filter(), Some(FilterMode::Regular8Tap));
            assert_eq!(plan.phase(), [4, 10]);
            assert_eq!(plan.reference_extent(), [32, 64]);
            assert_eq!(plan.tap_count(), 64);
            let mut taps = Vec::new();
            let prediction = plan.predict(|tap| {
                taps.push(tap);
                let (x, y) = tap.at;
                source
                    .plane_row_u8(plane, y as usize)?
                    .get(x as usize)
                    .map(|&v| u16::from(v))
            });
            assert_eq!(taps.len(), 64);
            assert_eq!(taps[0].at, (11, 0));
            assert_eq!(taps[0].extended_from, Some((11, -1)));
            assert_eq!(taps[8].at, (11, 0));
            assert_eq!(taps[8].extended_from, None);
            assert_eq!(taps[63].at, (18, 6));
            assert!(taps.iter().any(|tap| tap.weights.contains(&0)));
            assert!(taps.iter().any(|tap| tap.weights[0] < 0));
            let avm = if plane == 1 { 120 } else { 127 };
            assert_eq!(prediction, Some(u16::from(avm)));
            assert_eq!(picture.plane_row_u8(plane, 0).unwrap()[0], avm);
            assert_eq!(plan.predict(|_| Some(256)), None);
            let mut reads = 0;
            assert_eq!(
                plan.predict(|_| {
                    reads += 1;
                    (reads < 11).then_some(128)
                }),
                None
            );
            assert_eq!(reads, 11);
            assert_eq!(map.sample_at(plane, 32, 0), None);
            assert_eq!(map.sample_at(plane, u32::MAX, 0), None);
        }
        assert_eq!(map.sample_at(0, 0, 8), None); // luma filtered
        assert_eq!(map.sample_at(usize::MAX, 0, 8), None);
    }

    // Cr deblocking is active even though both source and result are 127.
    let mut d = decoder(include_bytes!("data/avmenc/avmenc-i444.obu"), 1, true);
    d.get_picture().unwrap();
    let source = d.get_picture().unwrap();
    for _ in 2..5 {
        d.get_picture().unwrap();
    }
    let (picture, map) = d.get_picture_with_blocks(LIMIT).unwrap();
    let map = map.unwrap();
    for (plane, value) in [(1, 126), (2, 127)] {
        assert_eq!(source.plane_row_u8(plane, 12).unwrap()[8], value);
        assert_eq!(picture.plane_row_u8(plane, 12).unwrap()[8], value);
    }
    assert_eq!(integer(map.sample_at(1, 8, 12).unwrap().1).at, (8, 12));
    assert_eq!(map.sample_at(2, 8, 12), None);
    let mut mono = decoder(include_bytes!("data/cov-monochrome-128x128.obu"), 1, true);
    assert_eq!(next(&mut mono).sample_at(1, 0, 0), None);
}

#[test]
fn switchable_filters_are_resolved_per_leaf_before_the_map_is_released() {
    use FilterMode::{Regular8Tap, Sharp8Tap, Smooth8Tap};
    // AVM 1.0.0 Cb, display 6. The producers are displays 2, 4 and 9.
    let mut d = decoder(include_bytes!("data/avmenc/avmenc-cfcdf0.obu"), 1, true);
    let refs: Vec<_> = (0..7).map(|_| d.get_picture().unwrap()).collect();
    let (output, map) = d.get_picture_with_blocks(LIMIT).unwrap();
    let map = map.unwrap();
    let checks = [
        (16, 16, Regular8Tap, [15, 14], 3, 4, 119, 126),
        (24, 0, Smooth8Tap, [5, 8], 2, 3, 122, 124),
        (24, 12, Sharp8Tap, [3, 8], 1, 2, 129, 117),
    ];
    let plans = checks.map(|(x, y, filter, phase, slot, ..)| {
        let (block, plan) = map.sample_at(1, x, y).unwrap();
        assert_eq!(block.references[0].unwrap().slot, slot);
        assert_eq!(plan.filter(), Some(filter));
        assert_eq!(plan.phase(), phase);
        plan
    });
    drop(map);
    drop(d);
    for ((x, y, _, _, _, picture, first, expected), plan) in checks.into_iter().zip(plans) {
        let mut inputs = Vec::new();
        let result = plan.predict(|tap| {
            let (x, y) = tap.at;
            let value = refs[picture].plane_row_u8(1, y as usize)?[x as usize];
            inputs.push(value);
            Some(u16::from(value))
        });
        assert_eq!(inputs.len(), 64);
        assert_eq!(inputs[0], first);
        assert_eq!(result, Some(u16::from(expected)));
        assert_eq!(
            output.plane_row_u8(1, y as usize).unwrap()[x as usize],
            expected
        );
    }
}

#[test]
fn implicit_mask_uses_the_unextended_source_start_on_each_plane() {
    // AVM 1.0.0 avmenc-b10, display 2 Cb. Same leaf, source displays
    // 0 and 5. At (22,0) both anchors are outside, even though many FIR
    // taps are inside. On the next row only the first anchor is inside.
    let bytes = include_bytes!("data/avmenc/avmenc-b10.obu");
    for threads in [1, 4] {
        let mut d = decoder(bytes, threads, true);
        let refs = [d.get_picture().unwrap(), d.get_picture().unwrap()];
        let (picture, map) = d.get_picture_with_blocks(LIMIT).unwrap();
        let map = map.unwrap();
        let mut previous = None;
        for (x, y, first, values, expected) in [
            (16, 0, 0, [8029, 8254], 516),
            (22, 0, 1, [8272, 8256], 517),
            (22, 1, 2, [8272, 8223], 517),
        ] {
            assert_eq!(map.compound_at(0, 2 * x, 2 * y), None);
            assert_eq!(map.compound_at(2, x, y), None);
            assert_eq!(map.sample_at(1, x, y), None);
            let (leaf, plans) = map.compound_at(1, x, y).unwrap();
            assert_eq!(leaf.references.map(|r| r.unwrap().slot), [0, 1]);
            assert_eq!(plans.map(|p| p.phase()), [[3, 6], [3, 0]]);
            let [a, b] = [0, 1].map(|i| {
                let plan = plans[i];
                assert_eq!(plan.ref_list(), Some(i as u8));
                assert_eq!(plan.prepare(|_| None), None);
                let mut reads = 0;
                let value = plan
                    .prepare(|tap| {
                        reads += 1;
                        refs[i]
                            .plane_row_u16(1, tap.at.1 as usize)?
                            .get(tap.at.0 as usize)
                            .copied()
                    })
                    .unwrap();
                assert_eq!(reads, [64, 8][i]);
                assert_eq!(value.interpolated(), values[i]);
                value
            });
            if let Some(prev) = previous {
                assert_eq!(a.combine(prev), None);
            }
            previous = Some(b);
            let sample = a.combine(b).unwrap();
            assert_eq!(sample.value, expected);
            assert_eq!(
                sample.inputs,
                [first, 2 - first].map(|weight| CompoundBlend::ImplicitMask { weight })
            );
            assert_eq!(
                picture.plane_row_u16(1, y as usize).unwrap()[x as usize],
                expected
            );
        }
    }
}

#[test]
fn explicit_and_inherited_cwp_keep_their_signed_weights_and_precision() {
    // AVM 1.0.0, display 2 Cb. The middle pair inherits 12/16 from
    // the skip candidate. Rounding the predictions first gives 111
    // instead of 110 at (7,10), and 124 instead of 123 at (9,8).
    let bytes = include_bytes!("data/avmenc/avmenc-aspect2.obu");
    for threads in [1, 4] {
        let mut d = decoder(bytes, threads, true);
        let refs: Vec<_> = (0..4).map(|_| d.get_picture().unwrap()).collect();
        let (picture, map) = d.get_picture_with_blocks(LIMIT).unwrap();
        let map = map.unwrap();
        let mut previous = None;
        for (x, y, weight, inherited, second, values, expected) in [
            (4, 8, 12, false, 2, [2002, 1972], 125),
            (7, 10, 12, false, 2, [1754, 1791], 110),
            (8, 8, 12, true, 2, [1981, 1962], 124),
            (9, 8, 12, true, 2, [1981, 1960], 123),
            (27, 7, 10, false, 3, [2041, 2038], 127),
        ] {
            let (block, plans) = map.compound_at(1, x, y).unwrap();
            assert!(block.skip_txfm);
            assert_eq!(block.skip_mode, inherited);
            assert_eq!(map.compound_at(0, 2 * x, 2 * y), None);
            let [a, b] = [0, 1].map(|i| {
                let plan = plans[i];
                assert_eq!(plan.ref_list(), Some(i as u8));
                let src: &Picture = &refs[[0, second][i]];
                let prepared = plan
                    .prepare(|tap| {
                        src.plane_row_u8(1, tap.at.1 as usize)?
                            .get(tap.at.0 as usize)
                            .copied()
                            .map(u16::from)
                    })
                    .unwrap();
                assert_eq!(prepared.interpolated(), values[i]);
                prepared
            });
            if let Some((kind, prev)) = previous
                && kind != (weight, inherited)
            {
                assert_eq!(a.combine(prev), None);
            }
            previous = Some(((weight, inherited), b));
            let sample = a.combine(b).unwrap();
            assert_eq!(sample.value, expected);
            assert_eq!(
                sample.inputs,
                [weight, 16 - weight].map(|weight| CompoundBlend::Cwp { weight, inherited })
            );
            assert_eq!(
                u16::from(picture.plane_row_u8(1, y as usize).unwrap()[x as usize]),
                expected
            );
        }
    }
}

#[test]
fn scaled_compound_preserves_each_grid_and_the_joint_rounding() {
    // AVM 1.0.0. Five 60x60 I420 frames, 10-bit little endian. For plane
    // p = 0..2, frame amplitude a in [-4,-3,-2,1,4] and plane (x,y), use
    // Euclidean remainders and 4*(153 - abs((5*x+4*y+13*p)%80-40)
    // - abs((3*x-7*y+11*p)%40-20) + a*(abs((x+2*y+7*p)%32-16)-8)).
    // avmenc --obu --passes=1 --threads=1 --limit=5 --cpu-used=5
    // --lag-in-frames=10 --kf-max-dist=99 --test-decode=fatal --i420
    // --profile=0 --width=60 --height=60 --input-chroma-subsampling-x=1
    // --input-chroma-subsampling-y=1 --bit-depth=10 --input-bit-depth=10
    // --end-usage=q --qp=130 --resize-mode=2 --resize-kf-denominator=8
    // --resize-denominator=8 --enable-cwp=1 --enable-onesided-comp=1
    // and --enable-<tool>=0 for warped-motion, warp-extend, warp-delta,
    // warp-causal, six-param-warp-delta, opfl-refine, refinemv, tip, bawp,
    // global-motion, deblocking, cdef, gdf, ccso, restoration, interinter-wedge,
    // diff-wtd-comp, imp-msk-bld.
    // avmdec --rawvideo --skip-film-grain --output-bit-depth=10, SHA-256
    // 771ccc42d8433c1f43f5f102050215758db58c516eb7154972d01e580b2b15f2.
    let data = include_bytes!("data/compound-grid-10.obu");
    let cwp = CompoundBlend::Cwp {
        weight: 12,
        inherited: false,
    };
    for threads in [1, 4] {
        let mut d = decoder(data, threads, true);
        let mut refs: Vec<_> = (0..2).map(|_| d.get_picture().unwrap()).collect();
        for (blend, slots, steps, samples) in [
            (
                cwp,
                [0, 1],
                [931, 745],
                [(0, 3, 0, [7454, 9086], 491), (2, 0, 0, [10749, 7009], 613)],
            ),
            (
                CompoundBlend::EqualAverage,
                [0, 2],
                [1107, 1218],
                [
                    (0, 10, 10, [9308, 8464], 555),
                    (0, 33, 0, [8299, 8288], 518),
                ],
            ),
        ] {
            let (picture, map) = d.get_picture_with_blocks(LIMIT).unwrap();
            let map = map.unwrap();
            assert!(map.retained_bytes() <= LIMIT);
            for (plane, x, y, values, expected) in samples {
                let (block, plans) = map.compound_at(plane, x, y).unwrap();
                assert!(map.sample_at(plane, x, y).is_none());
                assert_eq!(block.references.map(|r| r.unwrap().slot), slots);
                let [a, b] = [0, 1].map(|i| {
                    let plan = plans[i];
                    let source = &refs[usize::from(slots[i])];
                    let grid = plan.scaled_grid().unwrap();
                    assert_eq!(grid.current_size, [map.coded_width, map.coded_height]);
                    assert_eq!(grid.reference_size, [source.p.w as u32, source.p.h as u32]);
                    assert_eq!(grid.step_1024, [steps[i]; 2]);
                    assert_eq!(plan.ref_list(), Some(i as u8));
                    let mut reads = 0;
                    let sample = plan
                        .prepare(|tap| {
                            reads += 1;
                            source
                                .plane_row_u16(plane, tap.at.1 as usize)?
                                .get(tap.at.0 as usize)
                                .copied()
                        })
                        .unwrap();
                    if x == 10 && i == 1 {
                        assert_eq!(plan.phase(), [0, 0]);
                        assert_eq!(reads, 8);
                    } else {
                        assert_eq!(reads, 64);
                    }
                    assert_eq!(sample.interpolated(), values[i]);
                    sample
                });
                let sample = a.combine(b).unwrap();
                let second = if blend == cwp {
                    CompoundBlend::Cwp {
                        weight: 4,
                        inherited: false,
                    }
                } else {
                    blend
                };
                assert_eq!(sample.value, expected);
                assert_eq!(sample.inputs, [blend, second]);
                assert_eq!(
                    picture.plane_row_u16(plane, y as usize).unwrap()[x as usize],
                    expected
                );
                let [a, b] = values.map(|v| (v + 8) >> 4);
                let first = if blend == cwp { 12 } else { 8 };
                assert_eq!(
                    (first * a + (16 - first) * b + 8) >> 4,
                    i32::from(expected) + 1
                );
            }
            if blend == CompoundBlend::EqualAverage {
                // A zero-weight load crosses the visible 44-wide second
                // reference but remains inside its padded 48-wide extent.
                let (_, [_, plan]) = map.compound_at(0, 34, 0).unwrap();
                assert_eq!(plan.reference_extent(), [48, 48]);
                let mut missing = None;
                assert!(
                    plan.prepare(|tap| {
                        if tap.at.0 >= 44 {
                            missing = Some(tap);
                            return None;
                        }
                        Some(0)
                    })
                    .is_none()
                );
                assert!(missing.unwrap().weights.contains(&0));
            }
            refs.push(picture);
        }
    }
}

#[test]
fn difference_mask_uses_both_unrounded_luma_inputs_on_every_plane() {
    // AVM 1.0.0. Same integer texture and encoder settings as
    // scaled_compound_preserves_each_grid_and_the_joint_rounding, with
    // amplitudes [-4,-2,-1,1,4], --enable-cwp=0 --enable-diff-wtd-comp=1
    // --enable-masked-comp=1. avmdec raw 10-bit output SHA-256:
    // 0a3eeb6150a59bbc6d5a81221d0a6220948bf38dd36314ab32f29e812cdd79d5
    let data = include_bytes!("data/difference-grid-10.obu");
    for threads in [1, 4] {
        let mut d = decoder(data, threads, true);
        let mut refs = vec![d.get_picture().unwrap(), d.get_picture().unwrap()];
        for (inverted, slots, samples) in [
            (
                false,
                [0, 1],
                [
                    (0, 0, [4226, 7845], 41, 345),
                    (6, 0, [9550, 9180], 38, 587),
                    // Rounding the two inputs first would produce weight 40.
                    (30, 1, [9492, 7477], 39, 544),
                ],
            ),
            (
                true,
                [0, 2],
                [
                    (0, 0, [4363, 5661], 25, 322),
                    (15, 0, [8589, 8794], 26, 544),
                    (19, 1, [4963, 5946], 26, 347),
                ],
            ),
        ] {
            let (picture, map) = d.get_picture_with_blocks(LIMIT).unwrap();
            let map = map.unwrap();
            assert!(map.retained_bytes() <= LIMIT);
            for (x, y, values, first, expected) in samples {
                let (block, plans) = map.compound_at(0, x, y).unwrap();
                assert_eq!(block.prediction, Prediction::Masked);
                assert_eq!(block.references.map(|r| r.unwrap().slot), slots);
                assert_eq!(map.sample_at(0, x, y), None);
                assert_eq!(plans[0].mask_luma_points().len(), 0);
                let [a, b] = [0, 1].map(|i| {
                    let plan = plans[i];
                    assert_eq!(plan.ref_list(), Some(i as u8));
                    assert!(plan.scaled_grid().is_some());
                    let source = &refs[usize::from(slots[i])];
                    let mut reads = 0;
                    let sample = plan
                        .prepare(|tap| {
                            reads += 1;
                            source
                                .plane_row_u16(0, tap.at.1 as usize)?
                                .get(tap.at.0 as usize)
                                .copied()
                        })
                        .unwrap();
                    assert_eq!(reads, 64);
                    assert_eq!(sample.interpolated(), values[i]);
                    sample
                });
                let result = a.combine(b).unwrap();
                assert_eq!(
                    result.inputs,
                    [first, 64 - first]
                        .map(|weight| CompoundBlend::DifferenceMask { weight, inverted })
                );
                assert_eq!(result.value, expected);
                assert_eq!(
                    picture.plane_row_u16(0, y as usize).unwrap()[x as usize],
                    expected
                );
            }
            // AVM 1.0.0, §7.13.3.30. Apply mask_type before averaging.
            // On the inverted samples the opposite order gives 552 and 619.
            let chroma = if inverted {
                [
                    (1, 5, [25, 25, 26, 26], 26, [9680, 8291], 553),
                    (2, 0, [25, 25, 26, 26], 26, [10784, 9342], 620),
                ]
            } else {
                [
                    (1, 5, [41, 41, 41, 40], 41, [10267, 7198], 573),
                    (2, 0, [41, 40, 40, 39], 40, [10749, 7009], 584),
                ]
            };
            let prepare = |plane: usize, plans: [SamplePlan; 2]| {
                [0, 1].map(|leg| {
                    let source = &refs[usize::from(slots[leg])];
                    plans[leg]
                        .prepare(|tap| {
                            source
                                .plane_row_u16(plane, tap.at.1 as usize)?
                                .get(tap.at.0 as usize)
                                .copied()
                        })
                        .unwrap()
                })
            };
            for (plane, x, weights, first, raw, expected) in chroma {
                let (leaf, plans) = map.compound_at(plane, x, 0).unwrap();
                let [a, b] = prepare(plane, plans);
                assert_eq!([a.interpolated(), b.interpolated()], raw);
                assert_eq!(a.combine(b), None);
                let points = [(2 * x, 0), (2 * x + 1, 0), (2 * x, 1), (2 * x + 1, 1)];
                assert!(plans.iter().all(|p| p.mask_luma_points().eq(points)));
                let mut luma = points.map(|(x, y)| {
                    let (owner, plans) = map.compound_at(0, x, y).unwrap();
                    assert_eq!(owner, leaf);
                    prepare(0, plans)
                });
                for ([u, v], weight) in luma.into_iter().zip(weights) {
                    assert_eq!(
                        u.combine(v).unwrap().inputs[0],
                        CompoundBlend::DifferenceMask { weight, inverted }
                    );
                }
                let result = a.combine_with_luma(b, &luma).unwrap();
                assert_eq!(
                    result.inputs,
                    [first, 64 - first]
                        .map(|weight| CompoundBlend::DifferenceMask { weight, inverted })
                );
                assert_eq!(result.value, expected);
                assert_eq!(
                    picture.plane_row_u16(plane, 0).unwrap()[x as usize],
                    expected
                );
                assert_eq!(a.combine_with_luma(b, &luma[..3]), None);
                luma.swap(1, 2);
                assert_eq!(a.combine_with_luma(b, &luma), None);
            }
            refs.push(picture);
        }
    }
}

#[test]
fn split_difference_masks_use_both_luma_inputs_of_the_consuming_leaf() {
    // AVM 1.0.0, decode order 0,4,2,1,3. Same signal as scaled-large-pair
    // with --enable-masked-comp=1 --enable-diff-wtd-comp=1. Raw SHA-256
    // 81033a61a578a3f973eff1f5fb69ded7e058ef77e7f191f616bf1db072a1e64f.
    // The lossless cases reuse bit_exact_split_lossless_difference_masks.
    let scaled = &include_bytes!("data/difference-split-scaled.obu")[..];
    let i420 = include_bytes!("data/difference-lossless-420.obu");
    let i422 = include_bytes!("data/difference-lossless-422.obu");
    for threads in [1, 4] {
        for (data, slots, plane, x, y, weights, first, expected) in [
            (i420.as_slice(), [0, 1], 1, 31, 31, &[43; 4][..], 43, 118),
            (i420, [0, 1], 1, 32, 32, &[42; 4], 42, 121),
            (i422, [0, 1], 2, 32, 64, &[42; 2], 42, 113),
            (scaled, [1, 0], 2, 32, 32, &[25, 24, 24, 24], 24, 542),
            // A tie in a 64x128 leaf. The scaled input changes legs.
            (scaled, [1, 0], 1, 75, 30, &[25, 25, 26, 26], 26, 533),
            (scaled, [0, 2], 1, 64, 32, &[26; 4], 26, 596),
        ] {
            let mut d = decoder(data, threads, true);
            let refs: Vec<_> = (0..=*slots.iter().max().unwrap())
                .map(|_| d.get_picture().unwrap())
                .collect();
            let (pic, map) = d.get_picture_with_blocks(LIMIT).unwrap();
            let map = map.unwrap();
            drop(d);
            assert!(map.retained_bytes() <= LIMIT);
            let (leaf, plans) = map.compound_at(plane, x, y).unwrap();
            assert_eq!(leaf.prediction, Prediction::Masked);
            assert_eq!(
                (leaf.width, leaf.height),
                (if x < 64 { 128 } else { 64 }, 128)
            );
            assert_eq!(leaf.references.map(|r| r.unwrap().slot), slots);
            let inverted = data == scaled;
            let prepare = |plane, plans: [SamplePlan; 2]| {
                [0, 1].map(|i| {
                    let plan = plans[i];
                    assert_eq!(plan.ref_list(), Some(i as u8));
                    assert_eq!(plan.scaled_grid().is_some(), inverted && slots[i] == 0);
                    plan.prepare(|tap| {
                        read_sample(&refs[usize::from(slots[i])], plane, tap.at.0, tap.at.1)
                    })
                    .unwrap()
                })
            };
            let [a, b] = prepare(plane, plans);
            assert_eq!(a.combine(b), None);
            let luma: Vec<_> = plans[0]
                .mask_luma_points()
                .enumerate()
                .map(|(i, (u, v))| {
                    let (owner, pair) = map.compound_at(0, u, v).unwrap();
                    assert_eq!(owner, leaf);
                    let [left, right] = prepare(0, pair);
                    let luma_sample = left.combine(right).unwrap();
                    assert_eq!(
                        luma_sample.inputs[0],
                        CompoundBlend::DifferenceMask {
                            weight: weights[i],
                            inverted
                        }
                    );
                    assert_eq!(Some(luma_sample.value), read_sample(&pic, 0, u, v));
                    [left, right]
                })
                .collect();
            assert_eq!(luma.len(), weights.len());
            assert_eq!(a.combine_with_luma(b, &luma[1..]), None);
            let result = a.combine_with_luma(b, &luma).unwrap();
            assert_eq!(
                result.inputs[0],
                CompoundBlend::DifferenceMask {
                    weight: first,
                    inverted
                }
            );
            assert_eq!(result.value, expected);
            assert_eq!(read_sample(&pic, plane, x, y), Some(expected));
            if map.coded_width == 191 {
                // The final chroma column cannot supply a complete luma footprint.
                let (_, edge) = map.compound_at(1, 95, 0).unwrap();
                assert!(
                    edge[0]
                        .mask_luma_points()
                        .any(|(x, y)| map.compound_at(0, x, y).is_none())
                );
            }
        }
    }
}

#[test]
fn wedge_uses_the_decoded_sign_and_component_grid_without_luma_probes() {
    // AVM 1.0.0, five frames. Two analytic textures flank a middle
    // frame blended with AVM's masks. Decode order 0,4,2,1,3. The first
    // stream uses resize-mode=2. The other two have integer translations.
    // avmdec --rawvideo --skip-film-grain, SHA-256 in stream order:
    // cbef4ed79261b51595dc3d34b31a7cc698932ec8a68bca381650af26dc1d32ee
    // 73625ee3ece6e9278e5df9cc40a5729d410346daafb22078725907484fa8e60d
    // 64f172b9ada2c709b6c3851670535201d74f44e91555d5123c6bf42c7b1f5a97
    let scaled = include_bytes!("data/wedge-420-10.obu");
    let half = include_bytes!("data/wedge-422-10.obu");
    let full = include_bytes!("data/wedge-444-8.obu");
    for threads in [1, 4] {
        for (data, resampled, samples) in [
            (
                scaled.as_slice(),
                true,
                &[
                    (0, 32, 21, 47, true, 0, [5420, 11143], 696),
                    (0, 20, 35, 58, false, 4, [6344, 2662], 181),
                    // AVM luma mask taps [48,56,32,48] and [16,32,8,16].
                    (1, 15, 7, 47, true, 46, [8669, 6218], 499),
                    (2, 12, 5, 47, true, 18, [8865, 6912], 466),
                ][..],
            ),
            (
                half.as_slice(),
                false,
                &[
                    // The same position selects [64,60] in the luma table.
                    (1, 5, 21, 9, true, 62, [11776, 3312], 719),
                    (2, 5, 21, 9, true, 62, [9360, 7552], 581),
                ][..],
            ),
            (
                full.as_slice(),
                false,
                &[
                    // A 32x16 block clipped to 28x12 at the frame edge.
                    (0, 50, 59, 0, false, 12, [2896, 2416], 157),
                    (2, 50, 59, 0, false, 12, [1104, 1888], 109),
                    (2, 59, 59, 0, false, 64, [2928, 1968], 183),
                ][..],
            ),
        ] {
            let mut d = decoder(data, threads, true);
            let refs = [d.get_picture().unwrap(), d.get_picture().unwrap()];
            let (picture, map) = d.get_picture_with_blocks(LIMIT).unwrap();
            let map = map.unwrap();
            assert!(map.retained_bytes() <= LIMIT);
            for &(p, x, y, index, inverted, first, raw, expected) in samples {
                let (block, plans) = map.compound_at(p, x, y).unwrap();
                assert_eq!(block.prediction, Prediction::Masked);
                assert_eq!(block.references.map(|r| r.unwrap().slot), [0, 1]);
                assert!(map.sample_at(p, x, y).is_none());
                let [a, b] = [0, 1].map(|i| {
                    let plan = plans[i];
                    assert_eq!(plan.ref_list(), Some(i as u8));
                    assert_eq!(plan.scaled_grid().is_some(), resampled);
                    assert_eq!(plan.mask_luma_points().len(), 0);
                    plan.prepare(|tap| read_sample(&refs[i], p, tap.at.0, tap.at.1))
                        .unwrap()
                });
                assert_eq!([a.interpolated(), b.interpolated()], raw);
                assert_eq!(b.combine(a), None);
                assert_eq!(a.combine_with_luma(b, &[[a, b]]), None);
                let result = a.combine(b).unwrap();
                assert_eq!(
                    result.inputs,
                    [first, 64 - first].map(|weight| {
                        CompoundBlend::WedgeMask {
                            weight,
                            index,
                            inverted,
                        }
                    })
                );
                assert_eq!(result.value, expected);
                assert_eq!(read_sample(&picture, p, x, y), Some(expected));
            }
            if resampled {
                // Adjacent 8x16 wedge leaf carries coded residuals.
                assert!(map.compound_at(0, 8, 0).is_none());
                assert!(map.compound_at(1, 4, 0).is_none());
            }
        }
    }
}

#[test]
fn filtered_resize_does_not_expose_a_compound_plan() {
    let mut d = decoder(include_bytes!("data/avmenc/avmenc-resize.obu"), 1, true);
    for _ in 0..3 {
        d.get_picture().unwrap();
    }
    let map = next(&mut d);
    let block = map.at(32, 24).unwrap();
    assert!(block.skip_txfm);
    assert_eq!(block.references.map(|r| r.unwrap().scaled), [true, false]);
    assert!(map.compound_at(0, 32, 24).is_none());
}

#[test]
fn average_preserves_both_unrounded_inputs_and_their_own_plane_decisions() {
    // AVM 1.0.0 rawvideo. Coded picture 6 of aspect2 is displayed at
    // index 3. The other checks use display 1. Independently rounding
    // either direction first can change the final sample by one.
    let aspect = include_bytes!("data/avmenc/avmenc-aspect2.obu").as_slice();
    let hbd = include_bytes!("data/avmenc/avmenc-b10.obu").as_slice();
    let i422 = include_bytes!("data/avmenc/avmenc-i422.obu").as_slice();
    let i444 = include_bytes!("data/avmenc/avmenc-i444.obu").as_slice();
    for threads in [1, 4] {
        for (stream, target, plane, x, y, sources, slots, phases, values, expected) in [
            (
                aspect,
                5,
                1,
                19,
                2,
                [0, 4],
                [0, 3],
                [[8, 0], [8, 2]],
                [2057, 2047],
                128,
            ),
            (
                aspect,
                6,
                2,
                7,
                20,
                [3, 4],
                [2, 3],
                [[14, 3], [2, 13]],
                [2000, 2012],
                125,
            ),
            (
                hbd,
                3,
                1,
                9,
                9,
                [0, 2],
                [0, 2],
                [[14, 0], [0, 0]],
                [7578, 7664],
                476,
            ),
            (
                i422,
                3,
                1,
                12,
                0,
                [0, 2],
                [0, 2],
                [[0, 0], [8, 0]],
                [2016, 1992],
                125,
            ),
            (
                i444,
                3,
                1,
                16,
                16,
                [0, 2],
                [0, 2],
                [[12, 0], [0, 0]],
                [1930, 1984],
                122,
            ),
        ] {
            let mut d = decoder(stream, threads, true);
            let refs: Vec<_> = (0..target).map(|_| d.get_picture().unwrap()).collect();
            let (picture, map) = d.get_picture_with_blocks(LIMIT).unwrap();
            let map = map.unwrap();
            let (block, plans) = map.compound_at(plane, x, y).unwrap();
            assert_eq!(map.sample_at(plane, x, y), None);
            assert_eq!(block.references.map(|r| r.unwrap().slot), slots);
            assert_eq!(plans.map(|p| p.phase()), phases);
            assert_eq!(plans.map(|p| p.ref_list()), [Some(0), Some(1)]);
            if stream == hbd || (stream == aspect && target == 5) {
                // The same leaf cannot be traced on filtered Y or Cr.
                assert_eq!(map.compound_at(0, 2 * x, 2 * y), None);
                assert_eq!(map.compound_at(2, x, y), None);
            }
            drop(map);
            let sample = |pic: &Picture, x, y| {
                if pic.p.bpc == 8 {
                    pic.plane_row_u8(plane, y)?.get(x).copied().map(u16::from)
                } else {
                    pic.plane_row_u16(plane, y)?.get(x).copied()
                }
            };
            let [a, b] = [0, 1].map(|i| {
                let src: &Picture = &refs[sources[i]];
                assert_ne!(
                    src.frame_hdr.as_ref().unwrap().refresh_frame_flags & (1 << slots[i]),
                    0
                );
                let plan = plans[i];
                assert_eq!(plan.predict(|_| unreachable!()), None);
                assert_eq!(plan.prepare(|_| None), None);
                assert_eq!(plan.prepare(|_| Some(1 << picture.p.bpc)), None);
                let mut n = 0;
                let input = plan
                    .prepare(|tap| {
                        n += 1;
                        sample(src, tap.at.0 as usize, tap.at.1 as usize)
                    })
                    .unwrap();
                assert_eq!(n, plan.tap_count());
                assert_eq!(input.fractional_bits(), 4);
                assert_eq!(input.interpolated(), values[i]);
                input
            });
            assert_eq!(a.combine(a), None);
            assert_eq!(b.combine(a), None);
            let output = a.combine(b).unwrap();
            assert_eq!(output.value, expected);
            assert_eq!(output.inputs, [CompoundBlend::EqualAverage; 2]);
            assert_eq!(sample(&picture, x as usize, y as usize), Some(expected));
            let [r0, r1] = values.map(|v| (v + 8) >> 4);
            assert_eq!((r0 + r1 + 1) >> 1, i32::from(expected) + 1);
        }
    }
}

#[test]
fn post_prediction_changes_exclude_even_coincident_samples() {
    let mut d = decoder(include_bytes!("data/bru-groups.obu"), 1, true);
    for _ in 0..3 {
        d.get_picture().unwrap();
    }
    let source = d.get_picture().unwrap();
    let (output, map) = d.get_picture_with_blocks(LIMIT).unwrap();
    let map = map.unwrap();
    // One 64x64 luma block, no residuals or loop filters. BAWP changes
    // 560 samples while the other 3536 match by coincidence.
    let leaf = map.at(192, 192).unwrap();
    assert_eq!(leaf.prediction, Prediction::Inter);
    assert!(leaf.skip_txfm);
    assert_eq!(
        leaf.references[0].unwrap().translation,
        Some(Translation { dx_8: 0, dy_8: 0 })
    );
    for (x, before, after) in [(192, 95, 97), (220, 50, 50)] {
        assert_eq!(source.plane_row_u8(0, 192).unwrap()[x], before);
        assert_eq!(output.plane_row_u8(0, 192).unwrap()[x], after);
        assert_eq!(map.sample_at(0, x as u32, 192), None);
    }
}
