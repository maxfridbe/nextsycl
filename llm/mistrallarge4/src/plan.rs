//! The memory plan over the cards, from what each device reports - its compute units and clock, its memory - never a
//! card's name: which card takes the first layers, where the layers split (never between a layer and the latent cache
//! it reads, nor before a layer that reuses the indexer selection of the layer before), what a card must keep free, and
//! what it keeps of the experts. Pure (engine.rs reads the devices and the file, then asks here); ling3's plan
//! (llm/ling3/src/plan.rs), the same design, with this model's split rules and its larger rows. Tested with fake cards.

/// MiB, GiB
const MIB: usize = 1 << 20;
const GIB: usize = 1 << 30;

/// The memory always left free on a card (the xe driver has no out-of-memory error: past the card it spills to host
/// memory, and a spilled arena livelocks the box)
pub const FLOOR: usize = 3 * GIB / 2;

/// A card as the plan sees it: what its device reports
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CardInfo {
    pub units: u32,
    pub mhz: u32,
    /// bytes in all, and free now
    pub total: usize,
    pub free: usize,
}

impl CardInfo {
    /// How much it computes (units x clock)
    fn speed(&self) -> u64 {
        self.units as u64 * self.mhz as u64
    }
}

/// The cards' order for the layers (indices into `cards`): with two, the one that computes less first - it takes the
/// first layers, the faster one the rest and the head (ling3's measured choice); ties, one card, more than two, or
/// `asis` (NS_ML4_ORDER=asis) keep the order given
pub fn card_order(cards: &[CardInfo], asis: bool) -> Vec<usize> {
    let mut o: Vec<usize> = (0..cards.len()).collect();
    if cards.len() == 2 && !asis {
        o.sort_by_key(|i| cards[*i].speed());
    }
    o
}

/// The layers over `ncard` cards, as bounds (card c holds bounds[c]..bounds[c + 1]): even, and with two cards 40% on
/// the first (ling3's: the first card the slower); `split` (NS_ML4_SPLIT) the first's count with two cards, when it
/// leaves each some. Then each inner bound moves down (`legal_bounds`) until no card begins with a layer that needs
/// another card's state
pub fn layer_bounds(n_layer: usize, ncard: usize, split: Option<usize>, kv_src: &[usize], idx_full: &[bool]) -> Vec<usize> {
    let mut bounds: Vec<usize> = (0..=ncard).map(|i| n_layer * i / ncard.max(1)).collect();
    if ncard == 2 {
        bounds[1] = n_layer * 2 / 5;
        if let Some(n) = split.filter(|n| *n > 0 && *n < n_layer) {
            bounds[1] = n;
        }
    }
    legal_bounds(&mut bounds, kv_src, idx_full);
    bounds
}

/// Each inner bound b moved down until the layers from b on read no latent cache of a layer before b (the kv source
/// map: Mistral-Large-4's NoPE layers 39, 43, ... 71 read layer 35's) and layer b owns its indexer (a layer that reuses
/// the selection of the full-indexer layer before it must be on that layer's card). The bounds stay increasing: a bound
/// that would meet the one before stays where the rules allow above it (a card with no layers is never planned)
pub fn legal_bounds(bounds: &mut [usize], kv_src: &[usize], idx_full: &[bool]) {
    let n = kv_src.len();
    let ok = |b: usize| -> bool { b == 0 || b >= n || (idx_full.get(b).copied().unwrap_or(true) && (b..n).all(|l| kv_src[l] >= b || kv_src[l] == l)) };
    for c in 1..bounds.len().saturating_sub(1) {
        let lo = bounds[c - 1] + 1;
        let mut b = bounds[c];
        while b > lo && !ok(b) {
            b -= 1;
        }
        if !ok(b) {
            // nothing legal at or below it: the first legal bound above it, before the next card's
            b = (bounds[c]..bounds[c + 1]).find(|&x| ok(x)).unwrap_or(bounds[c]);
        }
        bounds[c] = b;
    }
}

/// What a card must keep beside its layers' weights and its experts: the arena, the sessions' caches, the drafter's
/// caches and scratch (none yet), and the spare (at least the floor)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reserve {
    pub arena: usize,
    pub kv: usize,
    pub draft: usize,
    pub spare: usize,
}

impl Reserve {
    pub fn total(&self) -> usize {
        self.arena + self.kv + self.draft + self.spare
    }
    /// What the card cannot do without: all but the spare's part above the floor
    fn needed(&self) -> usize {
        self.arena + self.kv + self.draft + FLOOR
    }
}

fn gib(b: usize) -> f64 {
    b as f64 / GIB as f64
}

/// Before any weight loads: each card's layers (`dense[c]`: its share of the weights that stay on the card, the head on
/// the last) and what it must keep (`reserve[c]`) within what it has free. Err - the figures of the first card short -
/// when one is short: the model does not load on these cards, rather than spill (refused, not tried)
pub fn check_fit(cards: &[CardInfo], dense: &[usize], reserve: &[Reserve], names: &[String]) -> Result<(), String> {
    for c in 0..cards.len() {
        let need = dense[c] + reserve[c].needed();
        if need > cards[c].free {
            return Err(format!("mistrallarge4 does not fit {}: its layers there need {:.1} GiB of weights, {:.1} GiB of arena and caches and {:.1} GiB kept free \
                                ({:.1} GiB) and it has {:.1} GiB free of {:.1} - fewer layers there (NS_ML4_SPLIT), a shorter context or more cards",
                               names.get(c).map_or("a card", String::as_str), gib(dense[c]), gib(reserve[c].arena + reserve[c].kv + reserve[c].draft),
                               gib(FLOOR), gib(need), gib(cards[c].free), gib(cards[c].total)));
        }
    }
    Ok(())
}

/// What a card keeps of the experts in VRAM once its layers are on it: what is free then, less the reserve, at most
/// `cap` (NS_ML4_VRAM_GIB, a load option); never into the floor
pub fn expert_room(free_after: usize, reserve: &Reserve, cap: Option<usize>) -> usize {
    let room = free_after.saturating_sub(reserve.total());
    cap.map_or(room, |c| c.min(room))
}

/// The prompt arena: what a pass of `prefill_chunk` rows holds at once - the norm's rows and the attention's output, then
/// either the attention's temporaries or the MoE's. An MLA layer of this model holds a row's query (64 heads of 128),
/// its half copy, the absorbed queries [64][576] and their half, the latents [64][512] and their half, the values
/// [64][128] and the latent row: ~560 KiB; a full-indexer layer adds its normed input, its queries [32][128] and head
/// weights (~45 KiB) and the selection's bits; the dense layer 0 holds gate and up of 24,576 (192 KiB), the MoE its rank
/// planes and shared expert (~150 KiB) - so 768 KiB a row. By count: the attention's score blocks (128 MiB and their
/// half), the indexer's score blocks (128 MiB) and an expanded expert matrix (6,144 x 6,144 in half, 72 MiB) - 448 MiB.
/// Measured on hardac1 (2026-12-05, the arena's most used): 1.07 GiB at 1,945 rows, 1.26 at 2,293, 1.46 at 2,682 (the
/// selection on), 2.21 GiB at 4,096-row passes of an 8,421-token prompt (score blocks at their caps, the selection on) -
/// 8,192-row passes of the same prompt used all of a 4.31 GiB arena and 21 / 33 requests went past it: ~540 KiB a row.
/// 256 MiB + 576 KiB a row (2.5 GiB at 4,096, 4.75 at 8,192) holds them with a margin (NS_ML4_ARENA_GIB overrides it for
/// a measurement)
pub fn arena_bytes(prefill_chunk: usize) -> usize {
    256 * MIB + prefill_chunk * (576 << 10)
}

/// The prompt chunks the plan tries, largest first (every pass reads the experts that are off the cards about once:
/// a wider pass reads less a token, a narrower one keeps more experts on the cards; NS_ML4_CHUNK takes any). 8,192
/// first: hardac1's 8,421-token prompt read at pp 89 against 69 in 4,096-row passes, the same tg (decode lends the arena
/// back to the experts)
pub const CHUNKS: [usize; 5] = [8192, 4096, 2048, 1024, 512];

/// The largest of `CHUNKS` whose arena and pass (`reserve(chunk)`) every card holds beside its layers and the floor; the
/// smallest when none does (check_fit then says why)
pub fn pick_chunk(cards: &[CardInfo], dense: &[usize], reserve: &dyn Fn(usize) -> Vec<Reserve>) -> usize {
    let names: Vec<String> = cards.iter().map(|_| String::new()).collect();
    CHUNKS.iter().copied().find(|c| check_fit(cards, dense, &reserve(*c), &names).is_ok()).unwrap_or(CHUNKS[CHUNKS.len() - 1])
}

/// What a prompt pass holds on a card beside its arena: the hidden state and the one it replaces, and in the two cards'
/// pipeline the next chunk's embedding and the hidden state the host writes in (four float rows of `n_embd` a row), and
/// a margin for the runtime's own
pub fn pass_extra(prefill_chunk: usize, n_embd: usize) -> usize {
    4 * prefill_chunk * n_embd * 4 + 256 * MIB
}

/// What a prompt pass holds on a card that grows with the context: the indexer's selection bits (a row's `ctx` bits,
/// in words) of the pass's rows, two of them at once (a full-indexer layer's new selection is made before the one it
/// replaces goes). 37 MiB a card at 8,192 rows and 36.6K positions, 128 MiB at 128K
pub fn sel_bytes(prefill_chunk: usize, ctx: usize) -> usize {
    2 * prefill_chunk * ctx.div_ceil(32) * 4
}

#[cfg(test)]
mod tests {
    use super::*;

    // fake cards as their devices report them: units, clock, bytes
    const G: usize = GIB;
    fn card(units: u32, mhz: u32, total_gib: usize, free_gib: f64) -> CardInfo {
        CardInfo { units, mhz, total: total_gib * G, free: (free_gib * G as f64) as usize }
    }
    fn reserve(kv_gib: f64) -> Reserve {
        Reserve { arena: arena_bytes(2048), kv: (kv_gib * G as f64) as usize, draft: 0, spare: (1.9 * G as f64) as usize }
    }

    /// Mistral-Large-4's maps: layers 0-16 own their indexers, then pairs of shared and full; layers 39, 43, ... 71
    /// read layer 35's cache
    fn ml4_maps() -> (Vec<usize>, Vec<bool>) {
        let kv: Vec<usize> = (0..72).map(|l| if l >= 39 && (l - 39) % 4 == 0 { 35 } else { l }).collect();
        let idx: Vec<bool> = (0..72).map(|l| l <= 16 || l % 4 == 0 || l % 4 == 3).collect();
        (kv, idx)
    }

    #[test]
    fn the_maps_are_the_files() {
        let (kv, idx) = ml4_maps();
        assert_eq!(idx.iter().filter(|x| **x).count(), 44, "the file's 44 full indexers");
        assert!(!idx[17] && !idx[18] && idx[19] && idx[20] && !idx[21] && idx[71]);
        assert_eq!(kv.iter().enumerate().filter(|(l, s)| *l != **s).count(), 9);
    }

    #[test]
    fn the_split_keeps_a_layer_with_its_cache_and_its_selection() {
        let (kv, idx) = ml4_maps();
        // 40% of 72 = 28: layer 28 owns its indexer (28 % 4 == 0) and every layer past it reads a cache at or past 28
        assert_eq!(layer_bounds(72, 2, None, &kv, &idx), vec![0, 28, 72]);
        // 17 and 18 reuse 16's selection: a split asked at 18 goes down to 17's full layer before it - 16
        assert_eq!(layer_bounds(72, 2, Some(18), &kv, &idx), vec![0, 16, 72]);
        // a split past 35 would part 39.. from 35's cache: down to 35 (35 % 4 == 3, a full indexer)
        assert_eq!(layer_bounds(72, 2, Some(50), &kv, &idx), vec![0, 35, 72]);
        // a layer map with nothing shared: as asked
        let plain: Vec<usize> = (0..72).collect();
        assert_eq!(layer_bounds(72, 2, Some(50), &plain, &[true; 72]), vec![0, 50, 72]);
        assert_eq!(layer_bounds(72, 1, None, &kv, &idx), vec![0, 72]);
        // three cards: increasing, each legal
        let b = layer_bounds(72, 3, None, &kv, &idx);
        assert!(b.windows(2).all(|w| w[0] < w[1]), "{b:?}");
        for &x in &b[1..3] {
            assert!(idx[x] && (x..72).all(|l| kv[l] >= x || kv[l] == l), "{b:?}");
        }
    }

    #[test]
    fn the_order_is_by_speed_and_the_room_keeps_the_floor() {
        let slow = card(160, 2800, 32, 31.5);
        let fast = card(256, 2800, 32, 31.5);
        assert_eq!(card_order(&[fast, slow], false), vec![1, 0]);
        assert_eq!(card_order(&[fast, slow], true), vec![0, 1]);
        let r = reserve(2.0);
        assert_eq!(expert_room(20 * G, &r, None), 20 * G - r.total());
        assert_eq!(expert_room(20 * G, &r, Some(5 * G)), 5 * G);
        assert_eq!(expert_room(G, &r, None), 0);
        for c in [card(128, 2400, 16, 15.6), slow, fast] {
            let dense = 10 * G;
            if check_fit(&[c], &[dense], &[r], &["x".into()]).is_ok() {
                let room = expert_room(c.free - dense, &r, None);
                assert!(c.free - (dense + r.arena + r.kv + room) >= FLOOR, "the floor kept on {c:?}");
            }
        }
    }

    #[test]
    fn the_selection_bits_grow_with_the_context() {
        assert_eq!(sel_bytes(8192, 131_072), 256 * MIB);
        assert_eq!(sel_bytes(8192, 32), 2 * 8192 * 4);
        assert!(sel_bytes(8192, 65_536) < sel_bytes(8192, 131_072));
    }

    #[test]
    fn the_chunk_is_the_largest_the_cards_hold() {
        let at = |kv: f64| move |c: usize| vec![Reserve { arena: arena_bytes(c) + pass_extra(c, 6144), kv: (kv * G as f64) as usize, draft: 0, spare: (1.9 * G as f64) as usize }; 2];
        let (a, b) = (card(160, 2800, 32, 31.5), card(256, 2800, 32, 31.5));
        // two 32 GB cards with ~9.5 GiB of layers each and 2.6 GiB of caches: 8,192
        assert_eq!(pick_chunk(&[a, b], &[9 * G, 10 * G], &at(2.6)), 8192);
        // a card whose layers leave little: a smaller chunk, not a refusal
        let small = card(128, 2400, 16, 15.6);
        let c = pick_chunk(&[small, b], &[10 * G, 10 * G], &at(1.0));
        assert!((512..8192).contains(&c), "{c}");
        assert!(check_fit(&[small, b], &[10 * G, 10 * G], &at(1.0)(c), &["a".into(), "b".into()]).is_ok());
        // nothing fits: the smallest, and check_fit refuses with the figures
        assert_eq!(pick_chunk(&[small], &[15 * G], &|c| at(1.0)(c)[..1].to_vec()), 512);
        let e = check_fit(&[small], &[15 * G], &at(1.0)(512)[..1], &["GPU 1".into()]).unwrap_err();
        assert!(e.starts_with("mistrallarge4 does not fit GPU 1: its layers there need 15.0 GiB of weights"), "{e}");
    }
}
