//! Choosing a text encoder that fits: a model whose own text encoder is large (H3's 32B) may take a smaller stand-in in
//! its place when the card has no room for its own. Pure arithmetic over byte counts, for any engine with such a
//! choice (H3 uses it now: crates/h3/src/standin.rs, a request's `te_key: auto`).
//!
//! The rule: the model's own encoder whenever it fits (it is the one the model was trained on); else the first
//! stand-in that fits, in the order given (best first: the caller orders them by how closely each follows the own
//! encoder); else none fits.

/// What to encode with
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// the model's own encoder
    Native,
    /// the stand-in at this index of the list given
    Other(usize),
    /// nothing fits (the caller runs its own encoder and lets the allocation say so, or refuses)
    None,
}

/// `native`: the bytes the model's own encoder takes on the card, against `native_room` (what its allocator can still
/// have: an engine's book may be capped below the card); `others`: each stand-in's, best first, against `other_room` (a
/// stand-in that allocates outside that book: the card's free memory)
pub fn pick(native: u64, native_room: u64, others: &[u64], other_room: u64) -> Fit {
    if native <= native_room {
        return Fit::Native;
    }
    others.iter().position(|b| *b <= other_room).map_or(Fit::None, Fit::Other)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_own_encoder_first_then_the_best_stand_in_that_fits() {
        assert_eq!(pick(10, 12, &[8, 4, 2], 12), Fit::Native);
        assert_eq!(pick(10, 10, &[8, 4, 2], 10), Fit::Native);
        assert_eq!(pick(10, 9, &[8, 4, 2], 9), Fit::Other(0));
        assert_eq!(pick(10, 5, &[8, 4, 2], 5), Fit::Other(1));
        // the order given is the preference, not the size
        assert_eq!(pick(10, 5, &[3, 1], 5), Fit::Other(0));
        assert_eq!(pick(10, 3, &[8, 4], 3), Fit::None);
        assert_eq!(pick(10, 3, &[], 3), Fit::None);
        // the own encoder's room capped (its engine's book) while the card has room for a stand-in outside it
        assert_eq!(pick(10, 2, &[8, 4], 9), Fit::Other(0));
    }
}
