//! Draft trees for the museglimmer engine: instead of one line of drafted tokens, a small tree of them verified in one
//! pass (the silo's tree attention: each node sees the context and its own ancestors), the longest path the target
//! agrees with kept. Four parts, after Sneo's Muse Glimmer work (github.com/oscarsantanaarias/Sneo, linux-port:
//! muse.h, drafttree.h - MIT; the code here is our own):
//!
//! - the **lattice** (`Lattice`): DFlash2's selector scores each drafted row's top-k candidates after a predecessor
//!   token, `<pred[p] * gate[row], next[c]> + logit[c]` (llama.cpp's `build_dflash2_selector`); the greedy walk over it
//!   is the line drafts of before, and the tree builder reads any node's children from it (any predecessor: the
//!   codebooks hold the whole vocabulary, so an echoed token gets scores too);
//! - the **echo** (`Echo`): every place a pair of tokens appeared before in the conversation, so the continuation of a
//!   repeated span (an edit of a given file, a quoted passage) is offered as a child, weighted by how long the match is;
//! - the **builder** (`build`): best-first, a node's children valued by the chance of reaching them (the selector's
//!   softmax mixed with the echo's vote), up to a node count;
//! - **acceptance** (`walk_greedy`, `walk_sample`): greedy keeps the argmax path (the plain text exactly); sampling at a
//!   temperature draws one child of a node from the draft distribution q and accepts it with min(1, p / q), else draws
//!   from the residual max(0, p - q) - every committed token is distributed as plain sampling's (p) - and descends into
//!   the child the committed token names, if any (the other children are fixed tokens, matched only).

use std::collections::HashMap;

/// The most nodes a tree has (the silo's tree attention and products take 32 rows)
pub const MAX_NODES: usize = 32;

/// DFlash2's lattice for a drafted block: row i (the block's position i + 1, a node's child at depth i + 1) has `k`
/// candidates (`cands`, -1: none) with their logits (`unary`), and the selector's projection of the row (`gate`, `rank`)
pub struct Lattice {
    pub cands: Vec<i32>,
    pub unary: Vec<f32>,
    pub gate: Vec<f32>,
    pub rows: usize,
    pub k: usize,
    pub rank: usize,
}

/// The selector's codebooks: BF16 [vocab][rank] each
pub struct Books<'a> {
    pub prev: &'a [u8],
    pub next: &'a [u8],
    pub rank: usize,
}

impl Books<'_> {
    fn row(book: &[u8], rank: usize, t: usize) -> impl Iterator<Item = f32> + '_ {
        book[t * rank * 2..(t + 1) * rank * 2].chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
    }
    fn vocab(&self) -> usize {
        self.prev.len() / (self.rank * 2)
    }
}

impl Lattice {
    /// Row i's candidates' scores after token `pred`: `sum_r next[c][r] pred[p][r] gate[i][r] + unary[c]` (a predecessor past
    /// the vocabulary: the logits alone; a missing candidate: -inf)
    pub fn scores(&self, b: &Books, i: usize, pred: u32) -> Vec<f32> {
        let vocab = b.vocab();
        let g = &self.gate[i * self.rank..(i + 1) * self.rank];
        let cond: Vec<f32> = if (pred as usize) < vocab { Books::row(b.prev, b.rank, pred as usize).zip(g).map(|(a, x)| a * x).collect() } else { vec![0.0; self.rank] };
        (0..self.k)
            .map(|c| {
                let t = self.cands[i * self.k + c];
                if t < 0 || t as usize >= vocab {
                    return f32::NEG_INFINITY;
                }
                Books::row(b.next, b.rank, t as usize).zip(&cond).map(|(a, x)| a * x).sum::<f32>() + self.unary[i * self.k + c]
            })
            .collect()
    }

    /// The greedy walk from `anchor` (llama.cpp common/speculative.cpp's greedy path): each row's best after the token taken
    /// at the row before (the first of equals)
    pub fn walk(&self, b: &Books, anchor: u32) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.rows);
        let mut pred = anchor;
        for i in 0..self.rows {
            let s = self.scores(b, i, pred);
            let (mut best, mut best_s) = (0usize, f32::NEG_INFINITY);
            for (c, v) in s.iter().enumerate() {
                if *v > best_s {
                    best = c;
                    best_s = *v;
                }
            }
            pred = self.cands[i * self.k + best].max(0) as u32;
            out.push(pred);
        }
        out
    }
}

/// softmax(s / heat) (-inf: 0)
fn softmax(s: &[f32], heat: f32) -> Vec<f32> {
    let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if mx == f32::NEG_INFINITY {
        return vec![0.0; s.len()];
    }
    let e: Vec<f32> = s.iter().map(|v| if *v == f32::NEG_INFINITY { 0.0 } else { ((v - mx) / heat).exp() }).collect();
    let sum: f32 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}

/// Where each pair of tokens appeared in a conversation's text (the positions of the pair's second token), kept in step
/// with the text a step at a time
#[derive(Default)]
pub struct Echo {
    places: HashMap<u64, Vec<u32>>,
    text: Vec<u32>,
}

/// The echo's guess of the next token: the token, its share of the votes, the longest match behind it, the votes
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vote {
    pub tok: u32,
    pub share: f32,
    pub len: usize,
    pub count: usize,
}

/// How far back a match is followed
const REACH: usize = 32;
/// The most earlier places a guess reads (the latest first)
const PLACES: usize = 64;

fn pair(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}

impl Echo {
    /// Its text cut to `n` tokens (a rollback; the places of what goes are dropped)
    pub fn truncate(&mut self, n: usize) {
        while self.text.len() > n.max(1) {
            let i = self.text.len() - 1;
            let key = pair(self.text[i - 1], self.text[i]);
            if let Some(v) = self.places.get_mut(&key) {
                if v.last() == Some(&(i as u32)) {
                    v.pop();
                }
                if v.is_empty() {
                    self.places.remove(&key);
                }
            }
            self.text.pop();
        }
        if n == 0 {
            self.text.clear();
        }
    }

    /// The tokens after its text
    pub fn extend(&mut self, toks: &[u32]) {
        for &t in toks {
            self.text.push(t);
            let i = self.text.len() - 1;
            if i >= 1 {
                self.places.entry(pair(self.text[i - 1], t)).or_default().push(i as u32);
            }
        }
    }

    pub fn len(&self) -> usize {
        self.text.len()
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// The next token after its text and then `branch`: each earlier place of the last pair votes for the token that
    /// followed it, by the square of how far the match goes back
    pub fn ask(&self, branch: &[u32]) -> Option<Vote> {
        let n = self.text.len() + branch.len();
        if n < 2 {
            return None;
        }
        let tok = |i: usize| if i < self.text.len() { self.text[i] } else { branch[i - self.text.len()] };
        let places = self.places.get(&pair(tok(n - 2), tok(n - 1)))?;
        let mut votes: Vec<(u32, f32)> = Vec::new();
        let (mut all, mut longest, mut count) = (0f32, 0usize, 0usize);
        for &at in places.iter().rev() {
            let at = at as usize;
            if at + 1 >= self.text.len() {
                continue;
            }
            let mut len = 2;
            while len < REACH && at >= len && n > len && self.text[at - len] == tok(n - 1 - len) {
                len += 1;
            }
            let w = (len * len) as f32;
            match votes.iter_mut().find(|v| v.0 == self.text[at + 1]) {
                Some(v) => v.1 += w,
                None => votes.push((self.text[at + 1], w)),
            }
            all += w;
            longest = longest.max(len);
            count += 1;
            if count >= PLACES {
                break;
            }
        }
        let best = votes.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1))?;
        Some(Vote { tok: best.0, share: best.1 / all, len: longest, count })
    }
}

/// A tree's node: its token, its parent (-1: the root, the committed token not fed yet), its depth
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub tok: u32,
    pub parent: i32,
    pub depth: u32,
}

/// A node's drawn child: its token and the distribution it was drawn from
pub type Drawn = (u32, Vec<(u32, f32)>);

/// A draft tree: nodes in order (parents first, so a path's indices ascend); `drawn[u]`: node u's first child drawn
/// from the distribution given (sampling-exact acceptance), its token
#[derive(Clone, Debug, Default)]
pub struct Tree {
    pub nodes: Vec<Node>,
    pub drawn: Vec<Option<Drawn>>,
}

impl Tree {
    /// The child of `u` with token `tok`
    pub fn child(&self, u: usize, tok: u32) -> Option<usize> {
        (u + 1..self.nodes.len()).find(|&c| self.nodes[c].parent == u as i32 && self.nodes[c].tok == tok)
    }

    /// The rows' tokens
    pub fn tokens(&self) -> Vec<u32> {
        self.nodes.iter().map(|n| n.tok).collect()
    }

    /// The table the silo's tree kernels read: [32] depths, then [32][32] ancestors (node r's at depth k)
    pub fn table(&self) -> Vec<i32> {
        let mut t = vec![0i32; MAX_NODES + MAX_NODES * MAX_NODES];
        for (r, n) in self.nodes.iter().enumerate() {
            t[r] = n.depth as i32;
            let mut u = r as i32;
            while u >= 0 {
                let d = self.nodes[u as usize].depth as usize;
                t[MAX_NODES + r * MAX_NODES + d] = u;
                u = self.nodes[u as usize].parent;
            }
        }
        t
    }

    /// The depths, a row each
    pub fn depths(&self) -> Vec<i32> {
        self.nodes.iter().map(|n| n.depth as i32).collect()
    }
}

/// Who prices a node's children: the selector's softmax with the echo mixed in (`Soft`), or Sneo's fitted planner
/// (`Net`: `weigh`, the network in odds.rs)
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Plan {
    Soft,
    Net,
}

/// How trees are built
#[derive(Clone, Debug)]
pub struct Opts {
    /// the most nodes (the root counted)
    pub nodes: usize,
    /// past 16 nodes, a node is added only if its value is at least this (the products' cost steps up there; unless
    /// `floors`)
    pub floor16: f32,
    /// the sampling temperature (0: greedy - fixed children only)
    pub temp: f32,
    /// the echo's candidates (off: the lattice's alone)
    pub echo: bool,
    /// how fast the echo's weight rises with the match's length: w = 1 - base^(len - 1)
    pub echo_base: f32,
    /// the echo's token at the larger of its own chance (by its match's length) and the lattice's, from a pair on (else
    /// blended in: the lattice's scaled by 1 - w, from 3 tokens on)
    pub echo_max: bool,
    /// who prices the children
    pub plan: Plan,
    /// at 8, 16 and 24 nodes the tree grows on only for a next node worth more than these (the floor16 rule when None)
    pub floors: Option<[f32; 3]>,
    /// the target's recent entropy (nats), the planner's doubt
    pub doubt: f32,
    /// measured costs (ms): a step's fixed part (the draft) and a verify pass of 1, 2-8, 9-16, 17-24 and 25-32 rows. Given,
    /// the tree is grown to `nodes` and cut where the tokens it is expected to keep a millisecond are most (the floors
    /// unused)
    pub costs: Option<(f32, [f32; 5])>,
    /// the nodes reordered after growth: the line of first children from the root first (node k at depth k), then the rest
    /// in their order (`line_first`)
    pub line_first: bool,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts { nodes: 16, floor16: 0.02, temp: 0.0, echo: true, echo_base: 0.7, echo_max: false, plan: Plan::Soft, floors: None, doubt: 0.3, costs: None, line_first: true }
    }
}

/// The node count where a best-first tree with these node values (`reach[i]`: the chance the walk reaches node i, the
/// root's one) keeps the most tokens a millisecond: (1 + the reaches of nodes 1..n) / (fixed + pass(n)), with n where a
/// step of the costs ends (its most rows) or at the last node
pub fn cut(reach: &[f32], fixed: f32, pass: &[f32; 5]) -> usize {
    let tier = |n: usize| if n <= 1 { 0 } else { n.div_ceil(8).min(4) };
    let (mut best, mut best_rate) = (1usize, f32::NEG_INFINITY);
    let mut kept = 1.0f32;
    for n in 1..=reach.len() {
        if n > 1 {
            kept += reach[n - 1];
        }
        // only where the next node would start a dearer step (or the tree ends): within a step more rows cost nothing
        if n < reach.len() && tier(n + 1) == tier(n) {
            continue;
        }
        let rate = kept / (fixed + pass[tier(n)]).max(1e-3);
        if rate > best_rate {
            best = n;
            best_rate = rate;
        }
    }
    best
}

/// The longest echo match the planner's inputs count (Sneo's, what its network was fitted on)
const PLAN_REACH: usize = 24;

/// Sneo's planner (drafttree.h's DraftPlanner::weigh; MIT, see odds.rs; our own code): the chance the target takes each
/// child of a node at `depth` with token `tok` - the 16 candidates of the lattice's row `depth` and the echo's word - from
/// the network on each candidate's 15 inputs (its log-probability among the row's scores at `heat`, its rank, the row's
/// spread, the node's depth, whether its token was its own row's candidate (`own`), the echo's vote, the target's recent
/// entropy `doubt`) plus one for "something else"; the chances normalized over all of them, best first. None: a lattice
/// row it does not take (not 16 candidates, past the 15 rows it was fitted on, a missing candidate)
#[allow(clippy::too_many_arguments)]
pub fn weigh(l: &Lattice, b: &Books, depth: usize, tok: u32, own: bool, vote: Option<Vote>, heat: f32, doubt: f32) -> Option<Vec<(u32, f32)>> {
    use crate::odds::{net, INPUTS};
    const WIDE: usize = 16;
    if l.k != WIDE || depth >= l.rows.min(15) {
        return None;
    }
    let first = own || depth == 0;
    // the scores after the node's token; a token its row did not offer: the mean over that row's candidates as
    // predecessors (as the network was fitted)
    let s: Vec<f32> = if first {
        l.scores(b, depth, tok)
    } else {
        let mut acc = vec![0f32; WIDE];
        for j in 0..WIDE {
            let pj = l.cands[(depth - 1) * l.k + j].max(0) as u32;
            for (a, x) in acc.iter_mut().zip(l.scores(b, depth, pj)) {
                *a += x / WIDE as f32;
            }
        }
        acc
    };
    if s.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let ids: Vec<u32> = l.cands[depth * l.k..(depth + 1) * l.k].iter().map(|&c| c as u32).collect();
    let heat = heat.max(1e-3) as f64;
    let top0 = s.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = s.iter().map(|&x| ((x as f64 - top0) / heat).exp()).sum();
    let logs: Vec<f64> = s.iter().map(|&x| (x as f64 - top0) / heat - sum.ln()).collect();
    let spread: f64 = -logs.iter().map(|lg| lg * lg.exp()).sum::<f64>();
    let top = -sum.ln();
    let (word, share, len, count) = vote.map_or((None, 0.0, 0usize, 0usize), |v| (Some(v.tok), v.share, v.len.min(PLAN_REACH), v.count));
    // the echo's word: its candidate's index, WIDE when not a candidate (an extra child)
    let said = word.map(|w| ids.iter().position(|&x| x == w).unwrap_or(WIDE));
    let mut x = [0f32; INPUTS];
    x[0] = depth as f32 / 15.0;
    x[1] = if depth == 0 { 1.0 } else { 0.0 };
    x[2] = if first { 1.0 } else { 0.0 };
    x[3] = len as f32 / PLAN_REACH as f32;
    x[4] = share;
    x[5] = (count as f32).ln_1p() / 4.0;
    x[6] = spread as f32 / 2.0;
    x[7] = doubt / 2.0;
    let n = if said == Some(WIDE) { WIDE + 1 } else { WIDE };
    let mut out: Vec<(u32, f64)> = Vec::with_capacity(n);
    let mut all = 0f64;
    // candidates 0..WIDE, the echo's extra word (index WIDE when there), then the rest (index n)
    for k in 0..=n {
        let rest = k == n;
        let extra = !rest && k == WIDE;
        let lg = if rest { -2.0 } else if extra { -6.0 } else { logs[k].max(-12.0) };
        x[8] = if rest { 0.0 } else { (lg / 4.0) as f32 };
        x[9] = if rest { 0.0 } else { ((lg - top) / 4.0) as f32 };
        x[10] = if rest || extra { 0.0 } else { lg.exp() as f32 };
        x[11] = if !rest && said == Some(k) { 1.0 } else { 0.0 };
        x[12] = if rest || extra { 0.0 } else { k as f32 / 16.0 };
        x[13] = if extra { 1.0 } else { 0.0 };
        x[14] = if rest { 1.0 } else { 0.0 };
        let hope = (lg + net(&x)[0] as f64).exp();
        all += hope;
        if !rest {
            out.push((if extra { word.unwrap_or(0) } else { ids[k] }, hope));
        }
    }
    let mut est: Vec<(u32, f32)> = Vec::with_capacity(out.len());
    for (t, h) in out {
        // (a token offered twice: its chances together)
        match est.iter_mut().find(|e| e.0 == t) {
            Some(e) => e.1 += (h / all) as f32,
            None => est.push((t, (h / all) as f32)),
        }
    }
    est.sort_by(|a, b| b.1.total_cmp(&a.1));
    Some(est)
}

/// An offer of a child: (its parent, its token (drawn: none yet), its value, drawn from this distribution)
struct Offer {
    parent: usize,
    tok: Option<u32>,
    value: f32,
    q: Option<Vec<(u32, f32)>>,
}

/// A node's child estimates: the tokens with the chance the target takes each (the selector's softmax mixed with the echo;
/// Plan::Net: the planner's, where it takes the row). `own`: the node's token was a candidate of its own row
#[allow(clippy::too_many_arguments)]
fn estimates(lat: Option<&Lattice>, books: Option<&Books>, echo: Option<&Echo>, o: &Opts, depth: usize, tok: u32, own: bool, branch: &[u32]) -> Vec<(u32, f32)> {
    if o.plan == Plan::Net {
        if let (Some(l), Some(b)) = (lat, books) {
            let vote = echo.filter(|_| o.echo).and_then(|e| e.ask(branch));
            let heat = if o.temp > 0.0 { o.temp } else { 1.0 };
            if let Some(est) = weigh(l, b, depth, tok, own, vote, heat, o.doubt) {
                return est;
            }
        }
    }
    let mut est: Vec<(u32, f32)> = Vec::new();
    if let (Some(l), Some(b)) = (lat, books) {
        if depth < l.rows {
            let s = l.scores(b, depth, tok);
            let heat = if o.temp > 0.0 { o.temp } else { 1.0 };
            for (c, p) in softmax(&s, heat).into_iter().enumerate() {
                let t = l.cands[depth * l.k + c];
                if t >= 0 && p > 0.0 && !est.iter().any(|e| e.0 == t as u32) {
                    est.push((t as u32, p));
                }
            }
        }
    }
    let shortest = if o.echo_max { 2 } else { ECHO_MIN };
    if let Some(v) = echo.filter(|_| o.echo).and_then(|e| e.ask(branch)).filter(|v| v.len >= shortest) {
        if o.echo_max {
            // the echo's own chance by its match's length times its share, the token offered at the larger of it and the
            // lattice's (the others untouched)
            let base = match v.len {
                0..=2 => 0.3,
                3 => 0.5,
                4..=5 => 0.65,
                6..=11 => 0.8,
                _ => 0.9,
            };
            let w = base * v.share;
            match est.iter_mut().find(|e| e.0 == v.tok) {
                Some(e) => e.1 = e.1.max(w),
                None => est.push((v.tok, w)),
            }
        } else {
            let w = (1.0 - o.echo_base.powi(v.len as i32 - 1)).clamp(0.0, 0.95) * v.share;
            // (past the lattice's rows the echo alone, as much as it is trusted)
            for e in est.iter_mut() {
                e.1 *= 1.0 - w;
            }
            match est.iter_mut().find(|e| e.0 == v.tok) {
                Some(e) => e.1 += w,
                None => est.push((v.tok, w)),
            }
        }
    }
    est.sort_by(|a, b| b.1.total_cmp(&a.1));
    est
}

/// The shortest match the echo offers a child for (a pair alone is common in any text: 2 tokens hurt at a temperature)
const ECHO_MIN: usize = 3;

/// sqrt(sum q^2): a guess of how often a draw from q is accepted (1 for a sure token, 1/4 for 16 equal ones)
fn accept_guess(q: &[(u32, f32)]) -> f32 {
    q.iter().map(|x| x.1 * x.1).sum::<f32>().sqrt()
}

/// A draw from a distribution (as the plain sampler draws: subtract until <= 0)
pub fn draw(p: &[(u32, f32)], u: f32) -> u32 {
    let mut r = u;
    for (i, w) in p {
        r -= w;
        if r <= 0.0 {
            return *i;
        }
    }
    p.last().map_or(0, |x| x.0)
}

/// A tree from `anchor` (the committed token, not fed): best-first over the nodes' offers. Greedy: every child fixed.
/// Sampling: a node's first child is drawn from its estimates (q), the rest fixed. `hist`: the conversation before the
/// anchor (the echo's text); `uniform`: the draws' random numbers
pub fn build(anchor: u32, lat: Option<&Lattice>, books: Option<&Books>, echo: Option<&Echo>, o: &Opts, uniform: &mut dyn FnMut() -> f32) -> Tree {
    let most = o.nodes.clamp(1, MAX_NODES);
    let mut t = Tree { nodes: vec![Node { tok: anchor, parent: -1, depth: 0 }], drawn: vec![None] };
    // a node's reach (the chance the walk gets there), its tokens from the anchor, the tokens its children may take
    let mut reach = vec![1f32];
    let mut branch: Vec<Vec<u32>> = vec![vec![anchor]];
    let mut offers: Vec<Offer> = Vec::new();
    let mut taken: Vec<Vec<u32>> = vec![Vec::new()];
    let sampling = o.temp > 0.0;
    // (the drawn child's distribution: the selector's softmax, whoever prices the fixed children)
    let soft = Opts { plan: Plan::Soft, ..o.clone() };
    let offer = |t: &Tree, u: usize, reach: f32, branch: &[u32], offers: &mut Vec<Offer>| {
        let (depth, tok) = (t.nodes[u].depth as usize, t.nodes[u].tok);
        // whether the node's token was a candidate of its own row (the root: yes)
        let own = depth == 0 || lat.is_some_and(|l| depth - 1 < l.rows && l.cands[(depth - 1) * l.k..depth * l.k].contains(&(tok as i32)));
        let est = estimates(lat, books, echo, o, depth, tok, own, branch);
        if est.is_empty() {
            return;
        }
        // sampling: the drawn child from the selector's softmax alone (an echoed token mixed into q was drawn too often
        // and rejected: tg at temperature 1 fell), the echo's token a fixed child
        let q = if sampling { estimates(lat, books, None, &soft, depth, tok, own, branch) } else { Vec::new() };
        if q.len() > 1 {
            // the distribution a child is drawn from sums to 1 (the selector's softmax loses a repeated candidate's share)
            let tot: f32 = q.iter().map(|x| x.1).sum();
            let q: Vec<(u32, f32)> = q.iter().map(|&(tk, p)| (tk, p / tot)).collect();
            let g = accept_guess(&q);
            // the drawn child first; the fixed ones are worth what the residual leaves
            offers.push(Offer { parent: u, tok: None, value: reach * g, q: Some(q) });
            for (tok, p) in &est {
                offers.push(Offer { parent: u, tok: Some(*tok), value: reach * p * (1.0 - g), q: None });
            }
        } else {
            for (tok, p) in &est {
                offers.push(Offer { parent: u, tok: Some(*tok), value: reach * p, q: None });
            }
        }
    };
    offer(&t, 0, 1.0, &branch[0], &mut offers);
    while t.nodes.len() < most {
        // the best offer whose parent can still take it (a fixed child's token not taken by the drawn one)
        let Some(bi) = offers.iter().enumerate().filter(|(_, x)| x.value > 0.0).max_by(|a, b| a.1.value.total_cmp(&b.1.value)).map(|(i, _)| i) else { break };
        let of = offers.swap_remove(bi);
        let rows = t.nodes.len();
        match (o.floors, o.costs.is_some()) {
            // (measured costs: grown whole, cut below)
            (_, true) => {}
            // a pass's cost steps up every 8 rows: a new step of them only for a node worth its floor
            (Some(f), _) if rows.is_multiple_of(8) && (1..=3).contains(&(rows / 8)) && of.value <= f[rows / 8 - 1] => break,
            (Some(_), _) => {}
            (None, _) if rows >= 16 && of.value < o.floor16 => break,
            (None, _) => {}
        }
        let u = of.parent;
        let (tok, r) = match (&of.q, of.tok) {
            (Some(q), _) => {
                // a node's drawn child: decided before the draw, so the draw is q's
                let d = draw(q, uniform());
                t.drawn[u] = Some((d, q.clone()));
                (d, of.value)
            }
            (None, Some(x)) => (x, of.value),
            _ => continue,
        };
        if taken[u].contains(&tok) {
            continue;
        }
        taken[u].push(tok);
        let depth = t.nodes[u].depth + 1;
        t.nodes.push(Node { tok, parent: u as i32, depth });
        t.drawn.push(None);
        let c = t.nodes.len() - 1;
        reach.push(r);
        let mut b = branch[u].clone();
        b.push(tok);
        branch.push(b);
        taken.push(Vec::new());
        offer(&t, c, r, &branch[c], &mut offers);
    }
    if let Some((fixed, pass)) = &o.costs {
        // the best-first order is a parents-first prefix order: any prefix is a tree. A kept node whose drawn child goes
        // keeps its draw (the token it commits is still distributed as plain sampling's: the walk stops there)
        let n = cut(&reach, *fixed, pass);
        t.nodes.truncate(n);
        t.drawn.truncate(n);
    }
    if o.line_first {
        t = line_first(t);
    }
    t
}

/// The tree with its line of first children (each node's earliest child: the best it was offered) first - node k at depth
/// k, the slots a plain pass gives positions p0 .. p0 + k - then the other nodes in their order (parents still before
/// children). A node's logits do not depend on its row (the tree pass is exact a row); the silo's tree attention stages
/// a block of such rows once (attn.cpp: `chain`), and a step that keeps a prefix of the line moves no rows down
pub fn line_first(t: Tree) -> Tree {
    let n = t.nodes.len();
    let mut line = vec![0usize];
    let mut u = 0;
    while let Some(c) = (u + 1..n).find(|&c| t.nodes[c].parent == u as i32) {
        line.push(c);
        u = c;
    }
    let mut on = vec![false; n];
    for &i in &line {
        on[i] = true;
    }
    let order: Vec<usize> = line.iter().copied().chain((0..n).filter(|&i| !on[i])).collect();
    let mut at = vec![0usize; n];
    for (new, &old) in order.iter().enumerate() {
        at[old] = new;
    }
    let nodes = order.iter().map(|&old| {
        let nd = &t.nodes[old];
        Node { tok: nd.tok, parent: if nd.parent < 0 { -1 } else { at[nd.parent as usize] as i32 }, depth: nd.depth }
    }).collect();
    let drawn = order.iter().map(|&old| t.drawn[old].clone()).collect();
    Tree { nodes, drawn }
}

/// The greedy walk: from the root, each node's argmax (`best[u]`) committed, down into the child it names while there is
/// one. The path's node indices (from 0) and the committed tokens (one more than the path's drafts)
pub fn walk_greedy(t: &Tree, best: &[u32]) -> (Vec<usize>, Vec<u32>) {
    let (mut path, mut out) = (vec![0usize], Vec::new());
    let mut u = 0;
    loop {
        let y = best[u];
        out.push(y);
        match t.child(u, y) {
            Some(c) => {
                path.push(c);
                u = c;
            }
            None => break,
        }
    }
    (path, out)
}

/// One node's committed token at a temperature: its drawn child accepted with min(1, p / q), else a draw from the residual
/// max(0, p - q) (normalized); without a drawn child a draw from p. The token is distributed as p
pub fn choose(p: &[(u32, f32)], drawn: Option<&Drawn>, uniform: &mut dyn FnMut() -> f32) -> u32 {
    let Some((d, q)) = drawn else { return draw(p, uniform()) };
    let pd = p.iter().find(|x| x.0 == *d).map_or(0.0, |x| x.1);
    let qd = q.iter().find(|x| x.0 == *d).map_or(0.0, |x| x.1);
    if qd > 0.0 && (pd >= qd || uniform() < pd / qd) {
        return *d;
    }
    let mut r: Vec<(u32, f32)> = p.iter().map(|&(tok, pv)| (tok, (pv - q.iter().find(|x| x.0 == tok).map_or(0.0, |x| x.1)).max(0.0))).filter(|x| x.1 > 0.0).collect();
    let sum: f32 = r.iter().map(|x| x.1).sum();
    if sum <= 0.0 {
        return draw(p, uniform());
    }
    for x in r.iter_mut() {
        x.1 /= sum;
    }
    draw(&r, uniform())
}

/// The walk at a temperature: each node's token by `choose` from its distribution (`dists[u]`), down into its child
pub fn walk_sample(t: &Tree, dists: &[Vec<(u32, f32)>], uniform: &mut dyn FnMut() -> f32) -> (Vec<usize>, Vec<u32>) {
    let (mut path, mut out) = (vec![0usize], Vec::new());
    let mut u = 0;
    loop {
        let y = choose(&dists[u], t.drawn[u].as_ref(), uniform);
        out.push(y);
        match t.child(u, y) {
            Some(c) => {
                path.push(c);
                u = c;
            }
            None => break,
        }
    }
    (path, out)
}

/// The entropy (nats) of softmax(vals / temp) over a row's 256 likeliest logits (the planner's doubt)
pub fn entropy_top(vals: &[f32], temp: f32) -> f32 {
    let t = temp.max(1e-3) as f64;
    let mx = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let w: Vec<f64> = vals.iter().map(|&v| ((v as f64 - mx) / t).exp()).collect();
    let z: f64 = w.iter().sum();
    (-w.iter().map(|&x| if x > 0.0 { x / z * (x / z).ln() } else { 0.0 }).sum::<f64>()) as f32
}

/// The distribution plain sampling draws from (nextsycl_llm::sampling::dist) from a row's 256 likeliest tokens (in order:
/// a larger logit first, then a lower index) - the same tokens, so the same distribution
pub fn dist_top(ids: &[i32], vals: &[f32], temp: f32, top_p: f32) -> Vec<(u32, f32)> {
    let mx = vals[0];
    let mut p: Vec<(u32, f32)> = ids.iter().zip(vals).map(|(&i, &v)| (i as u32, ((v - mx) / temp).exp())).collect();
    let sum: f32 = p.iter().map(|x| x.1).sum();
    let mut acc = 0.0;
    let mut keep = p.len();
    for (n, x) in p.iter_mut().enumerate() {
        x.1 /= sum;
        acc += x.1;
        if acc >= top_p {
            keep = n + 1;
            break;
        }
    }
    p.truncate(keep);
    let total: f32 = p.iter().map(|x| x.1).sum();
    for x in p.iter_mut() {
        x.1 /= total;
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn f(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u64 << 24) as f32
        }
    }

    fn books(vocab: usize, rank: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
        let mut r = Lcg(seed);
        let mut mk = || -> Vec<u8> {
            (0..vocab * rank).flat_map(|_| ((((r.f() - 0.5) * 2.0).to_bits() >> 16) as u16).to_le_bytes()).collect()
        };
        (mk(), mk())
    }

    #[test]
    fn choose_is_distributed_as_p() {
        // a drawn child from q, accepted with min(1, p / q), the residual on rejection: the committed token is p's
        let p = vec![(1u32, 0.5f32), (2, 0.3), (3, 0.15), (4, 0.05)];
        let q = vec![(2u32, 0.6f32), (5, 0.3), (1, 0.1)];
        let mut r = Lcg(7);
        let n = 400_000;
        let mut count = HashMap::new();
        for _ in 0..n {
            let d = draw(&q, r.f());
            let y = choose(&p, Some(&(d, q.clone())), &mut || r.f());
            *count.entry(y).or_insert(0usize) += 1;
        }
        for (tok, pv) in &p {
            let got = *count.get(tok).unwrap_or(&0) as f32 / n as f32;
            assert!((got - pv).abs() < 0.005, "token {tok}: {got} vs {pv}");
        }
        assert_eq!(count.get(&5), None, "a token p does not have");
    }

    #[test]
    fn greedy_walk_is_the_argmax_line() {
        // root 10 -> children 11, 12; 11 -> 13. The target's argmaxes: after 10: 11, after 11: 13, after 13: 99
        let t = Tree {
            nodes: vec![Node { tok: 10, parent: -1, depth: 0 }, Node { tok: 12, parent: 0, depth: 1 }, Node { tok: 11, parent: 0, depth: 1 },
                        Node { tok: 13, parent: 2, depth: 2 }],
            drawn: vec![None; 4],
        };
        let best = [11u32, 0, 13, 99];
        let (path, out) = walk_greedy(&t, &best);
        assert_eq!(path, vec![0, 2, 3]);
        assert_eq!(out, vec![11, 13, 99]);
        let tab = t.table();
        assert_eq!(&tab[..4], &[0, 1, 1, 2]);
        // node 3's ancestors: 0 at depth 0, 2 at depth 1, itself at 2
        assert_eq!(&tab[MAX_NODES + 3 * MAX_NODES..MAX_NODES + 3 * MAX_NODES + 3], &[0, 2, 3]);
    }

    #[test]
    fn echo_follows_a_repeated_span() {
        let mut e = Echo::default();
        let text: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 1, 2, 3];
        e.extend(&text);
        let v = e.ask(&[]).unwrap();
        assert_eq!(v.tok, 4);
        assert!(v.len >= 3);
        // through a branch: after ..., 3, 4 comes 5
        assert_eq!(e.ask(&[4]).unwrap().tok, 5);
        // a rollback drops the places past it
        e.truncate(8);
        assert_eq!(e.len(), 8);
        assert_eq!(e.ask(&[]), None);
        e.extend(&[2, 3]);
        assert_eq!(e.ask(&[]).unwrap().tok, 4);
    }

    #[test]
    fn walk_matches_the_engines_greedy_walk() {
        // the lattice's walk is the line drafts were made of before (engine::walk's arithmetic)
        let (vocab, rank, k, rows) = (64, 8, 4, 5);
        let (prev, next) = books(vocab, rank, 3);
        let b = Books { prev: &prev, next: &next, rank };
        let mut r = Lcg(11);
        let l = Lattice {
            cands: (0..rows * k).map(|i| (((i / k) * 5 + (i % k) * 13) % vocab) as i32).collect(),
            unary: (0..rows * k).map(|_| r.f() * 4.0).collect(),
            gate: (0..rows * rank).map(|_| r.f() - 0.5).collect(),
            rows,
            k,
            rank,
        };
        let w = l.walk(&b, 5);
        assert_eq!(w.len(), rows);
        // along that line, each node's likeliest child (greedy: the selector's softmax at heat 1) is the walk's next token
        let o = Opts { echo: false, ..Default::default() };
        let mut pred = 5;
        for (d, &x) in w.iter().enumerate() {
            let est = estimates(Some(&l), Some(&b), None, &o, d, pred, true, &[]);
            assert_eq!(est[0].0, x, "row {d}");
            pred = x;
        }
    }

    #[test]
    fn builder_keeps_parents_first_and_the_cap() {
        let (vocab, rank, k, rows) = (64, 8, 6, 15);
        let (prev, next) = books(vocab, rank, 5);
        let b = Books { prev: &prev, next: &next, rank };
        let mut r = Lcg(13);
        let l = Lattice {
            cands: (0..rows * k).map(|i| (((i / k) * 5 + (i % k) * 13) % vocab) as i32).collect(),
            unary: (0..rows * k).map(|_| r.f() * 2.0).collect(),
            gate: (0..rows * rank).map(|_| r.f() - 0.5).collect(),
            rows,
            k,
            rank,
        };
        for temp in [0.0, 1.0] {
            let o = Opts { nodes: 32, floor16: 0.0, temp, ..Default::default() };
            let t = build(1, Some(&l), Some(&b), None, &o, &mut || r.f());
            assert!(t.nodes.len() <= 32);
            for (i, n) in t.nodes.iter().enumerate().skip(1) {
                assert!((n.parent as usize) < i);
                assert_eq!(n.depth, t.nodes[n.parent as usize].depth + 1);
            }
            // siblings differ
            for i in 1..t.nodes.len() {
                for j in i + 1..t.nodes.len() {
                    assert!(t.nodes[i].parent != t.nodes[j].parent || t.nodes[i].tok != t.nodes[j].tok);
                }
            }
        }
    }

    #[test]
    fn planner_prices_a_rows_candidates() {
        // a lattice of 16 candidates a row: the planner's chances are a sub-distribution (the rest: something else), best
        // first, the echo's word an extra child when the row lacks it; the tree with its floors stays within the cap
        let (vocab, rank, k, rows) = (64, 8, 16, 15);
        let (prev, next) = books(vocab, rank, 9);
        let b = Books { prev: &prev, next: &next, rank };
        let mut r = Lcg(17);
        let l = Lattice {
            cands: (0..rows * k).map(|i| (((i / k) * 3 + (i % k) * 3) % 48) as i32).collect(),
            unary: (0..rows * k).map(|_| r.f() * 6.0).collect(),
            gate: (0..rows * rank).map(|_| r.f() - 0.5).collect(),
            rows,
            k,
            rank,
        };
        let est = weigh(&l, &b, 0, 5, true, None, 1.0, 0.3).unwrap();
        assert_eq!(est.len(), 16);
        let tot: f32 = est.iter().map(|x| x.1).sum();
        assert!(tot > 0.0 && tot < 1.0, "{tot}");
        assert!(est.windows(2).all(|w| w[0].1 >= w[1].1));
        let vote = Vote { tok: 63, share: 1.0, len: 12, count: 3 };
        let est = weigh(&l, &b, 2, 40, false, Some(vote), 1.0, 0.3).unwrap();
        assert_eq!(est.len(), 17);
        assert!(est.iter().any(|x| x.0 == 63));
        assert!(weigh(&l, &b, 15, 5, true, None, 1.0, 0.3).is_none(), "past the rows it was fitted on");
        let o = Opts { nodes: 32, plan: Plan::Net, floors: Some([0.01, 0.03, 0.05]), echo: false, ..Default::default() };
        let t = build(1, Some(&l), Some(&b), None, &o, &mut || r.f());
        assert!(t.nodes.len() <= 32 && t.nodes.len() > 1);
    }

    #[test]
    fn line_first_puts_node_k_at_depth_k() {
        // root 10 -> 11 (first), 12; 11 -> 13 (first), 14; 12 -> 15; 13 -> 16
        let t = Tree {
            nodes: vec![Node { tok: 10, parent: -1, depth: 0 }, Node { tok: 11, parent: 0, depth: 1 }, Node { tok: 12, parent: 0, depth: 1 },
                        Node { tok: 13, parent: 1, depth: 2 }, Node { tok: 14, parent: 1, depth: 2 }, Node { tok: 15, parent: 2, depth: 2 },
                        Node { tok: 16, parent: 3, depth: 3 }],
            drawn: (0..7).map(|i| Some((i as u32, Vec::new()))).collect(),
        };
        let r = line_first(t.clone());
        assert_eq!(r.tokens(), vec![10, 11, 13, 16, 12, 14, 15]);
        for (k, nd) in r.nodes.iter().enumerate().take(4) {
            assert_eq!(nd.depth as usize, k);
        }
        // parents first, the same edges, the draws with their nodes
        for (i, nd) in r.nodes.iter().enumerate().skip(1) {
            assert!((nd.parent as usize) < i);
            let tp = r.nodes[nd.parent as usize].tok;
            let op = t.nodes.iter().find(|x| x.tok == nd.tok).map(|x| t.nodes[x.parent as usize].tok);
            assert_eq!(Some(tp), op);
        }
        assert_eq!(r.drawn[3].as_ref().map(|d| d.0), Some(6));
        // the walk takes the same tokens either way, along the line without moving rows
        let best_old = [11u32, 13, 15, 16, 0, 0, 99];
        let best_new: Vec<u32> = r.tokens().iter().map(|tk| best_old[t.nodes.iter().position(|x| x.tok == *tk).unwrap()]).collect();
        assert_eq!(walk_greedy(&t, &best_old).1, walk_greedy(&r, &best_new).1);
        assert_eq!(walk_greedy(&r, &best_new).0, vec![0, 1, 2, 3]);
    }

    #[test]
    fn cut_keeps_the_most_tokens_a_millisecond() {
        // 32 nodes worth 0.5 each to 16, then 0.05: the 17..32 step pays only when it costs little
        let reach: Vec<f32> = (0..32).map(|i| if i == 0 { 1.0 } else if i < 16 { 0.5 } else { 0.05 }).collect();
        assert_eq!(cut(&reach, 10.0, &[30.0, 32.0, 34.0, 50.0, 60.0]), 16);
        assert_eq!(cut(&reach, 10.0, &[30.0, 32.0, 34.0, 34.2, 34.4]), 32);
        // a step's rows are cut only at its end (or the last node)
        assert_eq!(cut(&reach[..12], 10.0, &[30.0, 32.0, 34.0, 50.0, 60.0]), 12);
        assert_eq!(cut(&reach[..1], 10.0, &[30.0, 32.0, 34.0, 50.0, 60.0]), 1);
    }

    #[test]
    fn dist_top_is_sampling_dist() {
        let logits: Vec<f32> = (0..1000).map(|i| ((i * 37 % 101) as f32) * 0.05).collect();
        let want = nextsycl_llm::sampling::dist(&logits, 0.8, 0.9).unwrap();
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b)));
        idx.truncate(256);
        let ids: Vec<i32> = idx.iter().map(|&i| i as i32).collect();
        let vals: Vec<f32> = idx.iter().map(|&i| logits[i]).collect();
        let got = dist_top(&ids, &vals, 0.8, 0.9);
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(&want) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-6);
        }
    }
}
