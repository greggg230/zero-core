//! A root-view-only game (`SearchGame::ROOT_VIEW_ONLY`, docs/az.md 93): every search refuses 'mover' leaf values,
//! loudly and naming the setting - `Driver::new` for any network seat (self-play and evaluation), the dynamic tree's
//! `simulate(root_view=false)` - and plays with 'root' as without the declaration. `RootOnlyMull` is `HiddenMull` with
//! the declaration; a game without it (`HiddenMull`) keeps either view.
use super::*;
use crate::dynapi::boxed_game;
use crate::mull_game::HiddenMull;

#[derive(Clone, Debug)]
struct RootOnlyMull(HiddenMull);

impl SearchGame for RootOnlyMull {
    type Spec = ();
    const NAME: &'static str = "hmull_root_only";
    const NUM_ACTIONS: usize = HiddenMull::NUM_ACTIONS;
    const NUM_FEATURES: usize = HiddenMull::NUM_FEATURES;
    const MIN_PLAYERS: usize = 2;
    const MAX_PLAYERS: usize = 2;
    const ROOT_VIEW_ONLY: bool = true;
    fn parse_spec(json: &str) -> Result<(), String> {
        <HiddenMull as SearchGame>::parse_spec(json)
    }
    fn new_game(spec: &(), players: usize, seed: u64) -> Result<Self, String> {
        Ok(RootOnlyMull(<HiddenMull as SearchGame>::new_game(spec, players, seed)?))
    }
    fn num_players(&self) -> usize {
        SearchGame::num_players(&self.0)
    }
    fn to_move(&self) -> Option<usize> {
        SearchGame::to_move(&self.0)
    }
    fn legal_actions(&self, out: &mut Vec<u16>) {
        SearchGame::legal_actions(&self.0, out)
    }
    fn step(&mut self, a: u16, chance: &mut Vec<u64>) -> Result<(), String> {
        SearchGame::step(&mut self.0, a, chance)
    }
    fn result(&self) -> [f32; MAX_SEATS] {
        SearchGame::result(&self.0)
    }
    fn margin(&self, seat: usize) -> f32 {
        SearchGame::margin(&self.0, seat)
    }
    fn score(&self, seat: usize) -> f32 {
        SearchGame::score(&self.0, seat)
    }
    fn determinize(&mut self, viewer: usize, rng: &mut Rng) {
        SearchGame::determinize(&mut self.0, viewer, rng)
    }
    fn encode(&self, viewer: usize, out: &mut [f32]) {
        SearchGame::encode(&self.0, viewer, out)
    }
}

fn seat(view: LeafView, selfplay: bool) -> SeatCfg {
    let mut s = NnSeat::eval(0, 4);
    s.selfplay = selfplay;
    s.leaf_value_view = view;
    SeatCfg::Nn(s)
}

#[test]
fn a_root_view_only_game_refuses_mover_seats_and_plays_root_ones() {
    for selfplay in [false, true] {
        // a mover seat: refused, naming the setting and the game
        let c = cfg(vec![seat(LeafView::Mover, selfplay)], vec![vec![0, 0]; 4], &[("m", KeyKind::Nn)]);
        let e = Driver::<RootOnlyMull>::new(c).err().expect("a 'mover' seat of a root-view-only game is refused");
        assert!(e.contains("leaf_value_view 'mover' refused") && e.contains("hmull_root_only") && e.contains("docs/az.md 93"), "{e}");
        // a root seat beside a mover one (an evaluation match): still refused
        let c = cfg(vec![seat(LeafView::Root, selfplay), seat(LeafView::Mover, selfplay)], vec![vec![0, 1]; 4], &[("m", KeyKind::Nn)]);
        assert!(Driver::<RootOnlyMull>::new(c).is_err());
        // root seats: the games play
        let mut c = cfg(vec![seat(LeafView::Root, selfplay)], vec![vec![0, 0]; 20], &[("m", KeyKind::Nn)]);
        c.seed = 3;
        let mut d = Driver::<RootOnlyMull>::new(c).unwrap();
        let mut done = 0;
        while let Some(b) = d.next_batch(true).unwrap() {
            answer(&mut d, &b);
            done += d.take_results().len();
        }
        done += d.take_results().len();
        assert_eq!(done, 20);
        // the same game without the declaration keeps either view
        let c = cfg(vec![seat(LeafView::Mover, selfplay)], vec![vec![0, 0]; 4], &[("m", KeyKind::Nn)]);
        assert!(Driver::<HiddenMull>::new(c).is_ok());
    }
}

#[test]
fn a_root_view_only_games_tree_refuses_a_mover_walk() {
    let g = boxed_game::<RootOnlyMull>("{}", 2, 5).unwrap();
    assert!(g.info().root_view_only);
    let mut t = g.new_tree(true, 1).unwrap();
    let e = t.simulate(&*g, 1.0, 0, 0.0, false, false).err().expect("simulate(root_view=false) is refused");
    assert!(e.contains("leaf_value_view 'mover' refused") && e.contains("simulate(root_view=False)"), "{e}");
    assert!(t.simulate(&*g, 1.0, 0, 0.0, true, false).unwrap().is_some(), "root view walks");
    let h = boxed_game::<HiddenMull>("{}", 2, 5).unwrap();
    assert!(!h.info().root_view_only);
    let mut t = h.new_tree(true, 1).unwrap();
    assert!(t.simulate(&*h, 1.0, 0, 0.0, false, false).unwrap().is_some(), "a game without the declaration: either view");
}
