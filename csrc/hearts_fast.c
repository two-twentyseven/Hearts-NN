/*
 * hearts_fast: bitboard Hearts engine, perfect-information encoder, Zobrist
 * hashing and exact solvers, exposed to Python as ``hearts.perfect._fast``.
 *
 * Card ids follow hearts.cards.Card.card_id: suit_index * 13 + rank_index with
 * suits clubs(0), diamonds(1), hearts(2), spades(3) and ranks two(0) .. ace(12).
 *
 * Rules mirror hearts.rules exactly (hold rounds, 13 points for the queen of
 * spades, 1 per heart, shooting the moon gives the other three 26 each, no
 * jack of diamonds, hearts may not be led until broken unless the hand is all
 * hearts, no point card on the first trick unless forced).
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#define NP 4
#define DECK 52
#define HAND 13
#define NUM_LOCATIONS 12
#define MOON 26

#define SUIT_MASK(s) (((uint64_t)0x1FFF) << (13 * (s)))
#define CLUBS 0
#define DIAMONDS 1
#define HEARTS 2
#define SPADES 3
#define HEARTS_MASK SUIT_MASK(HEARTS)
#define TWO_CLUBS 0
#define QS 49
#define QS_MASK ((uint64_t)1 << QS)
#define POINT_MASK (HEARTS_MASK | QS_MASK)

/* Global feature layout: first 18 entries equal hearts.perfect.encode (v1). */
#define G_ROUND_POINTS 0
#define G_GAME_POINTS 4
#define G_LEADER 8
#define G_MY_POSITION 12
#define G_HEARTS_BROKEN 16
#define G_TRICK_NUMBER 17
#define GLOBAL_DIM_V1 18
/* v2 extension. The objective is not an input: search applies the regime utility
 * matrix to the 4-seat value. Hearts/queen counts, hand sizes and moon-alive
 * flags are functions of the location vector and the round-point slots above.
 * Led suit, current winner and trick points stay, because a flat MLP does not
 * cheaply recover trick-taking from card-id one-hots. */
#define G_LED_SUIT 18     /* 4: one-hot led suit (zeros when leading) */
#define G_WINNING 22      /* 4: one-hot relative seat currently winning the trick */
#define G_TRICK_POINTS 26 /* 1: points on the current trick / 26 */
#define GLOBAL_DIM_V2 27

#define REGIME_SELF_INTEREST 0
#define REGIME_VERSUS 1

typedef struct {
    uint64_t hands[NP];
    uint64_t taken[NP];
    uint8_t trick[NP]; /* card ids in play order */
    uint8_t trick_len;
    uint8_t leader;
    uint8_t to_move;
    uint8_t hearts_broken;
    uint8_t trick_number; /* 1..13 while playing, 14 when the round is over */
    int16_t scores[NP];   /* match score before this round, encoder only */
} State;

static inline int popcount64(uint64_t x) { return __builtin_popcountll(x); }
static inline int lsb(uint64_t x) { return __builtin_ctzll(x); }
static inline int suit_of(int c) { return c / 13; }

static inline int raw_points_mask(uint64_t m) {
    return popcount64(m & HEARTS_MASK) + ((m & QS_MASK) ? 13 : 0);
}

static inline int round_over(const State *s) { return s->trick_number > HAND; }

static inline uint64_t legal_mask(const State *s) {
    int p = s->to_move;
    uint64_t hand = s->hands[p];
    if (!hand) return 0;
    uint64_t cand = hand;
    if (s->trick_len == 0) {
        if (!s->hearts_broken && (hand & ~HEARTS_MASK)) cand &= ~HEARTS_MASK;
        if (s->trick_number == 1) {
            if (cand & ((uint64_t)1 << TWO_CLUBS)) return (uint64_t)1 << TWO_CLUBS;
            cand &= ~POINT_MASK;
        }
        return cand;
    }
    int led = suit_of(s->trick[0]);
    uint64_t follow = hand & SUIT_MASK(led);
    if (follow) cand = follow;
    if (s->trick_number == 1) {
        int forced = follow ? ((follow & ~POINT_MASK) == 0) : ((hand & ~POINT_MASK) == 0);
        if (!forced) cand &= ~POINT_MASK;
    }
    return cand;
}

static inline int trick_winner_idx(const State *s) {
    int led = suit_of(s->trick[0]);
    int best = 0;
    for (int i = 1; i < s->trick_len; i++) {
        int c = s->trick[i];
        if (suit_of(c) == led && c > s->trick[best]) best = i;
    }
    return best;
}

static inline int seat_at(const State *s, int idx) { return (s->leader + idx) % NP; }

/* Apply a card for the player to move. Caller guarantees legality. */
static inline void apply(State *s, int card) {
    int p = s->to_move;
    s->hands[p] &= ~((uint64_t)1 << card);
    s->trick[s->trick_len++] = (uint8_t)card;
    if (s->trick_len < NP) {
        s->to_move = (uint8_t)((p + 1) % NP);
        return;
    }
    int widx = trick_winner_idx(s);
    int winner = seat_at(s, widx);
    uint64_t cards = 0;
    for (int i = 0; i < NP; i++) {
        cards |= (uint64_t)1 << s->trick[i];
    }
    s->taken[winner] |= cards;
    if (cards & HEARTS_MASK) s->hearts_broken = 1;
    s->trick_len = 0;
    s->trick_number++;
    s->leader = (uint8_t)winner;
    s->to_move = (uint8_t)winner;
}

static void final_scores(const State *s, int out[NP]) {
    int shooter = -1;
    for (int p = 0; p < NP; p++) {
        out[p] = raw_points_mask(s->taken[p]);
        if (popcount64(s->taken[p] & HEARTS_MASK) == 13 && (s->taken[p] & QS_MASK)) shooter = p;
    }
    if (shooter >= 0) {
        for (int p = 0; p < NP; p++) out[p] = (p == shooter) ? 0 : MOON;
    }
}

/* ------------------------------------------------------------------ zobrist */

static uint64_t Z_CARD_LOC[DECK][NUM_LOCATIONS]; /* absolute seat locations */
static uint64_t Z_TRICK_SLOT[NP][DECK];
static uint64_t Z_LEADER[NP];
static uint64_t Z_TO_MOVE[NP];
static uint64_t Z_HEARTS_BROKEN;
static uint64_t Z_POINTS[NP][27];
static uint64_t Z_QS[NP];
static uint64_t Z_HEARTS_COUNT[NP][14];

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void init_zobrist(void) {
    uint64_t seed = 0x5EEDC0FFEE1234ULL;
    for (int c = 0; c < DECK; c++)
        for (int l = 0; l < NUM_LOCATIONS; l++) Z_CARD_LOC[c][l] = splitmix64(&seed);
    for (int i = 0; i < NP; i++)
        for (int c = 0; c < DECK; c++) Z_TRICK_SLOT[i][c] = splitmix64(&seed);
    for (int i = 0; i < NP; i++) Z_LEADER[i] = splitmix64(&seed);
    for (int i = 0; i < NP; i++) Z_TO_MOVE[i] = splitmix64(&seed);
    Z_HEARTS_BROKEN = splitmix64(&seed);
    for (int i = 0; i < NP; i++)
        for (int v = 0; v < 27; v++) Z_POINTS[i][v] = splitmix64(&seed);
    for (int i = 0; i < NP; i++) Z_QS[i] = splitmix64(&seed);
    for (int i = 0; i < NP; i++)
        for (int v = 0; v < 14; v++) Z_HEARTS_COUNT[i][v] = splitmix64(&seed);
}

/* Full hash: every card's exact location (what the network sees). */
static uint64_t hash_full(const State *s) {
    uint64_t h = Z_LEADER[s->leader] ^ Z_TO_MOVE[s->to_move];
    if (s->hearts_broken) h ^= Z_HEARTS_BROKEN;
    for (int p = 0; p < NP; p++) {
        uint64_t m = s->hands[p];
        while (m) { int c = lsb(m); m &= m - 1; h ^= Z_CARD_LOC[c][p]; }
        m = s->taken[p];
        while (m) { int c = lsb(m); m &= m - 1; h ^= Z_CARD_LOC[c][8 + p]; }
    }
    for (int i = 0; i < s->trick_len; i++) h ^= Z_TRICK_SLOT[i][s->trick[i]];
    return h;
}

/* Solver hash: hands, current trick, leader, hearts broken, and only what the
 * future depends on from the taken piles (hearts count and queen per seat). */
static uint64_t hash_solver(const State *s) {
    uint64_t h = Z_LEADER[s->leader] ^ Z_TO_MOVE[s->to_move];
    if (s->hearts_broken) h ^= Z_HEARTS_BROKEN;
    for (int p = 0; p < NP; p++) {
        uint64_t m = s->hands[p];
        while (m) { int c = lsb(m); m &= m - 1; h ^= Z_CARD_LOC[c][p]; }
        h ^= Z_HEARTS_COUNT[p][popcount64(s->taken[p] & HEARTS_MASK)];
        if (s->taken[p] & QS_MASK) h ^= Z_QS[p];
    }
    for (int i = 0; i < s->trick_len; i++) h ^= Z_TRICK_SLOT[i][s->trick[i]];
    return h;
}

/* ------------------------------------------------------------------ encoder */

static inline int rel_seat(int seat, int acting) { return ((seat - acting) % NP + NP) % NP; }

static void encode_state(const State *s, int acting, int regime, int target,
                         int8_t *loc, float *g) {
    (void)regime; /* objective lives in the search utility matrix, not the net */
    (void)target;
    for (int c = 0; c < DECK; c++) loc[c] = -1;
    for (int p = 0; p < NP; p++) {
        int rel = rel_seat(p, acting);
        uint64_t m = s->hands[p];
        while (m) { int c = lsb(m); m &= m - 1; loc[c] = (int8_t)(0 * NP + rel); }
        m = s->taken[p];
        while (m) { int c = lsb(m); m &= m - 1; loc[c] = (int8_t)(2 * NP + rel); }
    }
    for (int i = 0; i < s->trick_len; i++) {
        loc[s->trick[i]] = (int8_t)(1 * NP + rel_seat(seat_at(s, i), acting));
    }
    for (int i = 0; i < GLOBAL_DIM_V2; i++) g[i] = 0.0f;
    int trick_points = 0;
    for (int i = 0; i < s->trick_len; i++) {
        int c = s->trick[i];
        if (c == QS) trick_points += 13; else if (suit_of(c) == HEARTS) trick_points += 1;
    }
    for (int p = 0; p < NP; p++) {
        int rel = rel_seat(p, acting);
        int hearts = popcount64(s->taken[p] & HEARTS_MASK);
        int qs = (s->taken[p] & QS_MASK) ? 1 : 0;
        g[G_ROUND_POINTS + rel] = (float)(hearts + 13 * qs) / 26.0f;
        g[G_GAME_POINTS + rel] = (float)s->scores[p] / 100.0f;
    }
    int leader_rel = rel_seat(s->leader, acting);
    g[G_LEADER + leader_rel] = 1.0f;
    g[G_MY_POSITION + ((NP - leader_rel) % NP)] = 1.0f;
    g[G_HEARTS_BROKEN] = s->hearts_broken ? 1.0f : 0.0f;
    int tn = s->trick_number < 1 ? 1 : (s->trick_number > HAND ? HAND : s->trick_number);
    g[G_TRICK_NUMBER] = (float)(tn - 1) / (float)(HAND - 1);
    if (s->trick_len > 0) {
        g[G_LED_SUIT + suit_of(s->trick[0])] = 1.0f;
        g[G_WINNING + rel_seat(seat_at(s, trick_winner_idx(s)), acting)] = 1.0f;
    }
    g[G_TRICK_POINTS] = (float)trick_points / 26.0f;
}

/* ------------------------------------------------------------------ solvers */

/* Rank-equivalence move reduction: among the mover's legal cards of one suit,
 * cards with no live card (in any hand or on the current trick) between them
 * are interchangeable, except that the queen of spades is always distinct. */
static inline uint64_t live_cards(const State *s) {
    uint64_t live = s->hands[0] | s->hands[1] | s->hands[2] | s->hands[3];
    for (int i = 0; i < s->trick_len; i++) live |= (uint64_t)1 << s->trick[i];
    return live;
}

static inline uint64_t reduce_moves(const State *s, uint64_t legal) {
    uint64_t live = live_cards(s);
    uint64_t out = 0;
    for (int suit = 0; suit < NP; suit++) {
        uint64_t ls = legal & SUIT_MASK(suit);
        if (!ls) continue;
        uint64_t lv = live & SUIT_MASK(suit);
        /* walk live cards of the suit from low to high; keep the lowest legal
         * card of every run of consecutive live-and-legal cards (QS breaks runs). */
        int prev_legal = 0;
        while (lv) {
            int c = lsb(lv);
            lv &= lv - 1;
            int is_legal = (ls >> c) & 1;
            if (is_legal) {
                if (!prev_legal || c == QS || c - 1 == QS) out |= (uint64_t)1 << c;
                prev_legal = 1;
            } else {
                prev_legal = 0;
            }
        }
    }
    return out;
}

typedef struct {
    uint64_t key;
    int8_t lo, hi;
    uint8_t best;
    uint8_t used;
} TTEntryAB;

typedef struct {
    uint64_t key;
    int8_t v[NP];
    uint8_t best;
    uint8_t used;
} TTEntryMaxN;

typedef struct {
    TTEntryAB *ab;
    TTEntryMaxN *mx;
    size_t mask;
    uint64_t nodes;
    uint64_t node_limit;
    int aborted;
    int target;  /* versus target */
    int root;    /* maxn tie-break seat */
    int regime;
} Solver;

static int tt_bits_default = 22;

static Solver *solver_new(int regime, uint64_t node_limit, int tt_bits) {
    Solver *sv = (Solver *)calloc(1, sizeof(Solver));
    if (!sv) return NULL;
    if (tt_bits <= 0) tt_bits = tt_bits_default;
    size_t n = (size_t)1 << tt_bits;
    sv->mask = n - 1;
    if (regime == REGIME_VERSUS) sv->ab = (TTEntryAB *)calloc(n, sizeof(TTEntryAB));
    else sv->mx = (TTEntryMaxN *)calloc(n, sizeof(TTEntryMaxN));
    if (!sv->ab && !sv->mx) { free(sv); return NULL; }
    sv->node_limit = node_limit;
    sv->regime = regime;
    return sv;
}

static void solver_free(Solver *sv) {
    if (!sv) return;
    free(sv->ab);
    free(sv->mx);
    free(sv);
}

/* Points of ``target`` at the end of the round when the round is over. */
static inline int terminal_target_points(const State *s, int target) {
    int sc[NP];
    final_scores(s, sc);
    return sc[target];
}

/* Fast-forward through forced single-card positions inside the solver. */
static inline uint64_t legal_reduced(const State *s) {
    return reduce_moves(s, legal_mask(s));
}

/* Alpha-beta on target's final points. Target minimizes; everyone else maximizes.
 * Window is [alpha, beta) in integer points; returns the exact value when it is
 * inside the window, otherwise a bound. */
/* Static bounds on the target's final points from the piles taken so far. */
static inline void static_bounds(const State *s, int target, int *lo, int *hi) {
    int taken_total = 0, taken_t = raw_points_mask(s->taken[target]);
    for (int p = 0; p < NP; p++) taken_total += raw_points_mask(s->taken[p]);
    int remaining = MOON - taken_total;
    /* Points sitting on the current trick are decided by this trick's winner; keep them in "remaining". */
    int target_moon_alive = (taken_t == taken_total);
    int attacker_moon_alive = 0;
    for (int p = 0; p < NP; p++)
        if (p != target && raw_points_mask(s->taken[p]) == taken_total) attacker_moon_alive = 1;
    *lo = target_moon_alive ? 0 : taken_t;
    *hi = attacker_moon_alive ? MOON : taken_t + remaining;
}

static int ab_search(Solver *sv, State *s, int alpha, int beta) {
    if (round_over(s)) return terminal_target_points(s, sv->target);
    if (sv->aborted) return 0;
    if (++sv->nodes > sv->node_limit) { sv->aborted = 1; return 0; }

    {
        int slo, shi;
        static_bounds(s, sv->target, &slo, &shi);
        if (slo >= beta) return slo;
        if (shi <= alpha) return shi;
        if (slo == shi) return slo;
    }

    uint64_t key = hash_solver(s) ^ (Z_TO_MOVE[sv->target] * 0x9E37ULL);
    TTEntryAB *e = &sv->ab[key & sv->mask];
    int tt_best = -1;
    if (e->used && e->key == key) {
        if (e->lo == e->hi) return e->lo;
        if (e->lo >= beta) return e->lo;
        if (e->hi <= alpha) return e->hi;
        if (e->lo > alpha) alpha = e->lo;
        if (e->hi < beta) beta = e->hi;
        tt_best = e->best;
    }

    uint64_t moves = legal_reduced(s);
    int mover = s->to_move;
    int maximizing = (mover != sv->target);
    int best = maximizing ? -1 : 100;
    int best_move = -1;
    int a0 = alpha, b0 = beta;

    /* Move ordering: TT move first, then the rest in a fixed order. */
    uint64_t order[14];
    int n = 0;
    if (tt_best >= 0 && (moves >> tt_best) & 1) {
        order[n++] = (uint64_t)1 << tt_best;
        moves &= ~((uint64_t)1 << tt_best);
    }
    /* Maximizers (attackers) try point-heavy/high cards first; the target tries low cards first. */
    if (maximizing) {
        while (moves) {
            int c = 63 - __builtin_clzll(moves);
            moves &= ~((uint64_t)1 << c);
            order[n++] = (uint64_t)1 << c;
        }
    } else {
        while (moves) {
            int c = lsb(moves);
            moves &= moves - 1;
            order[n++] = (uint64_t)1 << c;
        }
    }

    for (int i = 0; i < n; i++) {
        int c = lsb(order[i]);
        State child = *s;
        apply(&child, c);
        int v = ab_search(sv, &child, alpha, beta);
        if (sv->aborted) return 0;
        if (maximizing) {
            if (v > best) { best = v; best_move = c; }
            if (best > alpha) alpha = best;
        } else {
            if (v < best) { best = v; best_move = c; }
            if (best < beta) beta = best;
        }
        if (alpha >= beta) break;
    }

    /* Store bounds. */
    int lo = 0, hi = MOON;
    if (best <= a0) { hi = best; lo = 0; }
    else if (best >= b0) { lo = best; hi = MOON; }
    else { lo = hi = best; }
    if (e->used && e->key == key) {
        if (lo > e->lo) e->lo = (int8_t)lo;
        if (hi < e->hi) e->hi = (int8_t)hi;
    } else {
        e->key = key; e->lo = (int8_t)lo; e->hi = (int8_t)hi; e->used = 1;
    }
    e->best = (uint8_t)(best_move < 0 ? 0 : best_move);
    return best;
}

/* Full-window exact value via a null-window bisection (MTD-style) so the
 * transposition table is used with tight bounds. */
static int ab_exact(Solver *sv, State *s) {
    int lo = 0, hi = MOON;
    /* Binary search over integer values: find v such that search(v-1, v) ... */
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        /* Window [mid, mid+1): returns <= mid if value <= mid else >= mid+1 */
        int v = ab_search(sv, s, mid, mid + 1);
        if (sv->aborted) return 0;
        if (v <= mid) hi = mid; else lo = mid + 1;
    }
    return lo;
}

/* MaxN: each seat minimizes own points minus the table mean (integer key
 * 4 p_i − sum). Ties prefer a moon (round sum 78) over a 26-point split so
 * eating the QS to stop a moon is not chosen when relative cost is equal;
 * then lexicographically smaller vector. `r` is unused (kept as the TT tag). */
static inline int score_sum4(const int *v) { return v[0] + v[1] + v[2] + v[3]; }
static inline int relative_cost_i(const int *v, int p) { return 4 * v[p] - score_sum4(v); }
static inline int maxn_better(const int *a, const int *b, int p, int r) {
    (void)r;
    int ra = relative_cost_i(a, p), rb = relative_cost_i(b, p);
    if (ra != rb) return ra < rb;
    int sa = score_sum4(a), sb = score_sum4(b);
    if (sa != sb) return sa > sb;
    for (int i = 0; i < NP; i++) if (a[i] != b[i]) return a[i] < b[i];
    return 0;
}

static void maxn_search(Solver *sv, State *s, int out[NP]) {
    if (round_over(s)) { final_scores(s, out); return; }
    if (sv->aborted) { out[0] = out[1] = out[2] = out[3] = 0; return; }
    if (++sv->nodes > sv->node_limit) { sv->aborted = 1; out[0] = out[1] = out[2] = out[3] = 0; return; }
    uint64_t key = hash_solver(s) ^ (Z_TO_MOVE[sv->root] * 0x51ULL);
    TTEntryMaxN *e = &sv->mx[key & sv->mask];
    if (e->used && e->key == key) {
        for (int i = 0; i < NP; i++) out[i] = e->v[i];
        return;
    }
    uint64_t moves = legal_reduced(s);
    int p = s->to_move;
    int best[NP];
    int have = 0;
    int best_move = 0;
    while (moves) {
        int c = lsb(moves);
        moves &= moves - 1;
        State child = *s;
        apply(&child, c);
        int v[NP];
        maxn_search(sv, &child, v);
        if (sv->aborted) return;
        if (!have || maxn_better(v, best, p, sv->root)) {
            for (int i = 0; i < NP; i++) best[i] = v[i];
            best_move = c;
            have = 1;
        }
    }
    for (int i = 0; i < NP; i++) out[i] = best[i];
    e->key = key; e->used = 1; e->best = (uint8_t)best_move;
    for (int i = 0; i < NP; i++) e->v[i] = (int8_t)best[i];
}

/* ------------------------------------------------------------- python object */

typedef struct {
    PyObject_HEAD
    State s;
} FastStateObject;

static PyTypeObject FastStateType;

static FastStateObject *new_state_obj(const State *src) {
    FastStateObject *o = PyObject_New(FastStateObject, &FastStateType);
    if (!o) return NULL;
    if (src) o->s = *src; else memset(&o->s, 0, sizeof(State));
    return o;
}

static PyObject *mask_to_list(uint64_t m) {
    PyObject *lst = PyList_New(0);
    if (!lst) return NULL;
    while (m) {
        int c = lsb(m);
        m &= m - 1;
        PyObject *v = PyLong_FromLong(c);
        PyList_Append(lst, v);
        Py_DECREF(v);
    }
    return lst;
}

static int parse_mask_seq(PyObject *seq, uint64_t out[NP]) {
    PyObject *fast = PySequence_Fast(seq, "expected a sequence of 4 ints");
    if (!fast) return -1;
    if (PySequence_Fast_GET_SIZE(fast) != NP) {
        Py_DECREF(fast);
        PyErr_SetString(PyExc_ValueError, "expected 4 entries");
        return -1;
    }
    for (int i = 0; i < NP; i++) {
        out[i] = PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(fast, i));
        if (PyErr_Occurred()) { Py_DECREF(fast); return -1; }
    }
    Py_DECREF(fast);
    return 0;
}

static PyObject *FastState_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"hands", "taken", "trick", "leader", "hearts_broken", "trick_number", "scores", NULL};
    PyObject *hands = NULL, *taken = NULL, *trick = NULL, *scores = NULL;
    int leader = 0, hearts_broken = 0, trick_number = 1;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|OOipiO", kwlist, &hands, &taken, &trick, &leader,
                                     &hearts_broken, &trick_number, &scores))
        return NULL;
    State s;
    memset(&s, 0, sizeof(s));
    if (parse_mask_seq(hands, s.hands) < 0) return NULL;
    if (taken && taken != Py_None && parse_mask_seq(taken, s.taken) < 0) return NULL;
    if (leader < 0 || leader >= NP) { PyErr_SetString(PyExc_ValueError, "leader must be 0..3"); return NULL; }
    s.leader = (uint8_t)leader;
    s.hearts_broken = hearts_broken ? 1 : 0;
    s.trick_number = (uint8_t)trick_number;
    if (trick && trick != Py_None) {
        PyObject *fast = PySequence_Fast(trick, "trick must be a sequence of card ids");
        if (!fast) return NULL;
        Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
        if (n > NP - 1) { Py_DECREF(fast); PyErr_SetString(PyExc_ValueError, "trick has at most 3 cards"); return NULL; }
        for (Py_ssize_t i = 0; i < n; i++) {
            long c = PyLong_AsLong(PySequence_Fast_GET_ITEM(fast, i));
            if (c < 0 || c >= DECK) { Py_DECREF(fast); PyErr_SetString(PyExc_ValueError, "bad card id"); return NULL; }
            s.trick[i] = (uint8_t)c;
        }
        s.trick_len = (uint8_t)n;
        Py_DECREF(fast);
    }
    if (scores && scores != Py_None) {
        PyObject *fast = PySequence_Fast(scores, "scores must be a sequence of 4 ints");
        if (!fast) return NULL;
        if (PySequence_Fast_GET_SIZE(fast) != NP) { Py_DECREF(fast); PyErr_SetString(PyExc_ValueError, "scores needs 4 entries"); return NULL; }
        for (int i = 0; i < NP; i++) s.scores[i] = (int16_t)PyLong_AsLong(PySequence_Fast_GET_ITEM(fast, i));
        Py_DECREF(fast);
    }
    s.to_move = (uint8_t)((s.leader + s.trick_len) % NP);
    /* Validate: no card in two places. */
    uint64_t all = 0;
    for (int p = 0; p < NP; p++) {
        if (all & s.hands[p]) { PyErr_SetString(PyExc_ValueError, "card in two places"); return NULL; }
        all |= s.hands[p];
        if (all & s.taken[p]) { PyErr_SetString(PyExc_ValueError, "card in two places"); return NULL; }
        all |= s.taken[p];
    }
    for (int i = 0; i < s.trick_len; i++) {
        uint64_t b = (uint64_t)1 << s.trick[i];
        if (all & b) { PyErr_SetString(PyExc_ValueError, "card in two places"); return NULL; }
        all |= b;
    }
    FastStateObject *o = (FastStateObject *)type->tp_alloc(type, 0);
    if (!o) return NULL;
    o->s = s;
    return (PyObject *)o;
}

#define SELF ((FastStateObject *)self)

static PyObject *FastState_copy(PyObject *self, PyObject *unused) {
    return (PyObject *)new_state_obj(&SELF->s);
}

static PyObject *FastState_legal_mask(PyObject *self, PyObject *unused) {
    return PyLong_FromUnsignedLongLong(legal_mask(&SELF->s));
}

static PyObject *FastState_legal_moves(PyObject *self, PyObject *unused) {
    return mask_to_list(legal_mask(&SELF->s));
}

static PyObject *FastState_play(PyObject *self, PyObject *arg) {
    long c = PyLong_AsLong(arg);
    if (c < 0 || c >= DECK) { PyErr_SetString(PyExc_ValueError, "bad card id"); return NULL; }
    State *s = &SELF->s;
    if (round_over(s)) { PyErr_SetString(PyExc_ValueError, "round is over"); return NULL; }
    if (!((legal_mask(s) >> c) & 1)) {
        PyErr_Format(PyExc_ValueError, "card %ld is not legal for seat %d", c, s->to_move);
        return NULL;
    }
    FastStateObject *o = new_state_obj(s);
    if (!o) return NULL;
    apply(&o->s, (int)c);
    return (PyObject *)o;
}

static PyObject *FastState_play_inplace(PyObject *self, PyObject *arg) {
    long c = PyLong_AsLong(arg);
    if (c < 0 || c >= DECK) { PyErr_SetString(PyExc_ValueError, "bad card id"); return NULL; }
    State *s = &SELF->s;
    if (round_over(s) || !((legal_mask(s) >> c) & 1)) {
        PyErr_Format(PyExc_ValueError, "card %ld is not legal for seat %d", c, s->to_move);
        return NULL;
    }
    apply(s, (int)c);
    Py_RETURN_NONE;
}

/* Play through every position with exactly one legal move. */
static PyObject *FastState_fast_forward_forced(PyObject *self, PyObject *unused) {
    FastStateObject *o = new_state_obj(&SELF->s);
    if (!o) return NULL;
    while (!round_over(&o->s)) {
        uint64_t m = legal_mask(&o->s);
        if (m & (m - 1)) break; /* more than one bit */
        if (!m) break;
        apply(&o->s, lsb(m));
    }
    return (PyObject *)o;
}

static PyObject *FastState_final_scores(PyObject *self, PyObject *unused) {
    int sc[NP];
    final_scores(&SELF->s, sc);
    return Py_BuildValue("[iiii]", sc[0], sc[1], sc[2], sc[3]);
}

static PyObject *FastState_round_points(PyObject *self, PyObject *unused) {
    const State *s = &SELF->s;
    return Py_BuildValue("[iiii]", raw_points_mask(s->taken[0]), raw_points_mask(s->taken[1]),
                         raw_points_mask(s->taken[2]), raw_points_mask(s->taken[3]));
}

static PyObject *FastState_hash_full(PyObject *self, PyObject *unused) {
    return PyLong_FromUnsignedLongLong(hash_full(&SELF->s));
}

static PyObject *FastState_hash_solver(PyObject *self, PyObject *unused) {
    return PyLong_FromUnsignedLongLong(hash_solver(&SELF->s));
}

static PyObject *FastState_encode(PyObject *self, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"acting", "regime", "target", NULL};
    int acting = -1, regime = REGIME_SELF_INTEREST, target = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|iii", kwlist, &acting, &regime, &target)) return NULL;
    const State *s = &SELF->s;
    if (acting < 0) acting = s->to_move;
    int8_t loc[DECK];
    float g[GLOBAL_DIM_V2];
    encode_state(s, acting, regime, target, loc, g);
    PyObject *bl = PyBytes_FromStringAndSize((const char *)loc, DECK);
    PyObject *bg = PyBytes_FromStringAndSize((const char *)g, sizeof(g));
    if (!bl || !bg) { Py_XDECREF(bl); Py_XDECREF(bg); return NULL; }
    PyObject *t = PyTuple_Pack(2, bl, bg);
    Py_DECREF(bl); Py_DECREF(bg);
    return t;
}

/* Properties */
static PyObject *FastState_get_hands(PyObject *self, void *c) {
    const State *s = &SELF->s;
    return Py_BuildValue("[KKKK]", (unsigned long long)s->hands[0], (unsigned long long)s->hands[1],
                         (unsigned long long)s->hands[2], (unsigned long long)s->hands[3]);
}
static PyObject *FastState_get_taken(PyObject *self, void *c) {
    const State *s = &SELF->s;
    return Py_BuildValue("[KKKK]", (unsigned long long)s->taken[0], (unsigned long long)s->taken[1],
                         (unsigned long long)s->taken[2], (unsigned long long)s->taken[3]);
}
static PyObject *FastState_get_trick(PyObject *self, void *c) {
    const State *s = &SELF->s;
    PyObject *lst = PyList_New(s->trick_len);
    for (int i = 0; i < s->trick_len; i++) PyList_SET_ITEM(lst, i, Py_BuildValue("(ii)", seat_at(s, i), s->trick[i]));
    return lst;
}
static PyObject *FastState_get_trick_cards(PyObject *self, void *c) {
    const State *s = &SELF->s;
    PyObject *lst = PyList_New(s->trick_len);
    for (int i = 0; i < s->trick_len; i++) PyList_SET_ITEM(lst, i, PyLong_FromLong(s->trick[i]));
    return lst;
}
static PyObject *FastState_get_leader(PyObject *self, void *c) { return PyLong_FromLong(SELF->s.leader); }
static PyObject *FastState_get_to_move(PyObject *self, void *c) { return PyLong_FromLong(SELF->s.to_move); }
static PyObject *FastState_get_hearts_broken(PyObject *self, void *c) { return PyBool_FromLong(SELF->s.hearts_broken); }
static PyObject *FastState_get_trick_number(PyObject *self, void *c) { return PyLong_FromLong(SELF->s.trick_number); }
static PyObject *FastState_get_is_over(PyObject *self, void *c) { return PyBool_FromLong(round_over(&SELF->s)); }
static PyObject *FastState_get_scores(PyObject *self, void *c) {
    const State *s = &SELF->s;
    return Py_BuildValue("[iiii]", s->scores[0], s->scores[1], s->scores[2], s->scores[3]);
}
static PyObject *FastState_get_cards_left(PyObject *self, void *c) {
    const State *s = &SELF->s;
    return PyLong_FromLong(popcount64(s->hands[0] | s->hands[1] | s->hands[2] | s->hands[3]));
}
static PyObject *FastState_get_max_hand(PyObject *self, void *c) {
    const State *s = &SELF->s;
    int m = 0;
    for (int p = 0; p < NP; p++) { int n = popcount64(s->hands[p]); if (n > m) m = n; }
    return PyLong_FromLong(m);
}

static PyObject *FastState_richcompare(PyObject *a, PyObject *b, int op) {
    if (!PyObject_TypeCheck(b, &FastStateType) || (op != Py_EQ && op != Py_NE)) Py_RETURN_NOTIMPLEMENTED;
    const State *x = &((FastStateObject *)a)->s, *y = &((FastStateObject *)b)->s;
    int eq = memcmp(x->hands, y->hands, sizeof(x->hands)) == 0 && memcmp(x->taken, y->taken, sizeof(x->taken)) == 0 &&
             x->trick_len == y->trick_len && memcmp(x->trick, y->trick, x->trick_len) == 0 && x->leader == y->leader &&
             x->to_move == y->to_move && x->hearts_broken == y->hearts_broken && x->trick_number == y->trick_number &&
             memcmp(x->scores, y->scores, sizeof(x->scores)) == 0;
    if (op == Py_NE) eq = !eq;
    if (eq) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

static Py_hash_t FastState_hash(PyObject *self) {
    uint64_t h = hash_full(&SELF->s);
    Py_hash_t r = (Py_hash_t)(h >> 1);
    return r == -1 ? -2 : r;
}

static PyObject *FastState_reduce(PyObject *self, PyObject *unused) {
    const State *s = &SELF->s;
    PyObject *hands = FastState_get_hands(self, NULL);
    PyObject *taken = FastState_get_taken(self, NULL);
    PyObject *trick = FastState_get_trick_cards(self, NULL);
    PyObject *scores = FastState_get_scores(self, NULL);
    PyObject *args = Py_BuildValue("(OOOiiiO)", hands, taken, trick, (int)s->leader, (int)s->hearts_broken,
                                   (int)s->trick_number, scores);
    Py_DECREF(hands); Py_DECREF(taken); Py_DECREF(trick); Py_DECREF(scores);
    PyObject *r = Py_BuildValue("(OO)", (PyObject *)&FastStateType, args);
    Py_DECREF(args);
    return r;
}

static PyMethodDef FastState_methods[] = {
    {"copy", FastState_copy, METH_NOARGS, "Copy the state."},
    {"legal_mask", FastState_legal_mask, METH_NOARGS, "Legal cards for the player to move as a 52-bit int."},
    {"legal_moves", FastState_legal_moves, METH_NOARGS, "Legal card ids for the player to move (ascending)."},
    {"play", FastState_play, METH_O, "Return a new state after the player to move plays ``card_id``."},
    {"play_inplace", FastState_play_inplace, METH_O, "Apply ``card_id`` to this state."},
    {"fast_forward_forced", FastState_fast_forward_forced, METH_NOARGS, "Copy advanced through forced single-card positions."},
    {"final_scores", FastState_final_scores, METH_NOARGS, "Round scores with the moon rule applied (valid when over)."},
    {"round_points", FastState_round_points, METH_NOARGS, "Raw points taken so far per seat."},
    {"hash_full", FastState_hash_full, METH_NOARGS, "Zobrist hash over every card location (network cache key)."},
    {"hash_solver", FastState_hash_solver, METH_NOARGS, "Zobrist hash over what the remaining play depends on."},
    {"encode", (PyCFunction)FastState_encode, METH_VARARGS | METH_KEYWORDS,
     "encode(acting=-1, regime=0, target=0) -> (bytes int8[52], bytes float32[GLOBAL_DIM])"},
    {"__reduce__", FastState_reduce, METH_NOARGS, "pickle support"},
    {NULL, NULL, 0, NULL}};

static PyGetSetDef FastState_getset[] = {
    {"hands", FastState_get_hands, NULL, "4 hand masks", NULL},
    {"taken", FastState_get_taken, NULL, "4 taken masks", NULL},
    {"trick", FastState_get_trick, NULL, "[(seat, card_id)] in play order", NULL},
    {"trick_cards", FastState_get_trick_cards, NULL, "card ids on the trick", NULL},
    {"leader", FastState_get_leader, NULL, NULL, NULL},
    {"to_move", FastState_get_to_move, NULL, NULL, NULL},
    {"hearts_broken", FastState_get_hearts_broken, NULL, NULL, NULL},
    {"trick_number", FastState_get_trick_number, NULL, NULL, NULL},
    {"is_over", FastState_get_is_over, NULL, NULL, NULL},
    {"scores", FastState_get_scores, NULL, "match scores before this round", NULL},
    {"cards_left", FastState_get_cards_left, NULL, "cards still in hands", NULL},
    {"max_hand", FastState_get_max_hand, NULL, "largest hand size", NULL},
    {NULL, NULL, NULL, NULL, NULL}};

static PyTypeObject FastStateType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "hearts.perfect._fast.FastState",
    .tp_basicsize = sizeof(FastStateObject),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Bitboard Hearts round state.",
    .tp_new = FastState_new,
    .tp_methods = FastState_methods,
    .tp_getset = FastState_getset,
    .tp_richcompare = FastState_richcompare,
    .tp_hash = FastState_hash,
};

/* ------------------------------------------------------------ module funcs */

static int check_state(PyObject *o) {
    if (!PyObject_TypeCheck(o, &FastStateType)) {
        PyErr_SetString(PyExc_TypeError, "expected a FastState");
        return -1;
    }
    return 0;
}

/* encode_many(states, actings, regimes, targets) -> (bytes, bytes) packed rows */
static PyObject *py_encode_many(PyObject *mod, PyObject *args) {
    PyObject *states, *actings, *regimes, *targets;
    if (!PyArg_ParseTuple(args, "OOOO", &states, &actings, &regimes, &targets)) return NULL;
    PyObject *fs = PySequence_Fast(states, "states"), *fa = PySequence_Fast(actings, "actings"),
             *fr = PySequence_Fast(regimes, "regimes"), *ft = PySequence_Fast(targets, "targets");
    if (!fs || !fa || !fr || !ft) { Py_XDECREF(fs); Py_XDECREF(fa); Py_XDECREF(fr); Py_XDECREF(ft); return NULL; }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fs);
    if (PySequence_Fast_GET_SIZE(fa) != n || PySequence_Fast_GET_SIZE(fr) != n || PySequence_Fast_GET_SIZE(ft) != n) {
        Py_DECREF(fs); Py_DECREF(fa); Py_DECREF(fr); Py_DECREF(ft);
        PyErr_SetString(PyExc_ValueError, "length mismatch");
        return NULL;
    }
    PyObject *bl = PyBytes_FromStringAndSize(NULL, n * DECK);
    PyObject *bg = PyBytes_FromStringAndSize(NULL, n * GLOBAL_DIM_V2 * (Py_ssize_t)sizeof(float));
    if (!bl || !bg) { Py_XDECREF(bl); Py_XDECREF(bg); Py_DECREF(fs); Py_DECREF(fa); Py_DECREF(fr); Py_DECREF(ft); return NULL; }
    int8_t *loc = (int8_t *)PyBytes_AS_STRING(bl);
    float *g = (float *)PyBytes_AS_STRING(bg);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *so = PySequence_Fast_GET_ITEM(fs, i);
        if (check_state(so) < 0) { Py_DECREF(bl); Py_DECREF(bg); Py_DECREF(fs); Py_DECREF(fa); Py_DECREF(fr); Py_DECREF(ft); return NULL; }
        const State *s = &((FastStateObject *)so)->s;
        long acting = PyLong_AsLong(PySequence_Fast_GET_ITEM(fa, i));
        long regime = PyLong_AsLong(PySequence_Fast_GET_ITEM(fr, i));
        long target = PyLong_AsLong(PySequence_Fast_GET_ITEM(ft, i));
        if (PyErr_Occurred()) { Py_DECREF(fs); Py_DECREF(fa); Py_DECREF(fr); Py_DECREF(ft); Py_DECREF(bl); Py_DECREF(bg); return NULL; }
        if (acting < 0) acting = s->to_move;
        encode_state(s, (int)acting, (int)regime, (int)target, loc + i * DECK, g + i * GLOBAL_DIM_V2);
    }
    Py_DECREF(fs); Py_DECREF(fa); Py_DECREF(fr); Py_DECREF(ft);
    PyObject *t = PyTuple_Pack(2, bl, bg);
    Py_DECREF(bl); Py_DECREF(bg);
    return t;
}

/* solve_versus(state, target, node_limit=...) -> (value, nodes, complete)
 * value = target's final points under optimal play (target minimizes, others maximize). */
static PyObject *py_solve_versus(PyObject *mod, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"state", "target", "node_limit", "tt_bits", NULL};
    PyObject *so;
    int target;
    unsigned long long node_limit = 50000000ULL;
    int tt_bits = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "Oi|Ki", kwlist, &so, &target, &node_limit, &tt_bits)) return NULL;
    if (check_state(so) < 0) return NULL;
    if (target < 0 || target >= NP) { PyErr_SetString(PyExc_ValueError, "target must be 0..3"); return NULL; }
    Solver *sv = solver_new(REGIME_VERSUS, node_limit, tt_bits);
    if (!sv) return PyErr_NoMemory();
    sv->target = target;
    State s = ((FastStateObject *)so)->s;
    int v;
    Py_BEGIN_ALLOW_THREADS
    v = ab_exact(sv, &s);
    Py_END_ALLOW_THREADS
    PyObject *r = Py_BuildValue("(iKO)", v, (unsigned long long)sv->nodes, sv->aborted ? Py_False : Py_True);
    solver_free(sv);
    return r;
}

/* solve_versus_moves(state, target, node_limit) -> (dict card->value, nodes, complete) */
static PyObject *py_solve_versus_moves(PyObject *mod, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"state", "target", "node_limit", "tt_bits", NULL};
    PyObject *so;
    int target;
    unsigned long long node_limit = 50000000ULL;
    int tt_bits = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "Oi|Ki", kwlist, &so, &target, &node_limit, &tt_bits)) return NULL;
    if (check_state(so) < 0) return NULL;
    if (target < 0 || target >= NP) { PyErr_SetString(PyExc_ValueError, "target must be 0..3"); return NULL; }
    const State *s = &((FastStateObject *)so)->s;
    if (round_over(s)) { PyErr_SetString(PyExc_ValueError, "round is over"); return NULL; }
    Solver *sv = solver_new(REGIME_VERSUS, node_limit, tt_bits);
    if (!sv) return PyErr_NoMemory();
    sv->target = target;
    uint64_t moves = legal_mask(s);
    PyObject *d = PyDict_New();
    int aborted = 0;
    while (moves) {
        int c = lsb(moves);
        moves &= moves - 1;
        State child = *s;
        apply(&child, c);
        int v;
        Py_BEGIN_ALLOW_THREADS
        v = ab_exact(sv, &child);
        Py_END_ALLOW_THREADS
        if (sv->aborted) { aborted = 1; break; }
        PyObject *k = PyLong_FromLong(c), *val = PyLong_FromLong(v);
        PyDict_SetItem(d, k, val);
        Py_DECREF(k); Py_DECREF(val);
    }
    PyObject *r = Py_BuildValue("(OKO)", d, (unsigned long long)sv->nodes, aborted ? Py_False : Py_True);
    Py_DECREF(d);
    solver_free(sv);
    return r;
}

/* solve_maxn(state, root, node_limit) -> ([v0..v3], nodes, complete) */
static PyObject *py_solve_maxn(PyObject *mod, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"state", "root", "node_limit", "tt_bits", NULL};
    PyObject *so;
    int root = -1;
    unsigned long long node_limit = 50000000ULL;
    int tt_bits = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|iKi", kwlist, &so, &root, &node_limit, &tt_bits)) return NULL;
    if (check_state(so) < 0) return NULL;
    State s = ((FastStateObject *)so)->s;
    if (root < 0) root = s.to_move;
    Solver *sv = solver_new(REGIME_SELF_INTEREST, node_limit, tt_bits);
    if (!sv) return PyErr_NoMemory();
    sv->root = root;
    int v[NP];
    Py_BEGIN_ALLOW_THREADS
    maxn_search(sv, &s, v);
    Py_END_ALLOW_THREADS
    PyObject *r = Py_BuildValue("([iiii]KO)", v[0], v[1], v[2], v[3], (unsigned long long)sv->nodes,
                                sv->aborted ? Py_False : Py_True);
    solver_free(sv);
    return r;
}

/* solve_maxn_moves(state, root, node_limit) -> (dict card->[v0..v3], nodes, complete) */
static PyObject *py_solve_maxn_moves(PyObject *mod, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"state", "root", "node_limit", "tt_bits", NULL};
    PyObject *so;
    int root = -1;
    unsigned long long node_limit = 50000000ULL;
    int tt_bits = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|iKi", kwlist, &so, &root, &node_limit, &tt_bits)) return NULL;
    if (check_state(so) < 0) return NULL;
    const State *s = &((FastStateObject *)so)->s;
    if (round_over(s)) { PyErr_SetString(PyExc_ValueError, "round is over"); return NULL; }
    if (root < 0) root = s->to_move;
    Solver *sv = solver_new(REGIME_SELF_INTEREST, node_limit, tt_bits);
    if (!sv) return PyErr_NoMemory();
    sv->root = root;
    uint64_t moves = legal_mask(s);
    PyObject *d = PyDict_New();
    int aborted = 0;
    while (moves) {
        int c = lsb(moves);
        moves &= moves - 1;
        State child = *s;
        apply(&child, c);
        int v[NP];
        Py_BEGIN_ALLOW_THREADS
        maxn_search(sv, &child, v);
        Py_END_ALLOW_THREADS
        if (sv->aborted) { aborted = 1; break; }
        PyObject *k = PyLong_FromLong(c), *val = Py_BuildValue("[iiii]", v[0], v[1], v[2], v[3]);
        PyDict_SetItem(d, k, val);
        Py_DECREF(k); Py_DECREF(val);
    }
    PyObject *r = Py_BuildValue("(OKO)", d, (unsigned long long)sv->nodes, aborted ? Py_False : Py_True);
    Py_DECREF(d);
    solver_free(sv);
    return r;
}

static PyObject *py_reduced_moves(PyObject *mod, PyObject *arg) {
    if (check_state(arg) < 0) return NULL;
    const State *s = &((FastStateObject *)arg)->s;
    return mask_to_list(reduce_moves(s, legal_mask(s)));
}

static PyObject *py_set_tt_bits(PyObject *mod, PyObject *arg) {
    long b = PyLong_AsLong(arg);
    if (b < 10 || b > 28) { PyErr_SetString(PyExc_ValueError, "tt bits must be in 10..28"); return NULL; }
    tt_bits_default = (int)b;
    Py_RETURN_NONE;
}

/* random_playout(state, seed, stop_cards_left) -> state advanced by uniform random legal play
 * until ``cards_left`` <= stop_cards_left (or the round ends). */
static PyObject *py_random_playout(PyObject *mod, PyObject *args) {
    PyObject *so;
    unsigned long long seed;
    int stop;
    if (!PyArg_ParseTuple(args, "OKi", &so, &seed, &stop)) return NULL;
    if (check_state(so) < 0) return NULL;
    FastStateObject *o = new_state_obj(&((FastStateObject *)so)->s);
    if (!o) return NULL;
    uint64_t rs = seed ^ 0xD1B54A32D192ED03ULL;
    while (!round_over(&o->s)) {
        int left = popcount64(o->s.hands[0] | o->s.hands[1] | o->s.hands[2] | o->s.hands[3]);
        if (left <= stop) break;
        uint64_t m = legal_mask(&o->s);
        int n = popcount64(m);
        int k = (int)(splitmix64(&rs) % (uint64_t)n);
        for (int i = 0; i < k; i++) m &= m - 1;
        apply(&o->s, lsb(m));
    }
    return (PyObject *)o;
}

#include "tree.inc"

static PyMethodDef module_methods[] = {
    {"encode_many", py_encode_many, METH_VARARGS, "encode_many(states, actings, regimes, targets) -> (bytes, bytes)"},
    {"solve_versus", (PyCFunction)py_solve_versus, METH_VARARGS | METH_KEYWORDS, "Exact versus(target) value."},
    {"solve_versus_moves", (PyCFunction)py_solve_versus_moves, METH_VARARGS | METH_KEYWORDS, "Exact versus value of every legal root move."},
    {"solve_maxn", (PyCFunction)py_solve_maxn, METH_VARARGS | METH_KEYWORDS, "MaxN value vector."},
    {"solve_maxn_moves", (PyCFunction)py_solve_maxn_moves, METH_VARARGS | METH_KEYWORDS, "MaxN value vector of every legal root move."},
    {"reduced_moves", py_reduced_moves, METH_O, "Legal moves after rank-equivalence reduction."},
    {"set_tt_bits", py_set_tt_bits, METH_O, "Transposition table size (log2 entries)."},
    {"random_playout", py_random_playout, METH_VARARGS, "Uniform random play until a card count is reached."},
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef moduledef = {PyModuleDef_HEAD_INIT, "_fast", "Bitboard Hearts engine and exact solvers", -1, module_methods};

PyMODINIT_FUNC PyInit__fast(void) {
    init_zobrist();
    if (PyType_Ready(&FastStateType) < 0) return NULL;
    if (PyType_Ready(&SearchTreeType) < 0) return NULL;
    PyObject *m = PyModule_Create(&moduledef);
    if (!m) return NULL;
    Py_INCREF(&FastStateType);
    if (PyModule_AddObject(m, "FastState", (PyObject *)&FastStateType) < 0) { Py_DECREF(&FastStateType); Py_DECREF(m); return NULL; }
    Py_INCREF(&SearchTreeType);
    if (PyModule_AddObject(m, "SearchTree", (PyObject *)&SearchTreeType) < 0) { Py_DECREF(&SearchTreeType); Py_DECREF(m); return NULL; }
    PyModule_AddIntConstant(m, "GLOBAL_DIM_V1", GLOBAL_DIM_V1);
    PyModule_AddIntConstant(m, "GLOBAL_DIM_V2", GLOBAL_DIM_V2);
    PyModule_AddIntConstant(m, "REGIME_SELF_INTEREST", REGIME_SELF_INTEREST);
    PyModule_AddIntConstant(m, "REGIME_VERSUS", REGIME_VERSUS);
    PyModule_AddIntConstant(m, "G_LED_SUIT", G_LED_SUIT);
    PyModule_AddIntConstant(m, "G_WINNING", G_WINNING);
    PyModule_AddIntConstant(m, "G_TRICK_POINTS", G_TRICK_POINTS);
    return m;
}
