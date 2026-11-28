/*
 * C search tree (included from hearts_fast.c; shares State, solvers, FastStateType).
 *
 * Mirrors hearts/perfect/search.py's ``Search`` class exactly: Gumbel Sequential
 * Halving at the root, completed-Q improved policy at interior nodes (or PUCT),
 * utility-matrix regimes, true/solved terminals, forced-move collapse. Randomness
 * (Gumbel / Dirichlet noise) is supplied by Python so runs are reproducible.
 *
 * Protocol:
 *   t = SearchTree(state, U16, kind, target, root_player, **config)
 *   if t.needs_root_eval(): t.set_root_eval(priors52, value4, noise_or_None)
 *   else:                   t.set_root_eval(None, None, None)   # solved / terminal root
 *   while (leaf := t.select()) is not None: t.apply(priors52, value4)
 *   t.result()
 */

#define MAXA 13
#define MAXPATH 64

typedef struct {
    State s;
    int32_t child[MAXA];
    int32_t N[MAXA];
    double P[MAXA];
    double logits[MAXA];
    double W[MAXA][NP];
    double value[NP];
    double value_sum[NP];
    int32_t visits;
    uint8_t actions[MAXA];
    uint8_t n_actions;
    uint8_t to_move;
    uint8_t expanded;
    uint8_t terminal;
    uint8_t solver_failed;
} TNode;

typedef struct {
    PyObject_HEAD
    TNode *nodes;
    int32_t n_nodes, cap;
    int32_t root;
    double U[NP][NP];
    int regime_kind, regime_target, root_player;
    int n_simulations, algorithm /* 0 gumbel, 1 puct */, max_considered, solver_cards, collapse_forced, skip_single, sh_min_visits;
    uint64_t solver_node_limit;
    double c_puct, fpu_reduction, c_visit, c_scale, dirichlet_eps, min_value_gap;
    int sim, done, started;
    int32_t pending;
    int32_t path_node[MAXPATH];
    int8_t path_idx[MAXPATH];
    int path_len;
    double gumbel[MAXA];
    uint8_t considered[MAXA];
    int n_considered;
    int32_t *schedule;
    int schedule_len;
    int32_t N0[MAXA];
    Solver *solver;
    int solver_tt_bits;
    uint64_t solver_calls, solver_nodes;
} TreeObject;

static PyTypeObject SearchTreeType;

static inline double zpts(int pts) { return 1.0 - 2.0 * (double)pts / 26.0; }

static int32_t tree_alloc_node(TreeObject *t, const State *s) {
    if (t->n_nodes == t->cap) {
        int32_t ncap = t->cap ? t->cap * 2 : 1024;
        TNode *nn = (TNode *)realloc(t->nodes, (size_t)ncap * sizeof(TNode));
        if (!nn) return -1;
        t->nodes = nn;
        t->cap = ncap;
    }
    TNode *n = &t->nodes[t->n_nodes];
    memset(n, 0, sizeof(TNode));
    n->s = *s;
    n->to_move = s->to_move;
    for (int i = 0; i < MAXA; i++) n->child[i] = -1;
    return t->n_nodes++;
}

static Solver *tree_solver(TreeObject *t) {
    if (!t->solver) {
        t->solver = solver_new(t->regime_kind == REGIME_VERSUS ? REGIME_VERSUS : REGIME_SELF_INTEREST, 0, t->solver_tt_bits);
        if (!t->solver) return NULL;
        t->solver->target = t->regime_target;
        t->solver->root = t->root_player;
    }
    return t->solver;
}

/* True terminal or solver-solved. Sets node->terminal/value. Returns 1 if known. */
static int tree_leaf_known(TreeObject *t, int32_t ni) {
    TNode *n = &t->nodes[ni];
    if (n->terminal) return 1;
    if (round_over(&n->s)) {
        int sc[NP];
        final_scores(&n->s, sc);
        for (int p = 0; p < NP; p++) n->value[p] = zpts(sc[p]);
        n->terminal = 1;
        return 1;
    }
    if (t->solver_cards <= 0 || n->solver_failed) return 0;
    int left = popcount64(n->s.hands[0] | n->s.hands[1] | n->s.hands[2] | n->s.hands[3]);
    if (left > t->solver_cards) return 0;
    Solver *sv = tree_solver(t);
    if (!sv) return 0;
    sv->aborted = 0;
    sv->node_limit = sv->nodes + t->solver_node_limit;
    uint64_t before = sv->nodes;
    State s = n->s;
    if (t->regime_kind == REGIME_VERSUS) {
        int v = ab_exact(sv, &s);
        t->solver_calls++;
        t->solver_nodes += sv->nodes - before;
        n = &t->nodes[ni];
        if (sv->aborted) { n->solver_failed = 1; return 0; }
        for (int p = 0; p < NP; p++) n->value[p] = zpts(raw_points_mask(n->s.taken[p]));
        n->value[t->regime_target] = zpts(v);
    } else {
        int v[NP];
        maxn_search(sv, &s, v);
        t->solver_calls++;
        t->solver_nodes += sv->nodes - before;
        n = &t->nodes[ni];
        if (sv->aborted) { n->solver_failed = 1; return 0; }
        for (int p = 0; p < NP; p++) n->value[p] = zpts(v[p]);
    }
    n->terminal = 1;
    return 1;
}

static void tree_expand(TreeObject *t, int32_t ni, const float *priors52, const double *value4) {
    TNode *n = &t->nodes[ni];
    uint64_t legal = legal_mask(&n->s);
    int a = 0;
    double sum = 0.0;
    while (legal) {
        int c = lsb(legal);
        legal &= legal - 1;
        n->actions[a] = (uint8_t)c;
        double p = priors52 ? (double)priors52[c] : 1.0;
        if (p < 0) p = 0;
        n->P[a] = p;
        sum += p;
        a++;
    }
    n->n_actions = (uint8_t)a;
    for (int i = 0; i < a; i++) {
        n->P[i] = sum > 0 ? n->P[i] / sum : 1.0 / a;
        double p = n->P[i] > 1e-12 ? n->P[i] : 1e-12;
        n->logits[i] = log(p);
        n->N[i] = 0;
        n->child[i] = -1;
        for (int p2 = 0; p2 < NP; p2++) n->W[i][p2] = 0.0;
    }
    for (int p = 0; p < NP; p++) n->value[p] = value4[p];
    n->expanded = 1;
}

static inline double urow_dot(const double *u, const double *v) {
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2] + u[3] * v[3];
}

/* sigma = (c_visit + maxN) * c_scale * rescale(completed_q) ; writes sigma[a] */
static void tree_completed_sigma(TreeObject *t, const TNode *n, double *sigma) {
    const double *u = t->U[n->to_move];
    int a = n->n_actions;
    double q[MAXA];
    int total = 0, maxn = 0;
    double sum_prior = 0.0, sum_pq = 0.0;
    for (int i = 0; i < a; i++) {
        total += n->N[i];
        if (n->N[i] > maxn) maxn = n->N[i];
        if (n->N[i] > 0) {
            q[i] = urow_dot(u, n->W[i]) / (double)n->N[i];
            sum_prior += n->P[i];
            sum_pq += n->P[i] * q[i];
        }
    }
    double raw = urow_dot(u, n->value);
    double weighted = sum_prior > 1e-12 ? sum_pq / sum_prior : 0.0;
    double mix = (raw + (double)total * weighted) / ((double)total + 1.0);
    double lo = 1e300, hi = -1e300;
    for (int i = 0; i < a; i++) {
        if (n->N[i] == 0) q[i] = mix;
        if (q[i] < lo) lo = q[i];
        if (q[i] > hi) hi = q[i];
    }
    double span = hi - lo;
    if (span < t->min_value_gap) span = t->min_value_gap;  /* tiny differences stay tiny */
    if (span < 1e-8) span = 1e-8;
    double scale = (t->c_visit + (double)maxn) * t->c_scale;
    for (int i = 0; i < a; i++) sigma[i] = scale * (q[i] - lo) / span;
}

static void tree_improved_policy(TreeObject *t, const TNode *n, double *pi) {
    double sigma[MAXA];
    tree_completed_sigma(t, n, sigma);
    int a = n->n_actions;
    double mx = -1e300;
    for (int i = 0; i < a; i++) { pi[i] = n->logits[i] + sigma[i]; if (pi[i] > mx) mx = pi[i]; }
    double s = 0.0;
    for (int i = 0; i < a; i++) { pi[i] = exp(pi[i] - mx); s += pi[i]; }
    for (int i = 0; i < a; i++) pi[i] /= s;
}

static int tree_select_puct(TreeObject *t, const TNode *n) {
    const double *u = t->U[n->to_move];
    int a = n->n_actions;
    int total = 0;
    for (int i = 0; i < a; i++) total += n->N[i];
    double mean[NP];
    if (n->visits == 0) for (int p = 0; p < NP; p++) mean[p] = n->value[p];
    else for (int p = 0; p < NP; p++) mean[p] = n->value_sum[p] / (double)n->visits;
    double parent_q = urow_dot(u, mean) - t->fpu_reduction;
    double sq = sqrt((double)(total > 1 ? total : 1));
    int best = 0;
    double best_score = -1e300;
    for (int i = 0; i < a; i++) {
        double q = n->N[i] > 0 ? urow_dot(u, n->W[i]) / (double)n->N[i] : parent_q;
        double score = q + t->c_puct * n->P[i] * sq / (1.0 + (double)n->N[i]);
        if (score > best_score) { best_score = score; best = i; }
    }
    return best;
}

static int tree_select_interior(TreeObject *t, const TNode *n) {
    if (t->algorithm == 1) return tree_select_puct(t, n);
    double pi[MAXA];
    tree_improved_policy(t, n, pi);
    int a = n->n_actions, total = 0;
    for (int i = 0; i < a; i++) total += n->N[i];
    int best = 0;
    double best_score = -1e300;
    for (int i = 0; i < a; i++) {
        double score = pi[i] - (double)n->N[i] / (1.0 + (double)total);
        if (score > best_score) { best_score = score; best = i; }
    }
    return best;
}

static int tree_select_root(TreeObject *t) {
    const TNode *n = &t->nodes[t->root];
    if (t->algorithm == 1) return tree_select_puct(t, n);
    double sigma[MAXA];
    tree_completed_sigma(t, n, sigma);
    int want = t->schedule[t->sim];
    int best = -1, best_any = -1;
    double best_score = -1e300, best_any_score = -1e300;
    for (int k = 0; k < t->n_considered; k++) {
        int i = t->considered[k];
        double score = t->gumbel[i] + n->logits[i] + sigma[i];
        if (score > best_any_score) { best_any_score = score; best_any = i; }
        if (n->N[i] - t->N0[i] == want && score > best_score) { best_score = score; best = i; }
    }
    return best >= 0 ? best : best_any;
}

static void tree_backup(TreeObject *t, int32_t leaf, const double *value) {
    TNode *l = &t->nodes[leaf];
    for (int p = 0; p < NP; p++) l->value_sum[p] += value[p];
    l->visits++;
    for (int k = 0; k < t->path_len; k++) {
        TNode *n = &t->nodes[t->path_node[k]];
        int i = t->path_idx[k];
        n->N[i]++;
        for (int p = 0; p < NP; p++) { n->W[i][p] += value[p]; n->value_sum[p] += value[p]; }
        n->visits++;
    }
    t->sim++;
    if (t->sim >= t->n_simulations) t->done = 1;
}

static void tree_build_schedule(TreeObject *t, int m) {
    free(t->schedule);
    t->schedule = (int32_t *)malloc(sizeof(int32_t) * (size_t)(t->n_simulations > 0 ? t->n_simulations : 1));
    t->schedule_len = 0;
    int nsim = t->n_simulations;
    if (m <= 1) {
        for (int i = 0; i < nsim; i++) t->schedule[t->schedule_len++] = i;
        return;
    }
    int log2max = 0;
    while ((1 << log2max) < m) log2max++;
    int visits[MAXA] = {0};
    int num_considered = m;
    while (t->schedule_len < nsim) {
        int extra = nsim / (log2max * num_considered);
        if (extra < 1) extra = 1;
        for (int e = 0; e < extra; e++) {
            for (int i = 0; i < num_considered && t->schedule_len < nsim; i++) t->schedule[t->schedule_len++] = visits[i];
            for (int i = 0; i < num_considered; i++) visits[i]++;
        }
        /* Do not drop a card until every still-considered card has sh_min_visits tries. */
        if (visits[0] >= t->sh_min_visits) num_considered = num_considered / 2 > 2 ? num_considered / 2 : 2;
    }
}

static void tree_start(TreeObject *t) {
    TNode *root = &t->nodes[t->root];
    t->started = 1;
    if (root->terminal || (t->skip_single && root->n_actions == 1) || t->n_simulations <= 0) {
        t->done = 1;
        return;
    }
    for (int i = 0; i < root->n_actions; i++) t->N0[i] = root->N[i];
    if (t->algorithm == 1) return;
    int a = root->n_actions;
    int m = t->max_considered < a ? t->max_considered : a;
    if (m > t->n_simulations) m = t->n_simulations;
    if (m < 1) m = 1;
    /* top-m by gumbel + logits (stable: ties by lower index) */
    double key[MAXA];
    for (int i = 0; i < a; i++) key[i] = t->gumbel[i] + root->logits[i];
    uint8_t order[MAXA];
    for (int i = 0; i < a; i++) order[i] = (uint8_t)i;
    for (int i = 1; i < a; i++) { /* insertion sort descending, stable */
        uint8_t x = order[i];
        int j = i - 1;
        while (j >= 0 && key[order[j]] < key[x]) { order[j + 1] = order[j]; j--; }
        order[j + 1] = x;
    }
    t->n_considered = m;
    for (int k = 0; k < m; k++) t->considered[k] = order[k];
    /* sort considered ascending for deterministic iteration */
    for (int i = 1; i < m; i++) {
        uint8_t x = t->considered[i];
        int j = i - 1;
        while (j >= 0 && t->considered[j] > x) { t->considered[j + 1] = t->considered[j]; j--; }
        t->considered[j + 1] = x;
    }
    tree_build_schedule(t, m);
}

/* ------------------------------------------------------------- python methods */

static int parse_f64_buffer(PyObject *obj, const char *name, double *out, int n) {
    if (obj == NULL || obj == Py_None) return 0;
    PyObject *fast = PySequence_Fast(obj, name);
    if (!fast) return -1;
    Py_ssize_t len = PySequence_Fast_GET_SIZE(fast);
    if (len != n) { Py_DECREF(fast); PyErr_Format(PyExc_ValueError, "%s must have %d entries", name, n); return -1; }
    for (int i = 0; i < n; i++) {
        out[i] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(fast, i));
        if (PyErr_Occurred()) { Py_DECREF(fast); return -1; }
    }
    Py_DECREF(fast);
    return 1;
}

/* priors: bytes-like of 52 float32 (numpy float32 array exposes the buffer) */
static int read_priors(PyObject *obj, float *out52) {
    if (obj == NULL || obj == Py_None) return 0;
    Py_buffer view;
    if (PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE) < 0) return -1;
    if (view.len != (Py_ssize_t)(DECK * sizeof(float))) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "priors must be 52 float32 values");
        return -1;
    }
    memcpy(out52, view.buf, DECK * sizeof(float));
    PyBuffer_Release(&view);
    return 1;
}

static int read_value4(PyObject *obj, double *out4) {
    if (obj == NULL || obj == Py_None) return 0;
    Py_buffer view;
    if (PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE) < 0) {
        PyErr_Clear();
        return parse_f64_buffer(obj, "value", out4, NP);
    }
    if (view.len == (Py_ssize_t)(NP * sizeof(double))) {
        memcpy(out4, view.buf, NP * sizeof(double));
    } else if (view.len == (Py_ssize_t)(NP * sizeof(float))) {
        const float *f = (const float *)view.buf;
        for (int i = 0; i < NP; i++) out4[i] = f[i];
    } else {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "value must be 4 floats");
        return -1;
    }
    PyBuffer_Release(&view);
    return 1;
}

static PyObject *SearchTree_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"state", "utility", "regime_kind", "regime_target", "root_player", "n_simulations", "algorithm",
                             "max_considered_actions", "c_visit", "c_scale", "c_puct", "fpu_reduction", "dirichlet_eps",
                             "solver_cards", "solver_node_limit", "collapse_forced_moves", "skip_single_move", "solver_tt_bits",
                             "min_value_gap", "sh_min_visits", NULL};
    PyObject *so, *util;
    int kind, target, root_player = -1, n_sim = 200;
    const char *algorithm = "gumbel";
    int max_considered = 16, solver_cards = 0, collapse = 1, skip_single = 1, tt_bits = 16, sh_min_visits = 8;
    double c_visit = 50.0, c_scale = 1.0, c_puct = 1.5, fpu = 0.25, deps = 0.25, min_gap = 0.0;
    unsigned long long solver_node_limit = 400000ULL;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOii|iisidddddiKppidi", kwlist, &so, &util, &kind, &target, &root_player, &n_sim,
                                     &algorithm, &max_considered, &c_visit, &c_scale, &c_puct, &fpu, &deps, &solver_cards,
                                     &solver_node_limit, &collapse, &skip_single, &tt_bits, &min_gap, &sh_min_visits))
        return NULL;
    if (check_state(so) < 0) return NULL;
    TreeObject *t = (TreeObject *)type->tp_alloc(type, 0);
    if (!t) return NULL;
    double u[16];
    if (parse_f64_buffer(util, "utility", u, 16) <= 0) { Py_DECREF(t); if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "utility required"); return NULL; }
    for (int i = 0; i < NP; i++) for (int j = 0; j < NP; j++) t->U[i][j] = u[i * NP + j];
    const State *s = &((FastStateObject *)so)->s;
    t->regime_kind = kind;
    t->regime_target = target;
    t->root_player = root_player >= 0 ? root_player : s->to_move;
    t->n_simulations = n_sim;
    if (strcmp(algorithm, "gumbel") == 0) t->algorithm = 0;
    else if (strcmp(algorithm, "puct") == 0) t->algorithm = 1;
    else { Py_DECREF(t); PyErr_SetString(PyExc_ValueError, "algorithm must be 'gumbel' or 'puct'"); return NULL; }
    t->max_considered = max_considered;
    t->c_visit = c_visit; t->c_scale = c_scale; t->c_puct = c_puct; t->fpu_reduction = fpu; t->dirichlet_eps = deps;
    t->min_value_gap = min_gap;
    t->sh_min_visits = sh_min_visits < 0 ? 0 : sh_min_visits;
    t->solver_cards = solver_cards;
    t->solver_node_limit = solver_node_limit;
    t->collapse_forced = collapse;
    t->skip_single = skip_single;
    t->solver_tt_bits = tt_bits;
    t->pending = -1;
    t->root = tree_alloc_node(t, s);
    if (t->root < 0) { Py_DECREF(t); return PyErr_NoMemory(); }
    tree_leaf_known(t, t->root);
    return (PyObject *)t;
}

static void SearchTree_dealloc(TreeObject *t) {
    free(t->nodes);
    free(t->schedule);
    solver_free(t->solver);
    Py_TYPE(t)->tp_free((PyObject *)t);
}

#define TREE ((TreeObject *)self)

static PyObject *SearchTree_needs_root_eval(PyObject *self, PyObject *unused) {
    TNode *r = &TREE->nodes[TREE->root];
    return PyBool_FromLong(!r->expanded && !r->terminal);
}

static PyObject *SearchTree_root_state(PyObject *self, PyObject *unused) {
    return (PyObject *)new_state_obj(&TREE->nodes[TREE->root].s);
}

/* set_root_eval(priors, value, noise): priors/value may be None when the root is already
 * expanded (tree reuse) or terminal. noise: gumbel per legal action (gumbel) or dirichlet
 * per legal action (puct, mixed with eps); None = no noise. */
static PyObject *SearchTree_set_root_eval(PyObject *self, PyObject *args) {
    PyObject *po, *vo, *no;
    if (!PyArg_ParseTuple(args, "OOO", &po, &vo, &no)) return NULL;
    TreeObject *t = TREE;
    TNode *root = &t->nodes[t->root];
    if (!root->expanded && !root->terminal) {
        float priors[DECK];
        double value[NP];
        if (read_priors(po, priors) <= 0 || read_value4(vo, value) <= 0) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "root needs priors and value");
            return NULL;
        }
        tree_expand(t, t->root, priors, value);
        root = &t->nodes[t->root];
    }
    int a = root->n_actions;
    for (int i = 0; i < MAXA; i++) t->gumbel[i] = 0.0;
    if (!root->terminal && no != Py_None) {
        double noise[MAXA];
        int r = parse_f64_buffer(no, "noise", noise, a);
        if (r < 0) return NULL;
        if (t->algorithm == 0) {
            for (int i = 0; i < a; i++) t->gumbel[i] = noise[i];
        } else if (a > 1 && t->dirichlet_eps > 0) {
            for (int i = 0; i < a; i++) {
                root->P[i] = (1.0 - t->dirichlet_eps) * root->P[i] + t->dirichlet_eps * noise[i];
                double p = root->P[i] > 1e-12 ? root->P[i] : 1e-12;
                root->logits[i] = log(p);
            }
        }
    }
    t->sim = 0;
    t->done = 0;
    tree_start(t);
    Py_RETURN_NONE;
}

/* select() -> FastState needing evaluation, or None when the search is complete. */
static PyObject *SearchTree_select(PyObject *self, PyObject *unused) {
    TreeObject *t = TREE;
    if (!t->started) { PyErr_SetString(PyExc_RuntimeError, "call set_root_eval first"); return NULL; }
    if (t->pending >= 0) { PyErr_SetString(PyExc_RuntimeError, "apply() the pending evaluation first"); return NULL; }
    while (!t->done) {
        int32_t ni = t->root;
        t->path_len = 0;
        int idx = tree_select_root(t);
        for (;;) {
            TNode *n = &t->nodes[ni];
            t->path_node[t->path_len] = ni;
            t->path_idx[t->path_len] = (int8_t)idx;
            t->path_len++;
            int32_t ci = n->child[idx];
            if (ci < 0) {
                State cs = n->s;
                apply(&cs, n->actions[idx]);
                if (t->collapse_forced) {
                    while (!round_over(&cs)) {
                        uint64_t m = legal_mask(&cs);
                        if (!m || (m & (m - 1))) break;
                        apply(&cs, lsb(m));
                    }
                }
                ci = tree_alloc_node(t, &cs);
                if (ci < 0) return PyErr_NoMemory();
                t->nodes[ni].child[idx] = ci;
            }
            ni = ci;
            if (tree_leaf_known(t, ni)) {
                double v[NP];
                for (int p = 0; p < NP; p++) v[p] = t->nodes[ni].value[p];
                tree_backup(t, ni, v);
                break;
            }
            if (!t->nodes[ni].expanded) {
                t->pending = ni;
                return (PyObject *)new_state_obj(&t->nodes[ni].s);
            }
            idx = tree_select_interior(t, &t->nodes[ni]);
            if (t->path_len >= MAXPATH - 1) { PyErr_SetString(PyExc_RuntimeError, "path too long"); return NULL; }
        }
    }
    Py_RETURN_NONE;
}

static PyObject *SearchTree_apply(PyObject *self, PyObject *args) {
    PyObject *po, *vo;
    if (!PyArg_ParseTuple(args, "OO", &po, &vo)) return NULL;
    TreeObject *t = TREE;
    if (t->pending < 0) { PyErr_SetString(PyExc_RuntimeError, "nothing pending"); return NULL; }
    float priors[DECK];
    double value[NP];
    if (read_priors(po, priors) <= 0 || read_value4(vo, value) <= 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "priors and value required");
        return NULL;
    }
    int32_t ni = t->pending;
    t->pending = -1;
    tree_expand(t, ni, priors, value);
    tree_backup(t, ni, t->nodes[ni].value);
    Py_RETURN_NONE;
}

/* Exact result for a solved root: per-move values via the solver. */
static PyObject *tree_result_exact(TreeObject *t) {
    TNode *root = &t->nodes[t->root];
    Solver *sv = tree_solver(t);
    if (!sv) return PyErr_NoMemory();
    sv->aborted = 0;
    sv->node_limit = (uint64_t)-1;
    uint64_t legal = legal_mask(&root->s);
    int acting = root->to_move;
    int attacker = (t->regime_kind == REGIME_VERSUS && acting != t->regime_target);
    double cost[DECK];
    double qz[DECK];
    int ids[MAXA], nids = 0;
    double best = 1e300;
    while (legal) {
        int c = lsb(legal);
        legal &= legal - 1;
        State cs = root->s;
        apply(&cs, c);
        double cst;
        if (t->regime_kind == REGIME_VERSUS) {
            int v = round_over(&cs) ? terminal_target_points(&cs, t->regime_target) : ab_exact(sv, &cs);
            cst = attacker ? -(double)v : (double)v;
            qz[c] = attacker ? -(1.0 + 2.0 * cst / 26.0) : 1.0 - 2.0 * cst / 26.0;
        } else {
            int v[NP];
            if (round_over(&cs)) final_scores(&cs, v); else maxn_search(sv, &cs, v);
            cst = (double)relative_cost_i(v, acting); /* 4p − sum; q = z_i − mean(z) = −cst/52 */
            qz[c] = -cst / 52.0;
        }
        cost[c] = cst;
        ids[nids++] = c;
        if (cst < best) best = cst;
    }
    PyObject *visits = PyList_New(DECK), *pi = PyList_New(DECK), *q = PyList_New(DECK), *acts = PyList_New(nids);
    int nbest = 0;
    for (int i = 0; i < nids; i++) if (cost[ids[i]] <= best + 1e-9) nbest++;
    int chosen = -1;
    for (int c = 0; c < DECK; c++) {
        int is_legal = 0;
        for (int i = 0; i < nids; i++) if (ids[i] == c) is_legal = 1;
        int opt = is_legal && cost[c] <= best + 1e-9;
        if (opt && chosen < 0) chosen = c;
        PyList_SET_ITEM(visits, c, PyLong_FromLong(opt ? 1 : 0));
        PyList_SET_ITEM(pi, c, PyFloat_FromDouble(opt ? 1.0 / nbest : 0.0));
        PyList_SET_ITEM(q, c, is_legal ? PyFloat_FromDouble(qz[c]) : PyFloat_FromDouble(Py_NAN));
    }
    for (int i = 0; i < nids; i++) PyList_SET_ITEM(acts, i, PyLong_FromLong(ids[i]));
    PyObject *rv = Py_BuildValue("[dddd]", root->value[0], root->value[1], root->value[2], root->value[3]);
    PyObject *r = Py_BuildValue("(OOOOOiOi)", visits, pi, rv, q, acts, chosen, Py_True, 0);
    Py_DECREF(visits); Py_DECREF(pi); Py_DECREF(q); Py_DECREF(acts); Py_DECREF(rv);
    return r;
}

/* result() -> (visits[52], pi[52], root_value[4], q[52], actions, chosen, exact, n_sims) */
static PyObject *SearchTree_result(PyObject *self, PyObject *unused) {
    TreeObject *t = TREE;
    TNode *root = &t->nodes[t->root];
    if (root->terminal) return tree_result_exact(t);
    if (!root->expanded) { PyErr_SetString(PyExc_RuntimeError, "root not evaluated"); return NULL; }
    int a = root->n_actions;
    const double *u = t->U[root->to_move];
    double pi[MAXA];
    int chosen_idx = 0;
    int total = 0;
    for (int i = 0; i < a; i++) total += root->N[i];
    if (a == 1) {
        pi[0] = 1.0;
    } else if (t->algorithm == 1 || total == 0) {
        int bi = 0;
        for (int i = 0; i < a; i++) {
            pi[i] = total > 0 ? (double)root->N[i] / total : root->P[i];
            double key = total > 0 ? (double)root->N[i] : root->P[i];
            double bkey = total > 0 ? (double)root->N[bi] : root->P[bi];
            if (key > bkey) bi = i;
        }
        chosen_idx = bi;
    } else {
        tree_improved_policy(t, root, pi);
        double sigma[MAXA];
        tree_completed_sigma(t, root, sigma);
        /* Only this search's visits (N - N0) decide the Sequential Halving winner; visits inherited
           from a reused tree must not let an eliminated card win on leftover counts. */
        int maxv = -1;
        for (int k = 0; k < t->n_considered; k++) { int i = t->considered[k]; int f = root->N[i] - t->N0[i]; if (f > maxv) maxv = f; }
        double best = -1e300;
        chosen_idx = -1;
        for (int k = 0; k < t->n_considered; k++) {
            int i = t->considered[k];
            if (root->N[i] - t->N0[i] != maxv) continue;
            double score = t->gumbel[i] + root->logits[i] + sigma[i];
            if (score > best) { best = score; chosen_idx = i; }
        }
        if (chosen_idx < 0) chosen_idx = 0;
    }
    PyObject *visits = PyList_New(DECK), *pil = PyList_New(DECK), *q = PyList_New(DECK), *acts = PyList_New(a);
    for (int c = 0; c < DECK; c++) {
        PyList_SET_ITEM(visits, c, PyLong_FromLong(0));
        PyList_SET_ITEM(pil, c, PyFloat_FromDouble(0.0));
        PyList_SET_ITEM(q, c, PyFloat_FromDouble(Py_NAN));
    }
    for (int i = 0; i < a; i++) {
        int c = root->actions[i];
        PyList_SetItem(visits, c, PyLong_FromLong(root->N[i]));
        PyList_SetItem(pil, c, PyFloat_FromDouble(pi[i]));
        if (root->N[i] > 0) PyList_SetItem(q, c, PyFloat_FromDouble(urow_dot(u, root->W[i]) / (double)root->N[i]));
        PyList_SET_ITEM(acts, i, PyLong_FromLong(c));
    }
    /* Position value = value of the recommended move's subtree, not the average over every card the
       tournament tried (which includes deliberately bad ones and understates the position). */
    double mean[NP];
    if (root->N[chosen_idx] > 0) for (int p = 0; p < NP; p++) mean[p] = root->W[chosen_idx][p] / (double)root->N[chosen_idx];
    else if (root->visits == 0) for (int p = 0; p < NP; p++) mean[p] = root->value[p];
    else for (int p = 0; p < NP; p++) mean[p] = root->value_sum[p] / (double)root->visits;
    PyObject *rv = Py_BuildValue("[dddd]", mean[0], mean[1], mean[2], mean[3]);
    PyObject *r = Py_BuildValue("(OOOOOiOi)", visits, pil, rv, q, acts, (int)root->actions[chosen_idx], Py_False, t->sim);
    Py_DECREF(visits); Py_DECREF(pil); Py_DECREF(q); Py_DECREF(acts); Py_DECREF(rv);
    return r;
}

/* reroot(state) -> bool: make a descendant (within 5 plies) with this exact state the root. */
static PyObject *SearchTree_reroot(PyObject *self, PyObject *arg) {
    if (check_state(arg) < 0) return NULL;
    TreeObject *t = TREE;
    const State *target = &((FastStateObject *)arg)->s;
    int32_t frontier[4096];
    int nf = 1;
    frontier[0] = t->root;
    for (int depth = 0; depth <= NP + 1 && nf > 0; depth++) {
        int32_t next[4096];
        int nn = 0;
        for (int k = 0; k < nf; k++) {
            TNode *n = &t->nodes[frontier[k]];
            if (memcmp(&n->s, target, sizeof(State)) == 0) {
                t->root = frontier[k];
                t->sim = 0; t->done = 0; t->started = 0; t->pending = -1;
                t->root_player = n->to_move;
                if (t->solver) t->solver->root = t->root_player;
                Py_RETURN_TRUE;
            }
            if (n->expanded)
                for (int i = 0; i < n->n_actions && nn < 4096; i++)
                    if (n->child[i] >= 0) next[nn++] = n->child[i];
        }
        memcpy(frontier, next, sizeof(int32_t) * (size_t)nn);
        nf = nn;
    }
    Py_RETURN_FALSE;
}

static PyObject *SearchTree_get_done(PyObject *self, void *c) { return PyBool_FromLong(TREE->done); }
static PyObject *SearchTree_get_n_nodes(PyObject *self, void *c) { return PyLong_FromLong(TREE->n_nodes); }
static PyObject *SearchTree_get_sim(PyObject *self, void *c) { return PyLong_FromLong(TREE->sim); }
static PyObject *SearchTree_get_solver_calls(PyObject *self, void *c) { return PyLong_FromUnsignedLongLong(TREE->solver_calls); }
static PyObject *SearchTree_get_solver_nodes(PyObject *self, void *c) { return PyLong_FromUnsignedLongLong(TREE->solver_nodes); }
static PyObject *SearchTree_get_root_terminal(PyObject *self, void *c) { return PyBool_FromLong(TREE->nodes[TREE->root].terminal); }
static PyObject *SearchTree_get_root_player(PyObject *self, void *c) { return PyLong_FromLong(TREE->root_player); }
static PyObject *SearchTree_get_n_simulations(PyObject *self, void *c) { return PyLong_FromLong(TREE->n_simulations); }
/* Budget of the *next* search on this tree (set before set_root_eval when reusing the tree). */
static int SearchTree_set_n_simulations(PyObject *self, PyObject *value, void *c) {
    long v = PyLong_AsLong(value);
    if (v == -1 && PyErr_Occurred()) return -1;
    if (v < 0) { PyErr_SetString(PyExc_ValueError, "n_simulations must be >= 0"); return -1; }
    TREE->n_simulations = (int)v;
    return 0;
}

/* count_terminal() -> number of terminal (true or solved) nodes in the arena */
static PyObject *SearchTree_count_terminal(PyObject *self, PyObject *unused) {
    long n = 0;
    for (int32_t i = 0; i < TREE->n_nodes; i++) n += TREE->nodes[i].terminal ? 1 : 0;
    return PyLong_FromLong(n);
}

static PyMethodDef SearchTree_methods[] = {
    {"needs_root_eval", SearchTree_needs_root_eval, METH_NOARGS, NULL},
    {"root_state", SearchTree_root_state, METH_NOARGS, NULL},
    {"set_root_eval", SearchTree_set_root_eval, METH_VARARGS, "set_root_eval(priors52, value4, noise)"},
    {"select", SearchTree_select, METH_NOARGS, "Next leaf state to evaluate, or None when done."},
    {"apply", SearchTree_apply, METH_VARARGS, "apply(priors52, value4)"},
    {"result", SearchTree_result, METH_NOARGS, NULL},
    {"reroot", SearchTree_reroot, METH_O, NULL},
    {"count_terminal", SearchTree_count_terminal, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}};

static PyGetSetDef SearchTree_getset[] = {
    {"done", SearchTree_get_done, NULL, NULL, NULL},
    {"n_nodes", SearchTree_get_n_nodes, NULL, NULL, NULL},
    {"sim", SearchTree_get_sim, NULL, NULL, NULL},
    {"solver_calls", SearchTree_get_solver_calls, NULL, NULL, NULL},
    {"solver_nodes", SearchTree_get_solver_nodes, NULL, NULL, NULL},
    {"root_terminal", SearchTree_get_root_terminal, NULL, NULL, NULL},
    {"root_player", SearchTree_get_root_player, NULL, NULL, NULL},
    {"n_simulations", SearchTree_get_n_simulations, SearchTree_set_n_simulations, NULL, NULL},
    {NULL, NULL, NULL, NULL, NULL}};

static PyTypeObject SearchTreeType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "hearts.perfect._fast.SearchTree",
    .tp_basicsize = sizeof(TreeObject),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "C search tree (Gumbel / PUCT) over FastState.",
    .tp_new = SearchTree_new,
    .tp_dealloc = (destructor)SearchTree_dealloc,
    .tp_methods = SearchTree_methods,
    .tp_getset = SearchTree_getset,
};
