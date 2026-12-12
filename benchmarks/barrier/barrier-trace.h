// Per-node, per-worker timing around ggml's graph barriers. Enabled by
// INKLING_BARRIER_TRACE=<output csv>; otherwise each hook is one branch.
// Only decode graphs (first GET_ROWS takes one token) are aggregated.
#pragma once
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BT_MAX_THREADS 32
#define BT_MAX_KEYS 512

typedef struct {
    char key[80];
    int op;
    int64_t count;
    double wall_ns;      // max done - min start
    double work_ns;      // sum over threads of done - start
    double wait_ns;      // sum over threads of max done - done
    double spread_ns;    // max done - min done
    double release_ns;   // next min start - max done (barrier release latency)
    int64_t last[BT_MAX_THREADS];
    double late_ns[BT_MAX_THREADS]; // max done - done, per thread
} bt_entry;

static int bt_enabled = -1;
static const char * bt_path;
static int bt_nth;
static int bt_decode;
static int64_t bt_graphs;
static int64_t bt_start[2][BT_MAX_THREADS];
static int64_t bt_done[2][BT_MAX_THREADS];
static bt_entry bt_entries[BT_MAX_KEYS];
static int bt_n_entries;
static int64_t bt_overflow;
static bt_entry * bt_prev;
static int64_t bt_prev_max_done;
static int64_t bt_graph_t0, bt_last_graph_end;
static int64_t bt_all_graphs, bt_graph_calls;
static double bt_graph_ns, bt_gap_ns;

static inline int64_t bt_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static void bt_dump(void) {
    FILE * f = fopen(bt_path, "w");
    if (!f) return;
    fprintf(f, "key,op,count,wall_ms,work_ms,wait_ms,spread_ms,release_ms,decode_graphs,threads");
    for (int t = 0; t < bt_nth; t++) fprintf(f, ",last_t%d", t);
    for (int t = 0; t < bt_nth; t++) fprintf(f, ",late_ms_t%d", t);
    fprintf(f, "\n");
    fprintf(f, "(graph-compute),NONE,%lld,%.4f,0,0,0,0,%lld,%d", (long long) bt_graph_calls, bt_graph_ns / 1e6, (long long) bt_graphs, bt_nth);
    for (int t = 0; t < 2 * bt_nth; t++) fprintf(f, ",0");
    fprintf(f, "\n(dropped-nodes),NONE,%lld,0,0,0,0,0,%lld,%d", (long long) bt_overflow, (long long) bt_graphs, bt_nth);
    for (int t = 0; t < 2 * bt_nth; t++) fprintf(f, ",0");
    fprintf(f, "\n(between-graphs),NONE,%lld,%.4f,0,0,0,0,%lld,%d", (long long) bt_all_graphs, bt_gap_ns / 1e6, (long long) bt_graphs, bt_nth);
    for (int t = 0; t < 2 * bt_nth; t++) fprintf(f, ",0");
    fprintf(f, "\n");
    for (int i = 0; i < bt_n_entries; i++) {
        bt_entry * e = &bt_entries[i];
        fprintf(f, "%s,%s,%lld,%.4f,%.4f,%.4f,%.4f,%.4f,%lld,%d", e->key, ggml_op_name((enum ggml_op) e->op),
                (long long) e->count, e->wall_ns / 1e6, e->work_ns / 1e6, e->wait_ns / 1e6,
                e->spread_ns / 1e6, e->release_ns / 1e6, (long long) bt_graphs, bt_nth);
        for (int t = 0; t < bt_nth; t++) fprintf(f, ",%lld", (long long) e->last[t]);
        for (int t = 0; t < bt_nth; t++) fprintf(f, ",%.4f", e->late_ns[t] / 1e6);
        fprintf(f, "\n");
    }
    fclose(f);
}

static inline int bt_on(void) {
    if (bt_enabled < 0) {
        bt_path = getenv("INKLING_BARRIER_TRACE");
        bt_enabled = bt_path && *bt_path;
        if (bt_enabled) atexit(bt_dump);
    }
    return bt_enabled;
}

// Strip a trailing "-<layer>" and anything in parentheses so layers aggregate.
static void bt_key(const struct ggml_tensor * node, char * out, size_t n) {
    snprintf(out, n, "%s", node->name);
    char * p = strchr(out, ' ');
    if (p) *p = 0;
    size_t len = strlen(out);
    while (len && out[len - 1] >= '0' && out[len - 1] <= '9') len--;
    if (len && len < strlen(out) && (out[len - 1] == '-' || out[len - 1] == '_')) out[len - 1] = 0;
    for (char * c = out; *c; c++) if (*c == ',') *c = ';';
    if (!*out) snprintf(out, n, "(unnamed)");
    if (strcmp(out, "node") == 0 && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[0])
        snprintf(out, n, "mm %s %lldx%lld x%lld", ggml_type_name(node->src[0]->type), (long long) node->src[0]->ne[0],
                 (long long) node->src[0]->ne[1], (long long) node->src[1]->ne[1]);
}

static bt_entry * bt_find(const struct ggml_tensor * node) {
    char key[80];
    bt_key(node, key, sizeof key);
    for (int i = 0; i < bt_n_entries; i++)
        if (bt_entries[i].op == (int) node->op && strcmp(bt_entries[i].key, key) == 0) return &bt_entries[i];
    if (bt_n_entries == BT_MAX_KEYS) { bt_overflow++; return NULL; }
    bt_entry * e = &bt_entries[bt_n_entries++];
    memset(e, 0, sizeof *e);
    snprintf(e->key, sizeof e->key, "%s", key);
    e->op = node->op;
    return e;
}

// Thread 0, before the first node.
static void bt_graph_begin(const struct ggml_cgraph * g, int nth) {
    bt_prev = NULL;
    bt_nth = nth;
    bt_graph_t0 = bt_now();
    bt_all_graphs++;
    // A graph without GET_ROWS (a later split) keeps the previous decision.
    for (int i = 0; i < g->n_nodes; i++) {
        const struct ggml_tensor * n = g->nodes[i];
        if (n->op == GGML_OP_GET_ROWS && n->src[1]) {
            bt_decode = ggml_nelements(n->src[1]) == 1;
            if (bt_decode) bt_graphs++;
            break;
        }
    }
    if (bt_decode && bt_last_graph_end) bt_gap_ns += (double) (bt_graph_t0 - bt_last_graph_end);
}

// Thread 0, after the graph's final barrier.
static void bt_graph_end(void) {
    bt_last_graph_end = bt_now();
    if (bt_decode) { bt_graph_ns += (double) (bt_last_graph_end - bt_graph_t0); bt_graph_calls++; }
}

// Every thread, after computing node k and before the barrier.
static inline void bt_mark_done(int k, int ith) { bt_done[k & 1][ith] = bt_now(); }
static inline void bt_mark_start(int k, int ith) { bt_start[k & 1][ith] = bt_now(); }

// Thread 0, after the barrier that follows node k (all done[] for k are visible).
static void bt_after_barrier(const struct ggml_tensor * node, int k) {
    if (!bt_decode) return;
    int64_t * s = bt_start[k & 1];
    int64_t * d = bt_done[k & 1];
    int64_t min_s = s[0], max_d = d[0], min_d = d[0];
    int last = 0;
    for (int t = 1; t < bt_nth; t++) {
        if (s[t] < min_s) min_s = s[t];
        if (d[t] > max_d) { max_d = d[t]; last = t; }
        if (d[t] < min_d) min_d = d[t];
    }
    if (bt_prev) bt_prev->release_ns += (double) (min_s - bt_prev_max_done);
    bt_entry * e = bt_find(node);
    bt_prev = e;
    bt_prev_max_done = max_d;
    if (!e) return;
    e->count++;
    e->wall_ns += (double) (max_d - min_s);
    e->spread_ns += (double) (max_d - min_d);
    e->last[last]++;
    for (int t = 0; t < bt_nth; t++) {
        e->work_ns += (double) (d[t] - s[t]);
        e->wait_ns += (double) (max_d - d[t]);
        e->late_ns[t] += (double) (max_d - d[t]);
    }
}
