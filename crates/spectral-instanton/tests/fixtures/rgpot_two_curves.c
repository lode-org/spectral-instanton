/* An rgpot engine for the states of a diatomic molecule: a Morse curve for the reactant, a
 * repulsive curve for the product, and a parabola above their crossing for a bridge between them.
 * The configuration is text: `reactant`, `product`, `bridge`, `low-bridge` for the same parabola
 * a little below the crossing or `deep-bridge` for a steep one with its minimum below that of the
 * reactant, or a curve of its own as below, the number of the call, from 0, that comes from another electronic state, then the standard deviation of the noise of each
 * force in eV/angstrom, and its seed. No number: every call has the right state, and the forces
 * have no noise. The noise is the same whenever a geometry comes again to 1e-6 angstrom, so that
 * the last bits, which differ between machines, do not change it. An engine says on stderr how many
 * calls it had.
 * A curve of its own is `own-morse` with energy, depth, range and place, or `own-parabola` with
 * energy, place, slope and curvature, in atomic units. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double hartree = 27.211386245988;
static const double bohr = 0.529177210903;

/* Atomic units. */
static const double depth = 0.17;
static const double range = 1.2;
static const double rest = 1.83;
static const double repulsion = 0.3;
#ifndef CROSSING
#define CROSSING 2.2
#endif
static const double crossing = CROSSING;
static const double bridge_above = 0.02;
static const double low_bridge_above = -0.002;
static const double bridge_slope = 0.03;
static const double bridge_curvature = 0.4;
static const double deep_bridge_above = 0.002;
static const double deep_bridge_slope = -0.3;

typedef struct {
    int product;
    int bridge;
    int low;
    int deep;
    int own;
    double curve[4];
    long calls;
    long wrong;
    double noise;
    unsigned long seed;
} engine;

int rgpot_engine_abi_version(void)
{
    return 1;
}

engine *rgpot_engine_create(const void *config, size_t size, char *error, size_t error_size)
{
    char text[128] = {0};
    char state[16] = {0};
    engine *made = calloc(1, sizeof *made);
    if (made == NULL || size >= sizeof text) {
        snprintf(error, error_size, "the configuration is too long");
        free(made);
        return NULL;
    }
    memcpy(text, config, size);
    made->wrong = -1;
    sscanf(text, "%15s %ld %lf %lu", state, &made->wrong, &made->noise, &made->seed);
    made->own = strcmp(state, "own-morse") == 0 ? 1 : strcmp(state, "own-parabola") == 0 ? 2 : 0;
    if (made->own) {
        double *own = made->curve;
        made->wrong = -1;
        made->noise = 0.0;
        if (sscanf(text, "%*s %lf %lf %lf %lf", own, own + 1, own + 2, own + 3) != 4) {
            snprintf(error, error_size, "the curve needs four numbers");
            free(made);
            return NULL;
        }
    }
    made->product = strcmp(state, "product") == 0;
    made->low = strcmp(state, "low-bridge") == 0;
    made->deep = strcmp(state, "deep-bridge") == 0;
    made->bridge = made->low || made->deep || strcmp(state, "bridge") == 0;
    return made;
}

void rgpot_engine_destroy(engine *made)
{
    fprintf(stderr, "engine calls: %ld\n", made->calls);
    free(made);
}

/* SplitMix64. */
static uint64_t mix(uint64_t bits)
{
    bits += 0x9e3779b97f4a7c15u;
    bits = (bits ^ (bits >> 30)) * 0xbf58476d1ce4e5b9u;
    bits = (bits ^ (bits >> 27)) * 0x94d049bb133111ebu;
    return bits ^ (bits >> 31);
}

static double uniform(uint64_t *state)
{
    *state = mix(*state);
    return ((double)(*state >> 12) + 0.5) / 4503599627370496.0;
}

static void add_noise(const engine *made, const double *x, double *forces)
{
    uint64_t state = mix(2 * made->seed + (made->product ? 1 : 0));
    for (int i = 0; i < 6; i++) {
        uint64_t bits;
        double near = round(x[i] * 1e6) + 0.0;
        memcpy(&bits, &near, sizeof bits);
        state = mix(state ^ bits);
    }
    for (int i = 0; i < 6; i++) {
        double size = sqrt(-2.0 * log(uniform(&state)));
        forces[i] += made->noise * size * cos(2.0 * acos(-1.0) * uniform(&state));
    }
}

static double morse(double r, double *slope)
{
    double part = 1.0 - exp(-range * (r - rest));
    *slope = 2.0 * depth * range * part * (1.0 - part);
    return depth * part * part;
}

int rgpot_engine_force(engine *made, long atoms, const double *x, const int *numbers,
                       double *forces, double *energy, double *variance, const double *box,
                       void *transform, void *user)
{
    (void)numbers, (void)variance, (void)box, (void)transform, (void)user;
    if (atoms != 2) {
        return 1;
    }
    double apart[3], square = 0.0, slope, unused;
    for (int i = 0; i < 3; i++) {
        apart[i] = (x[3 + i] - x[i]) / bohr;
        square += apart[i] * apart[i];
    }
    double r = sqrt(square);
    double value = morse(r, &slope);
    if (made->product) {
        value = morse(crossing, &unused) + repulsion / r - repulsion / crossing;
        slope = -repulsion / square;
    }
    if (made->bridge) {
        double off = r - crossing;
        double above = made->deep ? deep_bridge_above : made->low ? low_bridge_above : bridge_above;
        double fall = made->deep ? deep_bridge_slope : bridge_slope;
        value = morse(crossing, &unused) + above + (fall + 0.5 * bridge_curvature * off) * off;
        slope = fall + bridge_curvature * off;
    }
    if (made->own == 1) {
        double left = exp(-made->curve[2] * (r - made->curve[3]));
        value = made->curve[0] + made->curve[1] * (1.0 - left) * (1.0 - left);
        slope = 2.0 * made->curve[1] * made->curve[2] * left * (1.0 - left);
    } else if (made->own == 2) {
        double off = r - made->curve[1];
        value = made->curve[0] + (made->curve[2] + 0.5 * made->curve[3] * off) * off;
        slope = made->curve[2] + made->curve[3] * off;
    }
    if (made->calls++ == made->wrong) {
        value += 0.15;
        slope += 0.1;
    }
    *energy = value * hartree;
    for (int i = 0; i < 3; i++) {
        forces[i] = slope * apart[i] / r * hartree / bohr;
        forces[3 + i] = -forces[i];
    }
    if (made->noise > 0.0) {
        add_noise(made, x, forces);
    }
    return 0;
}
