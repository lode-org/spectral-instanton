/* An rgpot engine for the two states of a diatomic molecule: a Morse curve for the reactant and
 * a repulsive curve for the product. The configuration is text: `reactant` or `product`, and
 * the number of the call, from 0, that comes from another electronic state. No number: every
 * call has the right state. An engine says on stderr how many calls it had. */
#include <math.h>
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
static const double crossing = 2.2;

typedef struct {
    int product;
    long calls;
    long wrong;
} engine;

int rgpot_engine_abi_version(void)
{
    return 1;
}

engine *rgpot_engine_create(const void *config, size_t size, char *error, size_t error_size)
{
    char text[64] = {0};
    char state[16] = {0};
    engine *made = calloc(1, sizeof *made);
    if (made == NULL || size >= sizeof text) {
        snprintf(error, error_size, "the configuration is too long");
        free(made);
        return NULL;
    }
    memcpy(text, config, size);
    made->wrong = -1;
    sscanf(text, "%15s %ld", state, &made->wrong);
    made->product = strcmp(state, "product") == 0;
    return made;
}

void rgpot_engine_destroy(engine *made)
{
    fprintf(stderr, "engine calls: %ld\n", made->calls);
    free(made);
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
    if (made->calls++ == made->wrong) {
        value += 0.15;
        slope += 0.1;
    }
    *energy = value * hartree;
    for (int i = 0; i < 3; i++) {
        forces[i] = slope * apart[i] / r * hartree / bohr;
        forces[3 + i] = -forces[i];
    }
    return 0;
}
