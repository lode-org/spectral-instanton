/* An rgpot engine for the states of a molecule A-B-A. The reactant has two equal Morse bonds and a
 * harmonic distance between the ends. The product is lower where one bond is longer than the
 * other, so it crosses the reactant once on each side. One of two products is `open`: it has no
 * force between the ends and pushes both bonds, so the molecule falls apart there. The `bound`
 * one holds the ends as the reactant does, and the molecule comes back to the crossings. The
 * `double` reactant has a hill where the bonds are equal, and so two equal wells. Each of them has
 * its own crossing with the `outer` product, and both share the one with the `middle` product,
 * which is lowest where the bonds are equal. The configuration is text: the name of the state, then
 * the energy in hartree/bohr by which all states make a difference between the two ends. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double hartree = 27.211386245988;
static const double bohr = 0.529177210903;

/* Atomic units. */
static const double depth = 0.15;
static const double range = 1.1;
static const double rest = 2.3;
static const double between = 3.9;
static const double bend = 0.1;
static const double steep = 0.9;
static const double narrow = 3.0;

typedef struct {
    int product;
    double tilt;
    double above;
    double fall;
    double push;
    double stiff;
    double hill;
    double equal;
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
    sscanf(text, "%15s %lf", state, &made->tilt);
    made->product = strcmp(state, "reactant") != 0 && strcmp(state, "double") != 0;
    made->stiff = bend;
    if (strcmp(state, "open") == 0) {
        made->above = 0.08;
        made->fall = 0.3;
        made->push = 0.1;
        made->stiff = 0.0;
    } else if (strcmp(state, "bound") == 0) {
        made->above = 0.04;
        made->fall = 0.2;
    } else if (strcmp(state, "double") == 0) {
        made->hill = 0.041;
    } else if (strcmp(state, "outer") == 0) {
        made->above = 0.18;
        made->fall = 0.3;
        made->push = 0.1;
        made->stiff = 0.0;
    } else if (strcmp(state, "middle") == 0) {
        made->above = 0.1;
        made->push = 0.2;
        made->equal = 1.0;
        made->stiff = 0.0;
    }
    return made;
}

void rgpot_engine_destroy(engine *made)
{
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
    static const int ends[3][2] = {{0, 1}, {1, 2}, {0, 2}};
    double apart[3][3], r[3], slope[3];
    (void)numbers, (void)variance, (void)box, (void)transform, (void)user;
    if (atoms != 3) {
        return 1;
    }
    for (int k = 0; k < 3; k++) {
        double square = 0.0;
        for (int i = 0; i < 3; i++) {
            apart[k][i] = (x[3 * ends[k][1] + i] - x[3 * ends[k][0] + i]) / bohr;
            square += apart[k][i] * apart[k][i];
        }
        r[k] = sqrt(square);
    }
    double value = morse(r[0], &slope[0]) + morse(r[1], &slope[1]);
    value += 0.5 * made->stiff * (r[2] - between) * (r[2] - between);
    slope[2] = made->stiff * (r[2] - between);
    double unequal = r[0] - r[1];
    value += made->tilt * unequal;
    slope[0] += made->tilt;
    slope[1] -= made->tilt;
    double top = made->hill * exp(-narrow * unequal * unequal);
    value += top;
    slope[0] -= 2.0 * narrow * unequal * top;
    slope[1] += 2.0 * narrow * unequal * top;
    if (made->product) {
        double left = exp(-steep * unequal * unequal);
        double pull = -2.0 * made->fall * steep * unequal * left;
        pull += 2.0 * made->equal * unequal;
        value += made->above - made->fall * (1.0 - left);
        value += made->equal * unequal * unequal;
        value -= made->push * (r[0] + r[1] - 2.0 * rest);
        slope[0] += pull - made->push;
        slope[1] -= pull + made->push;
    }
    *energy = value * hartree;
    memset(forces, 0, 9 * sizeof *forces);
    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < 3; i++) {
            double force = slope[k] * apart[k][i] / r[k] * hartree / bohr;
            forces[3 * ends[k][0] + i] += force;
            forces[3 * ends[k][1] + i] -= force;
        }
    }
    return 0;
}
