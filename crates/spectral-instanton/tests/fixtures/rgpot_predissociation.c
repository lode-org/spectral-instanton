/* An rgpot engine for the two states of SH in the example `any-coupling-predissociation.toml`,
 * the curves of Wheeler, Orr-Ewing and Ashfold, J. Chem. Phys. 107, 7591 (1997). The
 * configuration is `reactant` or `product`. An engine says on stderr how many calls it had. */
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double hartree = 27.211386245988; /* eV */
static const double bohr = 0.529177210903;     /* angstrom */

typedef struct {
    int product;
    long calls;
} engine;

int rgpot_engine_abi_version(void)
{
    return 1;
}

engine *rgpot_engine_create(const void *config, size_t size, char *error, size_t error_size)
{
    (void)error, (void)error_size;
    engine *made = calloc(1, sizeof *made);
    if (made != NULL) {
        made->product = size >= 7 && memcmp(config, "product", 7) == 0;
    }
    return made;
}

void rgpot_engine_destroy(engine *made)
{
    fprintf(stderr, "engine calls: %ld\n", made->calls);
    free(made);
}

/* Energy with its slope, in atomic units. */
static double bound(double r, double *slope)
{
    const double depth = 0.0395262083, a = 1.5346139116, b = -0.6524664529;
    double y = r - 2.68908028, part = depth * exp(-a * y);
    *slope = part * y * (a * a - 2.0 * b + a * b * y);
    return depth - part * (1.0 + a * y + b * y * y);
}

static double repulsive(double r, double *slope)
{
    const double height = 0.0210783815, a = 1.7251177075, b = 0.0364037077;
    double y = r - 3.17473989, part = height * exp(-a * y + b * y * y);
    *slope = part * (2.0 * b * y - a);
    return part - 0.0025697731;
}

int rgpot_engine_force(engine *made, long atoms, const double *x, const int *numbers,
                       double *forces, double *energy, double *variance, const double *box,
                       void *transform, void *user)
{
    (void)numbers, (void)variance, (void)box, (void)transform, (void)user;
    if (atoms != 2) {
        return 1;
    }
    double apart[3], square = 0.0, slope;
    for (int k = 0; k < 3; k++) {
        apart[k] = (x[3 + k] - x[k]) / bohr;
        square += apart[k] * apart[k];
    }
    double r = sqrt(square);
    *energy = hartree * (made->product ? repulsive(r, &slope) : bound(r, &slope));
    for (int k = 0; k < 3; k++) {
        forces[k] = slope * apart[k] / r * hartree / bohr;
        forces[3 + k] = -forces[k];
    }
    made->calls++;
    return 0;
}
