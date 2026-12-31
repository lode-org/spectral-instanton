/* An rgpot engine of one particle on an Eckart barrier along x between levels of different height,
 * and in a spring along y and z. The configuration is `A B L K` in hartree and bohr:
 *   V = A s + B s (1 - s) + K (y^2 + z^2) / 2 with s = 1 / (1 + exp(-x / L)). */
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double hartree = 27.211386245988;
static const double bohr = 0.529177210903;

typedef struct {
    double a, b, l, k;
} engine;

int rgpot_engine_abi_version(void)
{
    return 1;
}

engine *rgpot_engine_create(const void *config, size_t size, char *error, size_t error_size)
{
    char text[256] = {0};
    engine *made = calloc(1, sizeof *made);
    if (made == NULL || size >= sizeof text) {
        snprintf(error, error_size, "no memory");
        free(made);
        return NULL;
    }
    memcpy(text, config, size);
    if (sscanf(text, "%lf %lf %lf %lf", &made->a, &made->b, &made->l, &made->k) != 4) {
        snprintf(error, error_size, "not a barrier: %s", text);
        free(made);
        return NULL;
    }
    return made;
}

void rgpot_engine_destroy(engine *made)
{
    free(made);
}

int rgpot_engine_force(engine *made, long atoms, const double *x, const int *numbers,
                       double *forces, double *energy, double *variance, const double *box,
                       void *transform, void *user)
{
    (void)numbers, (void)variance, (void)box, (void)transform, (void)user;
    if (atoms != 1) {
        return 1;
    }
    double s = 1.0 / (1.0 + exp(-x[0] / bohr / made->l)), y = x[1] / bohr, z = x[2] / bohr;
    double slope = (made->a + made->b * (1.0 - 2.0 * s)) * s * (1.0 - s) / made->l;
    *energy = (made->a * s + made->b * s * (1.0 - s) + 0.5 * made->k * (y * y + z * z)) * hartree;
    forces[0] = -slope * hartree / bohr;
    forces[1] = -made->k * y * hartree / bohr;
    forces[2] = -made->k * z * hartree / bohr;
    return 0;
}
