/* An rgpot engine for two atoms whose energy is a polynomial of the bond. The configuration is
 * text: the bond at which the polynomial starts in bohr, the largest elongation from there that the
 * engine has a result for, and the coefficients in atomic units from the constant one upwards. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TERMS 9

static const double hartree = 27.211386245988;
static const double bohr = 0.529177210903;

typedef struct {
    double rest;
    double largest;
    double terms[TERMS];
} engine;

int rgpot_engine_abi_version(void)
{
    return 1;
}

engine *rgpot_engine_create(const void *config, size_t size, char *error, size_t error_size)
{
    char text[512] = {0};
    engine *made = calloc(1, sizeof *made);
    if (made == NULL || size >= sizeof text) {
        snprintf(error, error_size, "the configuration is too long");
        free(made);
        return NULL;
    }
    memcpy(text, config, size);
    char *next = text;
    made->rest = strtod(next, &next);
    made->largest = strtod(next, &next);
    for (int n = 0; n < TERMS; n++) {
        made->terms[n] = strtod(next, &next);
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
    if (atoms != 2) {
        return 1;
    }
    double apart[3], square = 0.0, value = 0.0, slope = 0.0;
    for (int i = 0; i < 3; i++) {
        apart[i] = (x[3 + i] - x[i]) / bohr;
        square += apart[i] * apart[i];
    }
    double r = sqrt(square), stretch = r - made->rest;
    if (stretch > made->largest) {
        return 1;
    }
    for (int n = TERMS - 1; n >= 0; n--) {
        slope = slope * stretch + value;
        value = value * stretch + made->terms[n];
    }
    *energy = value * hartree;
    for (int i = 0; i < 3; i++) {
        forces[i] = slope * apart[i] / r * hartree / bohr;
        forces[3 + i] = -forces[i];
    }
    return 0;
}
