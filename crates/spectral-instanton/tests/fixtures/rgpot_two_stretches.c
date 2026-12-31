/* rgpot engine: an atom between two others at the distances a and b, with the cosine z of the angle.
 *
 * V = sum c_ij q^i s^j (i, j <= 4) + stiffness (z - z0)^2 / 2 in hartree and bohr, with
 * q = along (a - b) / sqrt 2 and s = both (a + b) / sqrt 2 - start.
 * The configuration has the 25 numbers c_ij, row by row, then along, both, start, stiffness, z0. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double hartree = 27.211386245988, bohr = 0.529177210903;
typedef struct { double c[25], along, both, start, stiffness, z0; } engine;

int rgpot_engine_abi_version(void) { return 1; }

engine *rgpot_engine_create(const void *config, size_t size, char *error, size_t n)
{
    char text[4096] = {0}, *next = text;
    engine *e = calloc(1, sizeof *e);
    if (!e || size >= sizeof text) {
        snprintf(error, n, "the configuration is too long");
        free(e);
        return NULL;
    }
    memcpy(text, config, size);
    double *values[] = {&e->along, &e->both, &e->start, &e->stiffness, &e->z0};
    for (int i = 0; i < 25; i++) e->c[i] = strtod(next, &next);
    for (int i = 0; i < 5; i++) *values[i] = strtod(next, &next);
    return e;
}

void rgpot_engine_destroy(engine *e) { free(e); }

int rgpot_engine_force(engine *e, long atoms, const double *x, const int *numbers, double *f,
                       double *energy, double *variance, const double *box, void *t, void *u)
{
    (void)numbers, (void)variance, (void)box, (void)t, (void)u;
    if (atoms != 3) return 1;
    double a[3], b[3], la = 0, lb = 0, dot = 0;
    for (int i = 0; i < 3; i++) {
        a[i] = (x[i] - x[3 + i]) / bohr;
        b[i] = (x[6 + i] - x[3 + i]) / bohr;
        la += a[i] * a[i];
        lb += b[i] * b[i];
        dot += a[i] * b[i];
    }
    la = sqrt(la);
    lb = sqrt(lb);
    double q = e->along * (la - lb) * M_SQRT1_2, s = e->both * (la + lb) * M_SQRT1_2 - e->start;
    double z = dot / (la * lb), bend = z - e->z0, v = 0, vq = 0, vs = 0;
    for (int i = 4; i >= 0; i--) {
        double row = 0, slope = 0;
        for (int j = 4; j >= 0; j--) {
            slope = slope * s + row;
            row = row * s + e->c[5 * i + j];
        }
        vq = vq * q + v;
        v = v * q + row;
        vs = vs * q + slope;
    }
    *energy = (v + 0.5 * e->stiffness * bend * bend) * hartree;
    double vz = e->stiffness * bend;
    double va = (vs * e->both + vq * e->along) * M_SQRT1_2;
    double vb = (vs * e->both - vq * e->along) * M_SQRT1_2;
    for (int i = 0; i < 3; i++) {
        double ga = va * a[i] / la + vz * (b[i] / lb - z * a[i] / la) / la;
        double gb = vb * b[i] / lb + vz * (a[i] / la - z * b[i] / lb) / lb;
        f[i] = -ga * hartree / bohr;
        f[6 + i] = -gb * hartree / bohr;
        f[3 + i] = -f[i] - f[6 + i];
    }
    return 0;
}
