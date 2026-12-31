/* An rgpot engine for a linear molecule of three atoms, the second in the middle, in atomic units.
 * The energy has the first bond a, the second one b, and h = 1 + cos(angle). The configuration has
 * thirteen numbers: the state (0 or 1), a Morse curve of a for state 0 (depth, range, minimum), an
 * exponential of a for state 1 (height, range, place, energy at the place), a spring of b (force
 * constant, minimum), and the bend: k h + c h^2 + g h (a - place) exp(-(a - place)^2). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const double hartree = 27.211386245988, bohr = 0.529177210903;
typedef struct { double v[13]; } engine;
int rgpot_engine_abi_version(void) { return 1; }
engine *rgpot_engine_create(const void *config, size_t size, char *error, size_t n)
{
    char text[1024] = {0};
    engine *e = calloc(1, sizeof *e);
    if (!e || size >= sizeof text) { snprintf(error, n, "too long"); free(e); return NULL; }
    memcpy(text, config, size);
    char *p = text;
    for (int i = 0; i < 13; i++) e->v[i] = strtod(p, &p);
    return e;
}
void rgpot_engine_destroy(engine *e) { free(e); }
int rgpot_engine_force(engine *e, long atoms, const double *x, const int *numbers, double *f,
                       double *energy, double *variance, const double *box, void *t, void *u)
{
    (void)numbers, (void)variance, (void)box, (void)t, (void)u;
    if (atoms != 3) return 1;
    const double *v = e->v;
    double a[3], b[3], la = 0, lb = 0, dot = 0;
    for (int i = 0; i < 3; i++) {
        a[i] = (x[i] - x[3 + i]) / bohr;
        b[i] = (x[6 + i] - x[3 + i]) / bohr;
        la += a[i] * a[i]; lb += b[i] * b[i]; dot += a[i] * b[i];
    }
    la = sqrt(la); lb = sqrt(lb);
    double z = dot / (la * lb), h = 1 + z, value, sa, sb, sz;
    if (v[0] == 0) {
        double y = exp(-v[2] * (la - v[3]));
        value = v[1] * (1 - y) * (1 - y);
        sa = 2 * v[1] * v[2] * y * (1 - y);
    } else {
        double y = v[4] * exp(-v[5] * (la - v[6]));
        value = y + v[7] - v[4];
        sa = -v[5] * y;
    }
    double d = lb - v[9], c = la - v[6], near = exp(-c * c);
    value += 0.5 * v[8] * d * d + (v[10] + v[12] * c * near + v[11] * h) * h;
    sb = v[8] * d;
    sz = v[10] + v[12] * c * near + 2 * v[11] * h;
    sa += v[12] * near * (1 - 2 * c * c) * h;
    *energy = value * hartree;
    for (int i = 0; i < 3; i++) {
        double ga = sa * a[i] / la + sz * (b[i] / (la * lb) - z * a[i] / (la * la));
        double gb = sb * b[i] / lb + sz * (a[i] / (la * lb) - z * b[i] / (lb * lb));
        f[i] = -ga * hartree / bohr;
        f[6 + i] = -gb * hartree / bohr;
        f[3 + i] = -f[i] - f[6 + i];
    }
    return 0;
}
